"""v21-B stepping eval: does the tracker actually TRANSLATE/STEP or hop-in-place?

Loads one checkpoint into the dual-multi PLAY env (built over a SMALL high-travel
eval clip set via MJLAB_MULTI_CLIP_JSON), pins each clip, rolls one clip-length
from frame 0 across n_envs, and records per clip:
  - full-stand survival (BOTH agents stand the whole clip: no collapse<0.5m,
    no fly>ref+0.4m, no early termination) -- same rule as rescreen_dual_multi.
  - SIM pelvis net horizontal displacement (how far the robot really travelled),
    the reference net displacement (target), and their ratio (translation ratio;
    ~0 == hop-in-place, ~1 == translates like the reference).
  - per-foot horizontal PATH length (stepping activity proxy).
  - mean joint-position tracking error.
Displacement / foot-path / tracking are averaged over envs that survived the
FULL clip (so a fall doesn't masquerade as "didn't step"). Writes a JSON.

Run once per checkpoint (new vs v16) on the SAME eval set for an apples-to-apples
old-vs-new comparison; obs dims are identical so the v16 policy loads unchanged.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.config.h1_dual import MULTI_CLIP_NAMES
from mjlab.utils.torch import configure_torch_backends


def main(
  checkpoint_file: str,
  label: str,
  out_json: str,
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi",
  n_envs: int = 16,
  device: str | None = None,
):
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  env_cfg.scene.num_envs = n_envs
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(checkpoint_file, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_a = env.command_manager.get_term("motion")
  cmd_b = env.command_manager.get_term("motion_b")
  cmd_a.pin_clip = True
  cmd_b.pin_clip = True
  names = list(MULTI_CLIP_NAMES)
  n_clips = cmd_a.motion.n_clips
  lengths = cmd_a.motion.lengths.cpu().numpy()
  ank = [cmd_a.cfg.body_names.index(n) for n in ("left_ankle_link", "right_ankle_link")]

  all_ids = torch.arange(n_envs, device=device)
  results = []

  for ci in range(n_clips):
    clip_len = int(lengths[ci])
    max_steps = clip_len - 1
    for c in (cmd_a, cmd_b):
      c.set_clip(all_ids, ci)
    env.reset()
    for c in (cmd_a, cmd_b):
      c.set_clip(all_ids, ci)
      c.reset_to_frame(all_ids, 0)
    env.sim.forward()
    cmd_a.update_relative_body_poses()
    cmd_b.update_relative_body_poses()
    obs = wrapped.get_observations()

    alive = torch.ones(n_envs, dtype=torch.bool, device=device)
    collapsed_a = torch.zeros(n_envs, dtype=torch.bool, device=device)
    collapsed_b = torch.zeros(n_envs, dtype=torch.bool, device=device)
    flew_a = torch.zeros(n_envs, dtype=torch.bool, device=device)
    flew_b = torch.zeros(n_envs, dtype=torch.bool, device=device)
    term_early = torch.zeros(n_envs, dtype=torch.bool, device=device)
    survived = torch.zeros(n_envs, dtype=torch.long, device=device)

    p0_a = cmd_a.robot_body_pos_w[:, 0, :2].clone()
    p0_b = cmd_b.robot_body_pos_w[:, 0, :2].clone()
    last_a = p0_a.clone()
    last_b = p0_b.clone()
    prev_foot_a = cmd_a.robot_body_pos_w[:, ank, :2].clone()
    prev_foot_b = cmd_b.robot_body_pos_w[:, ank, :2].clone()
    footpath_a = torch.zeros(n_envs, device=device)
    footpath_b = torch.zeros(n_envs, device=device)
    jerr = torch.zeros(n_envs, device=device)
    jn = 0

    for step in range(max_steps):
      with torch.no_grad():
        actions = policy(obs)
      rob_za = cmd_a.robot_body_pos_w[:, 0, 2]
      rob_zb = cmd_b.robot_body_pos_w[:, 0, 2]
      ref_za = cmd_a.body_pos_w[:, 0, 2]
      ref_zb = cmd_b.body_pos_w[:, 0, 2]
      collapsed_a |= alive & (rob_za < 0.5)
      collapsed_b |= alive & (rob_zb < 0.5)
      flew_a |= alive & (rob_za > ref_za + 0.4)
      flew_b |= alive & (rob_zb > ref_zb + 0.4)
      # accumulate foot path + track last pelvis pos for alive envs
      cur_fa = cmd_a.robot_body_pos_w[:, ank, :2]
      cur_fb = cmd_b.robot_body_pos_w[:, ank, :2]
      da = torch.norm(cur_fa - prev_foot_a, dim=-1).sum(-1)
      db = torch.norm(cur_fb - prev_foot_b, dim=-1).sum(-1)
      footpath_a += torch.where(alive, da, torch.zeros_like(da))
      footpath_b += torch.where(alive, db, torch.zeros_like(db))
      prev_foot_a, prev_foot_b = cur_fa.clone(), cur_fb.clone()
      last_a = torch.where(alive[:, None], cmd_a.robot_body_pos_w[:, 0, :2], last_a)
      last_b = torch.where(alive[:, None], cmd_b.robot_body_pos_w[:, 0, :2], last_b)
      je = (cmd_a.metrics["error_joint_pos"] + cmd_b.metrics["error_joint_pos"]) * 0.5
      jerr += torch.where(alive, je, torch.zeros_like(je))
      jn += 1

      obs, _, dones, _ = wrapped.step(actions)
      survived += alive.long()
      newly = alive & dones.bool()
      if newly.any():
        term = env.termination_manager.terminated
        to = env.termination_manager.time_outs
        term_early |= newly & term & (~to)
        alive = alive & (~newly)
      if not alive.any():
        break

    stand_a = (~collapsed_a) & (~flew_a) & (survived >= max_steps)
    stand_b = (~collapsed_b) & (~flew_b) & (survived >= max_steps)
    both = stand_a & stand_b & (~term_early)

    # Reference net displacement (target travel), per agent averaged.
    ref_a = cmd_a.motion.body_pos_w[ci, :clip_len, 0, :2]
    ref_b = cmd_b.motion.body_pos_w[ci, :clip_len, 0, :2]
    ref_disp = 0.5 * (
      float(torch.norm(ref_a[-1] - ref_a[0]))
      + float(torch.norm(ref_b[-1] - ref_b[0]))
    )
    sim_disp = 0.5 * (
      torch.norm(last_a - p0_a, dim=-1) + torch.norm(last_b - p0_b, dim=-1)
    )
    footpath = 0.5 * (footpath_a + footpath_b)
    m = both
    def _mean(x, mask):
      return float(x[mask].mean()) if mask.any() else float("nan")
    res = {
      "clip": names[ci],
      "clip_steps": clip_len,
      "both_stand_frac": round(float(both.float().mean()), 3),
      "ref_disp_m": round(ref_disp, 3),
      "sim_disp_survivors_m": round(_mean(sim_disp, m), 3),
      "transl_ratio_survivors": round(_mean(sim_disp, m) / ref_disp, 3)
      if ref_disp > 1e-6 else None,
      "sim_disp_all_m": round(float(sim_disp.mean()), 3),
      "foot_path_survivors_m": round(_mean(footpath, m), 3),
      "mean_joint_err": round(_mean(jerr / max(jn, 1), m), 3),
      "mean_survive_steps": round(float(survived.float().mean()), 1),
    }
    results.append(res)
    print(
      f"[{ci + 1:>2}/{n_clips}] {names[ci]:>6}: stand={res['both_stand_frac']:.2f} "
      f"refDisp={ref_disp:.2f} simDisp={res['sim_disp_survivors_m']} "
      f"ratio={res['transl_ratio_survivors']} footpath={res['foot_path_survivors_m']} "
      f"Ejoint={res['mean_joint_err']}"
    )

  # aggregate (survivors only for kinematics)
  def agg(key):
    vs = [r[key] for r in results if r[key] is not None and not (
      isinstance(r[key], float) and np.isnan(r[key]))]
    return round(float(np.mean(vs)), 3) if vs else None
  summary = {
    "label": label,
    "checkpoint": checkpoint_file,
    "n_clips": n_clips,
    "mean_both_stand_frac": agg("both_stand_frac"),
    "mean_ref_disp_m": agg("ref_disp_m"),
    "mean_sim_disp_survivors_m": agg("sim_disp_survivors_m"),
    "mean_transl_ratio": agg("transl_ratio_survivors"),
    "mean_foot_path_survivors_m": agg("foot_path_survivors_m"),
    "mean_joint_err": agg("mean_joint_err"),
    "per_clip": results,
  }
  print(f"[{label}] stand={summary['mean_both_stand_frac']} "
        f"translRatio={summary['mean_transl_ratio']} "
        f"simDisp={summary['mean_sim_disp_survivors_m']}m "
        f"footpath={summary['mean_foot_path_survivors_m']}m "
        f"Ejoint={summary['mean_joint_err']}")
  Path(out_json).parent.mkdir(parents=True, exist_ok=True)
  Path(out_json).write_text(json.dumps(summary, indent=2))
  print("wrote", out_json)
  env.close()


if __name__ == "__main__":
  tyro.cli(main)
