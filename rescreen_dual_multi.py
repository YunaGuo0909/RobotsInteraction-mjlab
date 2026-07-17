"""Re-screen the bilateral-candidate pairs under the TRAINED multi-clip dual-H1
tracker (phase A3b step 3).

Instantiates the multi-clip dual-H1 PLAY env once with the trained shared-weight
policy, then for EACH candidate pair forces both agents to that clip (via the
MultiMotionCommand's clip index), reruns N parallel envs for several clip loops,
and records per-agent survival + pelvis-z banding. A pair is counted feasible
(True feasible set under the mjlab tracker) when BOTH agents STAND (no collapse
<0.5 m, no fly >ref+0.4 m, no early termination) across the full rollout in a
robust fraction of the parallel envs.

Reports the both-standing pair count and writes
dyadic/closedloop/scenario_set_mjlab_feasible.json.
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
  out_json: str = "../robot_project/dyadic/closedloop/scenario_set_mjlab_feasible.json",
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi",
  n_envs: int = 32,
  loops: float = 3.0,
  stand_frac: float = 0.5,
  device: str | None = None,
):
  """Args:
  checkpoint_file: trained multi-clip dual policy .pt.
  n_envs: parallel envs per clip (all forced to the same clip).
  loops: how many clip-lengths to roll (short clips => loop a few times).
  stand_frac: fraction of parallel envs that must have BOTH agents standing the
    full rollout for the pair to count as feasible (robustness threshold).
  """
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
  # Pin clips: disable random clip resampling on reset AND on clip-wrap, so a
  # forced clip persists across the multi-loop rollout.
  cmd_a.pin_clip = True
  cmd_b.pin_clip = True
  names = list(MULTI_CLIP_NAMES)
  n_clips = cmd_a.motion.n_clips
  assert len(names) == n_clips, (names, n_clips)
  lengths = cmd_a.motion.lengths.cpu().numpy()

  all_ids = torch.arange(n_envs, device=device)
  results = []
  feasible_clips = []

  for ci in range(n_clips):
    clip_len = int(lengths[ci])
    max_steps = int(clip_len * loops)
    # Pin both agents to clip ci, then reset (pin_clip keeps the clip fixed).
    cmd_a.set_clip(all_ids, ci)
    cmd_b.set_clip(all_ids, ci)
    env.reset()
    # reset with pin_clip keeps clip ci; ensure frame-0 deterministic start.
    cmd_a.set_clip(all_ids, ci)
    cmd_b.set_clip(all_ids, ci)
    cmd_a.reset_to_frame(all_ids, 0)
    cmd_b.reset_to_frame(all_ids, 0)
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

    for step in range(max_steps):
      with torch.no_grad():
        actions = policy(obs)
      ref_za = cmd_a.body_pos_w[:, 0, 2]
      rob_za = cmd_a.robot_body_pos_w[:, 0, 2]
      ref_zb = cmd_b.body_pos_w[:, 0, 2]
      rob_zb = cmd_b.robot_body_pos_w[:, 0, 2]
      collapsed_a |= alive & (rob_za < 0.5)
      collapsed_b |= alive & (rob_zb < 0.5)
      flew_a |= alive & (rob_za > ref_za + 0.4)
      flew_b |= alive & (rob_zb > ref_zb + 0.4)

      obs, _, dones, _ = wrapped.step(actions)
      survived += alive.long()
      newly = alive & dones.bool()
      if newly.any():
        # An env that "dones" via time_out is fine; via termination = early fall.
        term = env.termination_manager.terminated
        to = env.termination_manager.time_outs
        term_early |= newly & term & (~to)
        # keep env alive across a benign time_out wrap-around? play episode_length
        # is huge, so any done here is a real termination (or manual max). Mark it
        # not-alive so we stop scoring it.
        alive = alive & (~newly)
      if not alive.any():
        break

    stand_a = (~collapsed_a) & (~flew_a) & (survived >= max_steps)
    stand_b = (~collapsed_b) & (~flew_b) & (survived >= max_steps)
    both = stand_a & stand_b & (~term_early)
    both_frac = float(both.float().mean().item())
    feasible = both_frac >= stand_frac

    res = {
      "clip": names[ci],
      "clip_steps": clip_len,
      "max_steps": max_steps,
      "n_envs": n_envs,
      "both_standing_frac": round(both_frac, 3),
      "stand_a_frac": round(float(stand_a.float().mean().item()), 3),
      "stand_b_frac": round(float(stand_b.float().mean().item()), 3),
      "term_early_frac": round(float(term_early.float().mean().item()), 3),
      "collapse_a_frac": round(float(collapsed_a.float().mean().item()), 3),
      "collapse_b_frac": round(float(collapsed_b.float().mean().item()), 3),
      "fly_a_frac": round(float(flew_a.float().mean().item()), 3),
      "fly_b_frac": round(float(flew_b.float().mean().item()), 3),
      "mean_survive_steps": round(float(survived.float().mean().item()), 1),
      "feasible": feasible,
    }
    results.append(res)
    if feasible:
      feasible_clips.append(names[ci])
    print(
      f"[{ci + 1:>2}/{n_clips}] clip {names[ci]:>5}: both={both_frac:.2f} "
      f"A={res['stand_a_frac']:.2f} B={res['stand_b_frac']:.2f} "
      f"termEarly={res['term_early_frac']:.2f} surv~{res['mean_survive_steps']:.0f}/"
      f"{max_steps}  {'FEASIBLE' if feasible else '-'}"
    )

  n_feas = len(feasible_clips)
  print("\n" + "=" * 64)
  print(
    f"TRUE feasible set under trained multi-clip mjlab tracker: "
    f"{n_feas}/{n_clips} pairs both-standing (>= {stand_frac:.0%} of {n_envs} envs, "
    f"{loops} clip-loops)."
  )
  print("feasible clips:", feasible_clips)
  print("=" * 64)

  out = {
    "scenarios": feasible_clips,
    "n_screened": n_clips,
    "n_feasible": n_feas,
    "checkpoint": checkpoint_file,
    "task_id": task_id,
    "n_envs_per_clip": n_envs,
    "clip_loops": loops,
    "stand_frac_threshold": stand_frac,
    "note": (
      "TRUE bilateral-feasible set under the A3b trained multi-clip dual-H1 mjlab "
      "tracker (BeyondMimic-style absolute-root-pose reward + root-height/tilt/ee "
      "termination). Feasible = BOTH agents stand the full multi-loop rollout "
      "(no collapse<0.5m, no fly>ref+0.4m, no early termination) in >= stand_frac "
      "of parallel envs. Supersedes the v2-tracker scenario_set_bilateral.json "
      "labels, which do NOT transfer to this tracker."
    ),
    "per_clip": results,
  }
  outp = Path(out_json)
  outp.parent.mkdir(parents=True, exist_ok=True)
  outp.write_text(json.dumps(out, indent=2))
  print(f"wrote {outp}")
  env.close()


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
