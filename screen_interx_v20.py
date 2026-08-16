"""Physical-feasibility screen of the 2334 Inter-X tier1 clips.

Same executor + full_stand/jerr metric as the v16 300-clip screen
(render_dyadic_montage_v10.rollout_pair), but NO video rendering (2334 rollouts
would be far too slow/large). For each clip pair it builds the single-pair dual
env, points the two MotionCommands at dual_npz/<clip>_{a,b}.npz, rolls the v16
tracker deterministically, and records:
  full_stand, survived, clip_s, jerr_a(mean/p95 deg), jerr_b, term_early, sep_m.

Per-clip results are cached to <work>/clip_<id>.json (SKIP-EXISTING) so the
batch is retry-safe under the detached setsid pattern. A failed clip is cached
with error=... and full_stand=false so it is not endlessly retried.

At the end it aggregates to robot_project/results/interx_screen_survival.json.

Run (detached):
  MUJOCO_GL=egl PYTHONUNBUFFERED=1 uv run python screen_interx_v20.py \
    --checkpoint-file logs/rsl_rl/h1_dual_tracking/2026-07-21_16-56-55/model_31999.pt
"""

from __future__ import annotations

import json
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.torch import configure_torch_backends

NPZ_DIR = "../mjlab_motions/dual_npz"
FPS = 50


def rollout_pair_norender(clip_id, checkpoint_file, task_id, device,
                          extra_steps=2):
  """Copy of render_dyadic_montage_v10.rollout_pair minus the renderer/frames.

  Metric computation (full_stand / jerr / survived) is byte-identical so the
  numbers are apples-to-apples with the v16 144/300 screen.
  """
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  for cmd_name, mf in (("motion", f"{NPZ_DIR}/{clip_id}_a.npz"),
                       ("motion_b", f"{NPZ_DIR}/{clip_id}_b.npz")):
    cmd = env_cfg.commands[cmd_name]
    assert isinstance(cmd, MotionCommandCfg)
    cmd.motion_file = mf
    cmd.sampling_mode = "start"
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(checkpoint_file, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_a = cast(MotionCommand, env.command_manager.get_term("motion"))
  cmd_b = cast(MotionCommand, env.command_manager.get_term("motion_b"))
  clip_steps = int(cmd_a.motion.time_step_total)
  max_steps = clip_steps + extra_steps

  mid_a = cmd_a.motion.body_pos_w[:, 0].mean(0)
  mid_b = cmd_b.motion.body_pos_w[:, 0].mean(0)
  sep = float(torch.norm(mid_a[:2] - mid_b[:2]).item())

  ref_za, rob_za, ref_zb, rob_zb = [], [], [], []
  jerr_a, jerr_b = [], []
  obs = wrapped.get_observations()
  survived = 0
  term_early = False
  for step in range(max_steps):
    with torch.no_grad():
      actions = policy(obs)
    ref_za.append(float(cmd_a.body_pos_w[0, 0, 2].item()))
    rob_za.append(float(cmd_a.robot_body_pos_w[0, 0, 2].item()))
    ref_zb.append(float(cmd_b.body_pos_w[0, 0, 2].item()))
    rob_zb.append(float(cmd_b.robot_body_pos_w[0, 0, 2].item()))
    jerr_a.append(float(
      (cmd_a.joint_pos - cmd_a.robot_joint_pos).abs().mean().item()))
    jerr_b.append(float(
      (cmd_b.joint_pos - cmd_b.robot_joint_pos).abs().mean().item()))
    obs, _, dones, _ = wrapped.step(actions)
    survived = step + 1
    if bool(dones[0].item()):
      terminated = bool(env.termination_manager.terminated[0].item())
      timeout = bool(env.termination_manager.time_outs[0].item())
      term_early = terminated and not timeout
      break

  z = {k: np.asarray(v) for k, v in
       (("ref_a", ref_za), ("rob_a", rob_za),
        ("ref_b", ref_zb), ("rob_b", rob_zb))}
  ok = ((z["rob_a"] >= 0.5) & (z["rob_a"] <= z["ref_a"] + 0.4) &
        (z["rob_b"] >= 0.5) & (z["rob_b"] <= z["ref_b"] + 0.4))
  bad = np.nonzero(~ok)[0]
  first_bad = int(bad[0]) if len(bad) else len(ok)
  if term_early:
    first_bad = min(first_bad, survived - 1)
  full_stand = (first_bad >= len(ok)) and not (term_early and
                                               survived < clip_steps - 1)
  ja = np.degrees(np.asarray(jerr_a))
  jb = np.degrees(np.asarray(jerr_b))
  info = {
    "clip": clip_id, "clip_steps": clip_steps, "survived": survived,
    "sep_m": round(sep, 2), "term_early": bool(term_early),
    "first_bad_step": first_bad, "full_stand": bool(full_stand),
    "stand_s": round(first_bad / FPS, 2),
    "clip_s": round(clip_steps / FPS, 2),
    "jerr_a": round(float(ja.mean()), 2),
    "jerr_b": round(float(jb.mean()), 2),
    "jerr_a_p95": round(float(np.percentile(ja, 95)), 2),
    "jerr_b_p95": round(float(np.percentile(jb, 95)), 2),
  }
  env.close()
  del env, wrapped, runner, policy
  torch.cuda.empty_cache()
  return info


def main(
  checkpoint_file: str,
  train_json: str = "../robot_project/dyadic/closedloop/interx_screen.json",
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual",
  work_dir: str = "mjlab_motions/interx_screen_v20",
  out_json: str = "../robot_project/results/interx_screen_survival.json",
  device: str | None = None,
):
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  work = Path(work_dir)
  work.mkdir(parents=True, exist_ok=True)
  manifest = json.loads(Path(train_json).read_text())
  clips = manifest["scenarios"]
  meta = {str(r["clip"]): r for r in manifest.get("per_clip", [])}
  npz = Path(NPZ_DIR)

  n_ok = n_fail = n_cached = n_missing = 0
  for i, cid in enumerate(clips):
    cache = work / f"clip_{cid}.json"
    if cache.exists():
      n_cached += 1
      continue
    pa = npz / f"{cid}_a.npz"
    pb = npz / f"{cid}_b.npz"
    if not (pa.exists() and pb.exists()):
      n_missing += 1
      cache.write_text(json.dumps({"clip": cid, "error": "npz_missing",
                                   "full_stand": False}))
      continue
    try:
      info = rollout_pair_norender(cid, checkpoint_file, task_id, device)
      n_ok += 1
      cache.write_text(json.dumps(info))
      if n_ok % 25 == 0:
        print(f"[{i + 1}/{len(clips)}] ok={n_ok} cached={n_cached} "
              f"fail={n_fail} miss={n_missing} last={cid} "
              f"stand={info['full_stand']} {info['stand_s']}/{info['clip_s']}s "
              f"jerr={info['jerr_a']}/{info['jerr_b']}", flush=True)
    except Exception as e:  # noqa: BLE001
      n_fail += 1
      cache.write_text(json.dumps({"clip": cid, "error": repr(e),
                                   "full_stand": False}))
      print(f"  FAIL {cid}: {e}", flush=True)
      traceback.print_exc()

  per_clip = []
  for cid in clips:
    cache = work / f"clip_{cid}.json"
    if not cache.exists():
      continue
    info = json.loads(cache.read_text())
    m = meta.get(cid, {})
    per_clip.append({
      "clip": cid,
      "category": m.get("category"),
      "actor_reactor": m.get("actor_reactor"),
      "caption": m.get("caption"),
      "full_stand": bool(info.get("full_stand", False)),
      "survived": info.get("survived"),
      "clip_s": info.get("clip_s"),
      "stand_s": info.get("stand_s"),
      "jerr_a": info.get("jerr_a"),
      "jerr_b": info.get("jerr_b"),
      "term_early": info.get("term_early"),
      "sep_m": info.get("sep_m"),
      "error": info.get("error"),
    })

  out = Path(out_json)
  out.parent.mkdir(parents=True, exist_ok=True)
  n_screened = sum(1 for r in per_clip if r.get("error") is None)
  n_stand = sum(1 for r in per_clip if r["full_stand"])
  summary = {
    "checkpoint": checkpoint_file,
    "n_clips": len(clips),
    "n_screened": n_screened,
    "n_full_stand": n_stand,
    "full_stand_rate": round(n_stand / max(n_screened, 1), 4),
    "per_clip": per_clip,
  }
  out.write_text(json.dumps(summary, indent=2))
  print(f"\nWROTE {out}: screened={n_screened} full_stand={n_stand} "
        f"({summary['full_stand_rate'] * 100:.1f}%)  "
        f"cached={n_cached} ok={n_ok} fail={n_fail} miss={n_missing}")


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
