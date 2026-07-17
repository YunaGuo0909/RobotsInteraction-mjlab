"""Render a MONTAGE of the ROBUST feasible dyadic pairs.

For each robust pair, roll out the multi-clip dual-H1 tracker (both agents track
their qpos_p1/qpos_p2 reference) for ONE clip length in a WORLD camera framing
BOTH H1s, reusing verify_tracking_dual.py's render path. Then:
  - confirm BOTH H1s stand (pelvis-z banded: no collapse<0.5m, no fly>ref+0.4m,
    no early termination),
  - tile all standing clips into a GRID montage (last frame HELD, no loop
    teleport, padded to a few seconds),
  - export the 3 most visually distinct pairs as individual mp4s.

Kept in the mjlab uv env (torch, MUJOCO_GL=egl).
"""

from __future__ import annotations

import json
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
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

ROBUST = ["2130", "3370", "6634", "173", "2940", "6592",
          "5476", "6330", "1534", "5111", "5952"]

FRAME_W, FRAME_H = 640, 480


def rollout_pair(clip_id, checkpoint_file, task_id, device, extra_steps=2):
  """Roll out one pair for exactly one clip length (+small tail). Returns
  (frames list[HxWx3 uint8], standing dict)."""
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  mf_a = f"mjlab_motions/dual_npz/{clip_id}_a.npz"
  mf_b = f"mjlab_motions/dual_npz/{clip_id}_b.npz"
  for cmd_name, mf in (("motion", mf_a), ("motion_b", mf_b)):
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
  # Roll for exactly one clip length; stop before the loop-wrap seam.
  max_steps = clip_steps + extra_steps

  mid_a = cmd_a.motion.body_pos_w[:, 0].mean(0)
  mid_b = cmd_b.motion.body_pos_w[:, 0].mean(0)
  sep = float(torch.norm(mid_a[:2] - mid_b[:2]).item())
  midpoint = ((mid_a + mid_b) / 2.0).cpu().numpy()
  viewer_cfg = ViewerConfig(
    height=FRAME_H,
    width=FRAME_W,
    origin_type=ViewerConfig.OriginType.WORLD,
    lookat=(float(midpoint[0]), float(midpoint[1]), 0.9),
    distance=max(4.0, 2.2 + sep),
    elevation=-12.0,
    azimuth=90,
  )
  renderer = OffscreenRenderer(
    model=env.sim.mj_model, cfg=viewer_cfg, scene=env.scene,
    sim_model=env.sim.model,
  )
  renderer.initialize()

  ref_za, rob_za, ref_zb, rob_zb = [], [], [], []
  frames = []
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
    renderer.update(env.sim.data)
    frames.append(renderer.render())
    obs, _, dones, _ = wrapped.step(actions)
    survived = step + 1
    if bool(dones[0].item()):
      terminated = bool(env.termination_manager.terminated[0].item())
      timeout = bool(env.termination_manager.time_outs[0].item())
      term_early = terminated and not timeout
      break

  def band(ref, rob):
    ref = np.asarray(ref); rob = np.asarray(rob)
    collapsed = bool((rob < 0.5).any())
    flew = bool((rob > ref + 0.4).any())
    return collapsed, flew, float(np.abs(rob - ref).mean())

  ca, fa, ea = band(ref_za, rob_za)
  cb, fb, eb = band(ref_zb, rob_zb)
  stand_a = (not ca) and (not fa)
  stand_b = (not cb) and (not fb)
  # A pair that terminates at the very last step(s) due to reaching clip end is
  # still "standing" over the clip; only count term_early if it ends WELL before
  # the clip length.
  early = term_early and survived < clip_steps - 1
  both = stand_a and stand_b and not early
  info = {
    "clip": clip_id, "clip_steps": clip_steps, "survived": survived,
    "sep_m": round(sep, 2), "term_early": term_early, "early_flag": early,
    "stand_a": stand_a, "stand_b": stand_b, "both_standing": both,
    "err_a_m": round(ea, 3), "err_b_m": round(eb, 3),
    "rob_za_min": round(float(np.min(rob_za)), 3),
    "rob_zb_min": round(float(np.min(rob_zb)), 3),
  }
  env.close()
  del env, wrapped, runner, policy
  torch.cuda.empty_cache()
  return frames, info


def label_panel(frame, text):
  """Draw a small text label in the top-left of a frame (PIL)."""
  from PIL import Image, ImageDraw
  img = Image.fromarray(frame).convert("RGB")
  d = ImageDraw.Draw(img)
  # background box for legibility
  d.rectangle([0, 0, 130, 26], fill=(0, 0, 0))
  d.text((6, 6), text, fill=(255, 255, 255))
  return np.asarray(img)


def main(
  checkpoint_file: str = "logs/rsl_rl/h1_dual_tracking/2026-07-09_16-20-02/model_2999.pt",
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual",
  out_video_dir: str = "../data/videos/best",
  work_dir: str = "mjlab_motions/dyadic_montage",
  grid_rows: int = 3,
  grid_cols: int = 4,
  hold_seconds: float = 1.2,
  fps: int = 50,
  device: str | None = None,
):
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
  outv = Path(out_video_dir); outv.mkdir(parents=True, exist_ok=True)
  import mediapy as media

  results = {}
  clip_frames = {}
  for cid in ROBUST:
    print(f"\n===== rendering pair {cid} =====")
    frames, info = rollout_pair(cid, checkpoint_file, task_id, device)
    print(json.dumps(info))
    results[cid] = info
    clip_frames[cid] = frames
    # save individual raw clip mp4 for reference/inspection
    media.write_video(str(work / f"clip_{cid}.mp4"), frames, fps=fps)

  # Which pairs actually stood in THIS render?
  standing = [c for c in ROBUST if results[c]["both_standing"]]
  fell = [c for c in ROBUST if not results[c]["both_standing"]]
  print(f"\nSTANDING in render: {standing}")
  print(f"DROPPED (fell in render): {fell}")

  # ---- Build the grid montage over the STANDING pairs ----
  panel_ids = standing
  n = len(panel_ids)
  # choose grid to fit n panels
  rows, cols = grid_rows, grid_cols
  while rows * cols < n:
    cols += 1
  # total montage frame count = longest clip + hold pad
  max_len = max(len(clip_frames[c]) for c in panel_ids)
  hold_frames = int(round(hold_seconds * fps))
  total = max_len + hold_frames

  montage_frames = []
  # pre-build per-panel labeled frame sequences padded (last-frame hold) to total
  panel_seqs = {}
  for c in panel_ids:
    seq = [label_panel(f, f"pair {c}") for f in clip_frames[c]]
    last = seq[-1]
    seq = seq + [last] * (total - len(seq))  # HOLD last frame, no teleport
    panel_seqs[c] = seq

  blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
  for t in range(total):
    row_imgs = []
    for r in range(rows):
      col_imgs = []
      for cc in range(cols):
        idx = r * cols + cc
        if idx < n:
          col_imgs.append(panel_seqs[panel_ids[idx]][t])
        else:
          col_imgs.append(blank)
      row_imgs.append(np.concatenate(col_imgs, axis=1))
    montage_frames.append(np.concatenate(row_imgs, axis=0))

  montage_path = outv / "dyadic_interactions_montage.mp4"
  media.write_video(str(montage_path), montage_frames, fps=fps)
  print(f"\nMONTAGE ({rows}x{cols}, {n} panels, {total} frames "
        f"{total/fps:.1f}s) -> {montage_path}")

  # ---- Export 3 most visually distinct standing pairs as individual mp4s ----
  # Distinctness heuristic: pick spread over inter-agent separation (spatial
  # arrangement) so panels look different. Fall back to first-3 if <3 stand.
  distinct = pick_distinct(standing, results, k=3)
  indiv = []
  for c in distinct:
    p = outv / f"dyadic_{c}.mp4"
    # individual: play clip then hold last frame ~1s
    frames = clip_frames[c]
    seq = list(frames) + [frames[-1]] * int(round(1.0 * fps))
    media.write_video(str(p), seq, fps=fps)
    indiv.append(str(p))
  print(f"INDIVIDUAL distinct pairs {distinct} -> {indiv}")

  summary = {
    "checkpoint": checkpoint_file,
    "robust_input": ROBUST,
    "standing_in_render": standing,
    "dropped_fell_in_render": fell,
    "montage_grid": [rows, cols],
    "montage_path": str(montage_path),
    "individual_distinct": distinct,
    "individual_paths": indiv,
    "per_clip": results,
  }
  (work / "montage_summary.json").write_text(json.dumps(summary, indent=2))
  print("\nSUMMARY:\n" + json.dumps(summary, indent=2))


def pick_distinct(standing, results, k=3):
  if len(standing) <= k:
    return standing
  # spread by inter-agent separation
  ordered = sorted(standing, key=lambda c: results[c]["sep_m"])
  # take min, median-ish, max of separation
  idxs = [0, len(ordered) // 2, len(ordered) - 1]
  return [ordered[i] for i in sorted(set(idxs))][:k]


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
