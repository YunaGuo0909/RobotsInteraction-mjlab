"""Render an EXPANDED montage of dyadic pairs (>=15 panels, longer clips).

v2 over render_dyadic_montage.py:
  - rolls ALL 20 feasible pairs (robust + marginal), not just the 11 robust;
  - additionally rolls LONGER (1-2s) candidates that the weaker v2-MJX screen
    scored high but that were never tested under the mjlab tracker; a longer
    clip is kept if BOTH H1s stand a prefix >= min_keep_s — the kept segment is
    the standing prefix (trimmed shortly before the first violation);
  - big legible labels, near-square grid, held last frame.

Standing band per step: pelvis-z >= 0.5 m and <= ref+0.4 m for BOTH agents.
Kept in the mjlab uv env (torch, MUJOCO_GL=egl).
"""

from __future__ import annotations

import json
import os
import tempfile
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

# make mediapy's ffmpeg discoverable
import imageio_ffmpeg

_d = tempfile.mkdtemp()
_link = os.path.join(_d, "ffmpeg")
if not os.path.exists(_link):
  os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), _link)
os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
import mediapy as media
from PIL import Image, ImageDraw, ImageFont

FEASIBLE = ["200", "743", "2130", "3370", "6634", "173", "2940", "6592",
            "5476", "6330", "1534", "3730", "6322", "6380", "6577", "4761",
            "5111", "6368", "3645", "5952"]
LONGER = ["66", "6787", "6922", "2685", "6752", "2687", "6551", "5666",
          "5742", "4786", "5208", "6266", "4322", "4381", "6427", "6956"]

FRAME_W, FRAME_H = 640, 480
FPS = 50


def _font(size):
  for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
    if os.path.exists(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


FONT = _font(30)


def label(frame, text):
  img = Image.fromarray(frame).convert("RGB")
  d = ImageDraw.Draw(img)
  d.rectangle([0, 0, 230, 44], fill=(0, 0, 0))
  d.text((8, 6), text, fill=(255, 255, 0), font=FONT)
  return np.asarray(img)


def rollout_pair(clip_id, checkpoint_file, task_id, device, extra_steps=2):
  """Roll out one pair for one clip length. Returns (frames, info, per-step
  z-track dict) — z arrays let the caller trim to the standing prefix."""
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  for cmd_name, mf in (("motion", f"mjlab_motions/dual_npz/{clip_id}_a.npz"),
                       ("motion_b", f"mjlab_motions/dual_npz/{clip_id}_b.npz")):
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
  midpoint = ((mid_a + mid_b) / 2.0).cpu().numpy()
  viewer_cfg = ViewerConfig(
    height=FRAME_H, width=FRAME_W,
    origin_type=ViewerConfig.OriginType.WORLD,
    lookat=(float(midpoint[0]), float(midpoint[1]), 0.9),
    distance=max(4.0, 2.2 + sep), elevation=-12.0, azimuth=90,
  )
  renderer = OffscreenRenderer(model=env.sim.mj_model, cfg=viewer_cfg,
                               scene=env.scene, sim_model=env.sim.model)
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

  z = {k: np.asarray(v) for k, v in
       (("ref_a", ref_za), ("rob_a", rob_za),
        ("ref_b", ref_zb), ("rob_b", rob_zb))}
  ok = ((z["rob_a"] >= 0.5) & (z["rob_a"] <= z["ref_a"] + 0.4) &
        (z["rob_b"] >= 0.5) & (z["rob_b"] <= z["ref_b"] + 0.4))
  bad = np.nonzero(~ok)[0]
  first_bad = int(bad[0]) if len(bad) else len(ok)
  # if terminated early, the sim itself flagged a fall at `survived`
  if term_early:
    first_bad = min(first_bad, survived - 1)
  full_stand = (first_bad >= len(ok)) and not (term_early and
                                               survived < clip_steps - 1)
  info = {
    "clip": clip_id, "clip_steps": clip_steps, "survived": survived,
    "sep_m": round(sep, 2), "term_early": term_early,
    "first_bad_step": first_bad, "full_stand": bool(full_stand),
    "stand_s": round(first_bad / FPS, 2),
  }
  env.close()
  del env, wrapped, runner, policy
  torch.cuda.empty_cache()
  return frames, info


def main(
  checkpoint_file: str = "logs/rsl_rl/h1_dual_tracking/2026-07-09_16-20-02/model_2999.pt",
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual",
  out_video_dir: str = "../data/videos/best",
  work_dir: str = "mjlab_motions/dyadic_montage_v2",
  min_keep_s: float = 1.0,
  trim_s: float = 0.16,
  hold_seconds: float = 1.2,
  device: str | None = None,
):
  """min_keep_s: a longer clip is kept if both stand at least this prefix.
  trim_s: cut this much before the first standing violation (hide the fall)."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
  outv = Path(out_video_dir); outv.mkdir(parents=True, exist_ok=True)

  results, kept = {}, {}
  for cid in FEASIBLE + LONGER:
    cache = work / f"clip_{cid}.mp4"
    meta = work / f"clip_{cid}.json"
    if cache.exists() and meta.exists():
      info = json.loads(meta.read_text())
      frames = [np.asarray(f) for f in media.read_video(str(cache))]
      print(f"[cache] {cid}: {json.dumps(info)}")
    else:
      print(f"\n===== rendering pair {cid} =====")
      frames, info = rollout_pair(cid, checkpoint_file, task_id, device)
      print(json.dumps(info))
      media.write_video(str(cache), frames, fps=FPS)
      meta.write_text(json.dumps(info))
    results[cid] = info

    if info["full_stand"]:
      kept[cid] = frames
      info["kept"] = "full"
    else:
      keep_end = max(0, info["first_bad_step"] - int(round(trim_s * FPS)))
      if keep_end / FPS >= min_keep_s:
        kept[cid] = frames[:keep_end]
        info["kept"] = f"prefix:{keep_end}"
      else:
        info["kept"] = "dropped"
    print(f"  -> {cid} kept={info['kept']} stand_s={info['stand_s']}")

  panel_ids = sorted(kept, key=lambda c: -len(kept[c]))
  n = len(panel_ids)
  print(f"\nKEPT {n} pairs: {panel_ids}")

  # near-square grid
  cols = int(np.ceil(np.sqrt(n * FRAME_H / FRAME_W)))
  cols = max(cols, 1)
  rows = int(np.ceil(n / cols))
  while rows * cols < n:
    cols += 1

  max_len = max(len(kept[c]) for c in panel_ids)
  hold = int(round(hold_seconds * FPS))
  total = max_len + hold
  seqs = {}
  for c in panel_ids:
    dur = len(kept[c]) / FPS
    s = [label(f, f"pair {c}  {dur:.1f}s") for f in kept[c]]
    s += [s[-1]] * (total - len(s))
    seqs[c] = s

  blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
  mframes = []
  for t in range(total):
    rimgs = []
    for r in range(rows):
      cimgs = []
      for cc in range(cols):
        idx = r * cols + cc
        cimgs.append(seqs[panel_ids[idx]][t] if idx < n else blank)
      rimgs.append(np.concatenate(cimgs, axis=1))
    mframes.append(np.concatenate(rimgs, axis=0))

  out = outv / "dyadic_interactions_montage_v2.mp4"
  media.write_video(str(out), mframes, fps=FPS)
  media.write_image(str(work / "_montage_mid.png"), mframes[max_len // 2])
  media.write_image(str(work / "_montage_last.png"), mframes[-1])
  print(f"\nMONTAGE ({rows}x{cols}, {n} panels, {total / FPS:.1f}s) -> {out}")

  # individual picks: longest 3 kept clips + most-contact (smallest sep)
  by_len = sorted(panel_ids, key=lambda c: -len(kept[c]))[:3]
  by_sep = min(panel_ids, key=lambda c: results[c]["sep_m"])
  picks = list(dict.fromkeys(by_len + [by_sep]))[:4]
  indiv = []
  for c in picks:
    p = outv / f"dyadic_v2_{c}.mp4"
    seq = list(kept[c]) + [kept[c][-1]] * FPS
    media.write_video(str(p), seq, fps=FPS)
    indiv.append(str(p))
  print(f"INDIVIDUAL picks {picks} -> {indiv}")

  summary = {
    "checkpoint": checkpoint_file,
    "screened": FEASIBLE + LONGER,
    "kept_panels": panel_ids,
    "n_panels": n,
    "kept_full": [c for c in panel_ids if results[c]["kept"] == "full"],
    "kept_prefix": [c for c in panel_ids
                    if str(results[c]["kept"]).startswith("prefix")],
    "dropped": [c for c in results if results[c]["kept"] == "dropped"],
    "panel_seconds": {c: round(len(kept[c]) / FPS, 2) for c in panel_ids},
    "montage_grid": [rows, cols],
    "montage_path": str(out),
    "individual_picks": picks,
    "per_clip": results,
  }
  (work / "montage_summary.json").write_text(json.dumps(summary, indent=2))
  print("\nSUMMARY:\n" + json.dumps(
    {k: v for k, v in summary.items() if k != "per_clip"}, indent=2))


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
