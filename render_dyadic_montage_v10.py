"""Montage v6: STRICT quality gate + INTERACTION-first ordering.

Differences from v4 (the survival-only version):
  - records per-step mean JOINT TRACKING ERROR (deg) for BOTH agents;
  - montage admits ONLY clips that (a) stand the FULL clip and (b) have
    mean joint error <= err_gate deg on both agents — no frozen prefixes;
  - writes an 8-frame strip PNG per kept clip for mandatory human review;
  - all per-clip metrics cached so the gate can be re-tuned from cache.

Run: MUJOCO_GL=egl uv run python render_dyadic_montage_v10.py \
    --checkpoint-file logs/rsl_rl/h1_dual_tracking/<RUN>/model_7999.pt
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

import imageio_ffmpeg

_d = tempfile.mkdtemp()
_link = os.path.join(_d, "ffmpeg")
if not os.path.exists(_link):
  os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), _link)
os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
import mediapy as media
from PIL import Image, ImageDraw, ImageFont

NPZ_DIR = "../mjlab_motions/dual_npz"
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
  d.rectangle([0, 0, 320, 44], fill=(0, 0, 0))
  d.text((8, 6), text, fill=(255, 255, 0), font=FONT)
  return np.asarray(img)


def rollout_pair(clip_id, checkpoint_file, task_id, device, extra_steps=2):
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
  jerr_a, jerr_b = [], []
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
    jerr_a.append(float(
      (cmd_a.joint_pos - cmd_a.robot_joint_pos).abs().mean().item()))
    jerr_b.append(float(
      (cmd_b.joint_pos - cmd_b.robot_joint_pos).abs().mean().item()))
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
  if term_early:
    first_bad = min(first_bad, survived - 1)
  full_stand = (first_bad >= len(ok)) and not (term_early and
                                               survived < clip_steps - 1)
  ja = np.degrees(np.asarray(jerr_a))
  jb = np.degrees(np.asarray(jerr_b))
  info = {
    "clip": clip_id, "clip_steps": clip_steps, "survived": survived,
    "sep_m": round(sep, 2), "term_early": term_early,
    "first_bad_step": first_bad, "full_stand": bool(full_stand),
    "stand_s": round(first_bad / FPS, 2),
    "clip_s": round(clip_steps / FPS, 2),
    "jerr_a_mean_deg": round(float(ja.mean()), 2),
    "jerr_b_mean_deg": round(float(jb.mean()), 2),
    "jerr_a_p95_deg": round(float(np.percentile(ja, 95)), 2),
    "jerr_b_p95_deg": round(float(np.percentile(jb, 95)), 2),
  }
  env.close()
  del env, wrapped, runner, policy
  torch.cuda.empty_cache()
  return frames, info


def write_strip(frames, path, n=8):
  idx = np.linspace(0, len(frames) - 1, n).astype(int)
  tiles = [np.asarray(Image.fromarray(frames[i]).resize((320, 240)))
           for i in idx]
  media.write_image(str(path), np.concatenate(tiles, axis=1))


def main(
  checkpoint_file: str,
  train_json: str = "../robot_project/dyadic/closedloop/train_set_v10b.json",
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual",
  out_video_dir: str = "../data/videos/best",
  work_dir: str = "mjlab_motions/dyadic_montage_v10",
  err_gate_deg: float = 15.0,
  hold_seconds: float = 0.6,
  device: str | None = None,
):
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
  outv = Path(out_video_dir); outv.mkdir(parents=True, exist_ok=True)
  manifest = json.loads(Path(train_json).read_text())
  clips = manifest["scenarios"]
  iscore = {str(r["clip"]): float(r.get("dyn_score") or 0.0)
            for r in manifest.get("per_clip", [])}
  approved = {str(r["clip"]) for r in manifest.get("per_clip", [])
              if r.get("approved")}

  results, kept = {}, {}
  for cid in clips:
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

    admit = (cid in approved
             and info["full_stand"]
             and info["jerr_a_mean_deg"] <= err_gate_deg
             and info["jerr_b_mean_deg"] <= err_gate_deg)
    info["admitted"] = bool(admit)
    if admit:
      kept[cid] = frames
      write_strip(frames, work / f"strip_{cid}.png")
    why = ("ADMIT" if admit else
           ("not-approved" if cid not in approved else
            "fell" if not info["full_stand"] else "err>gate"))
    print(f"  -> {cid} {why} stand={info['stand_s']}/{info['clip_s']}s "
          f"jerr={info['jerr_a_mean_deg']}/{info['jerr_b_mean_deg']}deg")

  # interaction-first ordering: most interactive panels lead the montage
  panel_ids = sorted(kept, key=lambda c: (-iscore.get(c, 0.0), -len(kept[c])))
  n = len(panel_ids)
  print(f"\nADMITTED {n} pairs: {panel_ids}")
  summary = {
    "checkpoint": checkpoint_file,
    "err_gate_deg": err_gate_deg,
    "screened": clips,
    "admitted": panel_ids,
    "n_admitted": n,
    "rejected_fell": [c for c in results if not results[c]["full_stand"]],
    "rejected_err": [c for c in results if results[c]["full_stand"]
                     and not results[c]["admitted"]],
    "panel_seconds": {c: round(len(kept[c]) / FPS, 2) for c in panel_ids},
    "panel_interaction": {c: round(iscore.get(c, 0.0), 3) for c in panel_ids},
    "per_clip": results,
  }
  if n == 0:
    (work / "montage_summary.json").write_text(json.dumps(summary, indent=2))
    print("NOTHING ADMITTED — inspect per-clip metrics.")
    return

  cols = int(np.ceil(np.sqrt(n * FRAME_H / FRAME_W))) or 1
  rows = int(np.ceil(n / cols))
  while rows * cols < n:
    cols += 1
  max_len = max(len(kept[c]) for c in panel_ids)
  hold = int(round(hold_seconds * FPS))
  total = max_len + hold
  seqs = {}
  for c in panel_ids:
    txt = (f"pair {c}  {len(kept[c]) / FPS:.1f}s  "
           f"i{iscore.get(c, 0.0):.2f}")
    s = [label(f, txt) for f in kept[c]]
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

  out = outv / "dyadic_interactions_montage_v10.mp4"
  media.write_video(str(out), mframes, fps=FPS)
  media.write_image(str(work / "_montage_mid.png"), mframes[max_len // 2])
  media.write_image(str(work / "_montage_last.png"), mframes[-1])
  print(f"\nMONTAGE ({rows}x{cols}, {n} panels, {total / FPS:.1f}s) -> {out}")

  picks = panel_ids[:4]
  indiv = []
  for c in picks:
    p = outv / f"dyadic_v10_{c}.mp4"
    seq = list(kept[c]) + [kept[c][-1]] * int(0.5 * FPS)
    media.write_video(str(p), seq, fps=FPS)
    indiv.append(str(p))
  print(f"INDIVIDUAL picks {picks} -> {indiv}")

  summary["montage_grid"] = [rows, cols]
  summary["montage_path"] = str(out)
  summary["individual_picks"] = picks
  (work / "montage_summary.json").write_text(json.dumps(summary, indent=2))
  print("\nSUMMARY:\n" + json.dumps(
    {k: v for k, v in summary.items() if k != "per_clip"}, indent=2))


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
