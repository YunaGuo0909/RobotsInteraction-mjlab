"""P4: v15 demo videos + a v14-vs-v15 comparison reel with honest title cards.

Rendering only -- reuses vla_deploy_v15.Brain / deploy_rollout for the actual
physics + the brain, and vla_deploy_v15's world-view OffscreenRenderer path
(``record_video=True``) for footage. No new training.

Produces, under data/videos/vla_v15/:
  demo_<clip>_scripted_vs_brain.mp4   -- side-by-side, brain-driven full
                                          rollout vs scripted reference.
  checks/strip_<clip>.png             -- 8-frame contact sheet (human-check).
  intervention_{6971,6376,3390}_freeze_ctrl_vs_perturbed.mp4  -- copied in
                                          from data/videos/vla/ (P3 output).
  v14_vs_v15_reel.mp4                 -- title cards + footage snippets.

Run:
  MUJOCO_GL=egl uv run python render_vla_v15_demo.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from vla_deploy_v15 import (
  FONT,
  FPS,
  VIDEO_DIR,
  Brain,
  _caption_for,
  _label,
  deploy_rollout,
)
from mjlab.utils.torch import configure_torch_backends

import mediapy as media  # noqa: E402 (ffmpeg PATH already wired by vla_deploy_v15 import)

MUJOCO_ROOT = Path("/home/gnotuyoug/Desktop/MUJOCO")
OLD_VIDEO_DIR = MUJOCO_ROOT / "data" / "videos" / "vla"
CHECKS_DIR = VIDEO_DIR / "checks"

# (clip_id, human note) -- 6376/6428 are the headline full brain-driven
# survivors (reproduced across 2 P3 reruns); 3587 is a labeled near-miss.
DEMO_CLIPS = [
  ("6376", "FULL brain-driven survival (100/100)"),
  ("6428", "FULL brain-driven survival (127/127)"),
  ("3587", "NEAR-MISS (scripted 75/75, brain ~64-70/75)"),
]
REEL_SIZE = (1280, 480)  # matches side-by-side demo frame size (640*2, 480).


def _resize_to(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
  img = Image.fromarray(frame).convert("RGB").resize(size, Image.BILINEAR)
  return np.asarray(img)


def render_demo_pair(brain: Brain, device: str, clip_id: str, note: str) -> dict:
  print(f"[demo] {clip_id} ({note}) -- scripted rollout...", flush=True)
  scr = deploy_rollout(clip_id, 0, None, device, drive_brain=False, record_video=True)
  print(f"[demo] {clip_id} -- brain-driven rollout...", flush=True)
  brn = deploy_rollout(
    clip_id, 0, brain, device, drive_brain=True, record_video=True, n_infer=20
  )
  sf, bf = scr["frames"], brn["frames"]
  n = max(len(sf), len(bf))
  sf = [_label(f, f"SCRIPTED REF {clip_id}") for f in sf]
  bf = [_label(f, f"V15 BRAIN-DRIVEN {clip_id}") for f in bf]
  sf = sf + [sf[-1]] * (n - len(sf))
  bf = bf + [bf[-1]] * (n - len(bf))
  combined = [np.concatenate([a, b], axis=1) for a, b in zip(sf, bf, strict=False)]
  out = VIDEO_DIR / f"demo_{clip_id}_scripted_vs_brain.mp4"
  media.write_video(str(out), combined, fps=FPS)
  print(f"  -> {out} ({len(combined)} frames, scripted {scr['survived']}/"
        f"{scr['clip_steps']} brain {brn['survived']}/{brn['clip_steps']})",
        flush=True)
  return {
    "clip": clip_id,
    "note": note,
    "path": str(out),
    "frames": combined,
    "scripted_survived": scr["survived"],
    "brain_survived": brn["survived"],
    "clip_steps": scr["clip_steps"],
  }


def write_contact_sheet(clip_id: str, frames: list[np.ndarray]) -> Path:
  CHECKS_DIR.mkdir(parents=True, exist_ok=True)
  n = len(frames)
  idxs = np.linspace(0, n - 1, 8).astype(int)
  thumbs = [_resize_to(frames[i], (320, 120)) for i in idxs]
  grid = Image.new("RGB", (320 * 4, 120 * 2), (20, 20, 20))
  d = ImageDraw.Draw(grid)
  for k, th in enumerate(thumbs):
    x, y = (k % 4) * 320, (k // 4) * 120
    grid.paste(Image.fromarray(th), (x, y))
    d.text((x + 4, y + 2), f"f{idxs[k]}", fill=(255, 255, 0), font=FONT)
  out = CHECKS_DIR / f"strip_{clip_id}.png"
  grid.save(out)
  print(f"  contact sheet -> {out}", flush=True)
  return out


def make_card(lines: list[str], seconds: float = 3.0, fps: int = FPS) -> list[np.ndarray]:
  w, h = REEL_SIZE
  img = Image.new("RGB", (w, h), (10, 10, 15))
  d = ImageDraw.Draw(img)
  y = h // 2 - 16 * len(lines)
  for ln in lines:
    tw = d.textlength(ln, font=FONT)
    d.text(((w - tw) / 2, y), ln, fill=(255, 255, 255), font=FONT)
    y += 34
  frame = np.asarray(img)
  return [frame] * int(seconds * fps)


def _wrap(text: str, width: int = 62) -> list[str]:
  import textwrap

  return textwrap.wrap(text, width=width)


def build_reel(demo_results: list[dict]) -> Path:
  frames: list[np.ndarray] = []

  frames += make_card(["V15 VLA UPGRADE", "v14 (ResNet18+BoW) vs v15 (SigLIP intent bottleneck)"], 3.0)

  frames += make_card(_wrap(
    "OFFLINE: v15 better (chunk RMSE 0.83 vs 0.99 rad; vision now helps, "
    "+0.16 rad when vision is dropped -- reversed v14's -0.16)."
  ), 3.5)

  # deploy: v15 headline -- first full brain-driven survivors.
  frames += make_card(["DEPLOY:", "v15 gives the FIRST fully-surviving",
                        "brain-driven rollouts (6376, 6428) -- v14 never did."], 3.0)
  for res in demo_results:
    if res["clip"] not in ("6376", "6428"):
      continue
    snippet = res["frames"][:: max(1, len(res["frames"]) // (2 * FPS))][: 3 * FPS]
    snippet = [_resize_to(f, REEL_SIZE) for f in snippet]
    frames += snippet

  # near-miss.
  nm = next((r for r in demo_results if r["clip"] == "3587"), None)
  if nm is not None:
    frames += make_card(["NEAR-MISS: 3587", "scripted 75/75 -- brain reaches ~64-70/75"], 2.5)
    snippet = nm["frames"][:: max(1, len(nm["frames"]) // (2 * FPS))][: 3 * FPS]
    frames += [_resize_to(f, REEL_SIZE) for f in snippet]

  frames += make_card(_wrap(
    "REACTIVITY: HONEST NEGATIVE -- v15 deltas smaller "
    "(freeze +0.016 vs +0.070, push +0.056 vs +0.187)."
  ) + [""] + _wrap(
    "Fusion leans on the per-clip-constant caption, underweighting visual "
    "change. Fix: caption dropout / temporal-contrastive vision / "
    "counterfactual data."
  ), 5.0)

  frames += make_card(["SUMMARY", "Offline: v15 wins.  Deploy: v15 wins (2 first-ever full survivors).",
                        "Reactivity: v15 loses (smaller deltas) -- honest negative.",
                        "Net: real progress, closed-loop reactivity not yet solved."], 4.0)

  out = VIDEO_DIR / "v14_vs_v15_reel.mp4"
  media.write_video(str(out), frames, fps=FPS)
  print(f"[reel] -> {out} ({len(frames)} frames, {len(frames) / FPS:.1f}s)", flush=True)
  return out


def main() -> None:
  configure_torch_backends()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)
  brain = Brain(device)

  demo_results = []
  for clip_id, note in DEMO_CLIPS:
    res = render_demo_pair(brain, device, clip_id, note)
    write_contact_sheet(clip_id, res["frames"])
    demo_results.append(res)

  # (b) copy the 3 existing P3 intervention videos alongside the new demos.
  copied = []
  for cid in ("6971", "6376", "3390"):
    src = OLD_VIDEO_DIR / f"intervention_{cid}_freeze_ctrl_vs_perturbed.mp4"
    if src.exists():
      dst = VIDEO_DIR / src.name
      shutil.copy2(src, dst)
      copied.append(str(dst))
      print(f"[copy] {src} -> {dst}", flush=True)
    else:
      print(f"[copy] MISSING {src}", flush=True)

  reel_path = build_reel(demo_results)

  print("\n=== P4 RENDER SUMMARY ===")
  for res in demo_results:
    print(f"  {res['clip']}: {res['path']} (scripted {res['scripted_survived']}/"
          f"{res['clip_steps']}, brain {res['brain_survived']}/{res['clip_steps']}) "
          f"-- {res['note']}")
  print("  copied interventions:", copied)
  print("  reel:", reel_path)


if __name__ == "__main__":
  main()
