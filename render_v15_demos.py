"""P4: v15 headline demo videos + v14-vs-v15 comparison reel.

Rendering-only driver: reuses ``vla_deploy_v15.Brain`` / ``deploy_rollout`` for
the actual physics + brain inference, and its world-view OffscreenRenderer
path (``record_video=True``) for footage. No new training, no modification of
``vla_deploy_v15.py`` beyond what it already exports.

Produces, under data/videos/vla_v15/:
  rollout_<clip>_scripted_vs_brain.mp4  -- side-by-side SCRIPTED REF vs v15
                                            BRAIN-DRIVEN, for clips 6376,
                                            6428 (headline full survivors)
                                            and 3587 (near-miss).
  strip_<clip>.png                      -- 8-frame contact sheet per rollout,
                                            for human eyeballing.
  comparison_v14_vs_v15.mp4             -- title cards (honest verdict) +
                                            the 3 side-by-sides above.

Skip-existing: each output is only (re)computed if missing on disk, so a
rerun after a partial failure is cheap.

Run:
  cd /home/gnotuyoug/Desktop/MUJOCO/mjlab
  MUJOCO_GL=egl uv run python render_v15_demos.py
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from vla_deploy_v15 import FONT, FPS, VIDEO_DIR, Brain, _label, deploy_rollout
from mjlab.utils.torch import configure_torch_backends

import mediapy as media  # noqa: E402 (ffmpeg PATH already wired by vla_deploy_v15 import)

# Headline full brain-driven survivors + one near-miss, per P4 spec.
HEADLINE_CLIPS = ("6376", "6428")
NEAR_MISS_CLIP = "3587"
NEAR_MISS_SEED = 0  # baseline json: brain_survived 70/75 @ seed0 (near-miss).
SEED_CANDIDATES = (0, 1, 2)
N_INFER = 20
REEL_SIZE = (1280, 480)  # matches the world-view side-by-side frame (640*2, 480).


def _sidebyside_path(clip_id: str) -> Path:
  return VIDEO_DIR / f"rollout_{clip_id}_scripted_vs_brain.mp4"


def _strip_path(clip_id: str) -> Path:
  return VIDEO_DIR / f"strip_{clip_id}.png"


def _build_sidebyside(
  clip_id: str, scr: dict, brn: dict, right_label: str
) -> list[np.ndarray]:
  sf, bf = scr["frames"], brn["frames"]
  n = max(len(sf), len(bf))
  sf = [_label(f, f"SCRIPTED REF {clip_id}") for f in sf]
  bf = [_label(f, right_label) for f in bf]
  sf = sf + [sf[-1]] * (n - len(sf))
  bf = bf + [bf[-1]] * (n - len(bf))
  return [np.concatenate([a, b], axis=1) for a, b in zip(sf, bf, strict=False)]


def write_contact_sheet(clip_id: str, frames: list[np.ndarray]) -> Path:
  out = _strip_path(clip_id)
  n = len(frames)
  idxs = np.linspace(0, n - 1, 8).astype(int)
  thumbs = []
  for i in idxs:
    img = Image.fromarray(frames[i]).convert("RGB").resize((320, 120), Image.BILINEAR)
    thumbs.append(np.asarray(img))
  grid = Image.new("RGB", (320 * 4, 120 * 2), (20, 20, 20))
  d = ImageDraw.Draw(grid)
  for k, th in enumerate(thumbs):
    x, y = (k % 4) * 320, (k // 4) * 120
    grid.paste(Image.fromarray(th), (x, y))
    d.text((x + 4, y + 2), f"f{idxs[k]}", fill=(255, 255, 0), font=FONT)
  grid.save(out)
  print(f"  strip -> {out}", flush=True)
  return out


def render_headline_clip(brain: Brain, device: str, clip_id: str) -> dict:
  """Try seeds 0,1,2 in order; use the first that fully survives brain-driven.

  If none fully survive, fall back to the seed with the most survived steps
  and report the shortfall honestly (do not fake it).
  """
  out_path = _sidebyside_path(clip_id)
  strip_path = _strip_path(clip_id)
  if out_path.exists() and strip_path.exists():
    print(f"[skip] {out_path} already exists", flush=True)
    frames = media.read_video(str(out_path))
    frames = [np.asarray(f) for f in frames]
    # We don't know which seed produced an existing file; re-derive by a
    # cheap no-video rerun at seed 0 to report survival stats honestly.
    brn = deploy_rollout(clip_id, 0, brain, device, drive_brain=True, n_infer=N_INFER)
    return {
      "clip": clip_id,
      "seed": 0,
      "survived": brn["survived"],
      "clip_steps": brn["clip_steps"],
      "full": brn["full_survive"],
      "frames": frames,
      "reused_existing": True,
    }

  best = None
  for seed in SEED_CANDIDATES:
    print(f"[headline {clip_id}] seed={seed} brain-driven rollout...", flush=True)
    brn = deploy_rollout(
      clip_id, seed, brain, device, drive_brain=True, record_video=True, n_infer=N_INFER
    )
    full = brn["survived"] >= brn["clip_steps"]
    print(
      f"  seed={seed} survived={brn['survived']}/{brn['clip_steps']} full={full}",
      flush=True,
    )
    if best is None or brn["survived"] > best["brn"]["survived"]:
      best = {"seed": seed, "brn": brn}
    if full:
      best = {"seed": seed, "brn": brn}
      break

  seed = best["seed"]
  brn = best["brn"]
  full = brn["survived"] >= brn["clip_steps"]
  print(f"[headline {clip_id}] scripted reference rollout (seed={seed})...", flush=True)
  scr = deploy_rollout(clip_id, seed, None, device, drive_brain=False, record_video=True)

  right_label = f"v15 BRAIN-DRIVEN {clip_id}"
  frames = _build_sidebyside(clip_id, scr, brn, right_label)
  media.write_video(str(out_path), frames, fps=FPS)
  print(
    f"  -> {out_path} ({len(frames)} frames, seed={seed}, "
    f"scripted {scr['survived']}/{scr['clip_steps']}, "
    f"brain {brn['survived']}/{brn['clip_steps']}, full={full})",
    flush=True,
  )
  write_contact_sheet(clip_id, frames)
  return {
    "clip": clip_id,
    "seed": seed,
    "survived": brn["survived"],
    "clip_steps": brn["clip_steps"],
    "full": full,
    "frames": frames,
    "reused_existing": False,
  }


def render_near_miss_clip(brain: Brain, device: str, clip_id: str, seed: int) -> dict:
  out_path = _sidebyside_path(clip_id)
  strip_path = _strip_path(clip_id)
  if out_path.exists() and strip_path.exists():
    print(f"[skip] {out_path} already exists", flush=True)
    frames = media.read_video(str(out_path))
    frames = [np.asarray(f) for f in frames]
    brn = deploy_rollout(clip_id, seed, brain, device, drive_brain=True, n_infer=N_INFER)
    return {
      "clip": clip_id,
      "seed": seed,
      "survived": brn["survived"],
      "clip_steps": brn["clip_steps"],
      "full": brn["full_survive"],
      "frames": frames,
      "reused_existing": True,
    }

  print(f"[near-miss {clip_id}] seed={seed} scripted rollout...", flush=True)
  scr = deploy_rollout(clip_id, seed, None, device, drive_brain=False, record_video=True)
  print(f"[near-miss {clip_id}] seed={seed} brain-driven rollout...", flush=True)
  brn = deploy_rollout(
    clip_id, seed, brain, device, drive_brain=True, record_video=True, n_infer=N_INFER
  )
  full = brn["survived"] >= brn["clip_steps"]
  right_label = f"v15 BRAIN-DRIVEN {clip_id} (near-miss)"
  frames = _build_sidebyside(clip_id, scr, brn, right_label)
  media.write_video(str(out_path), frames, fps=FPS)
  print(
    f"  -> {out_path} ({len(frames)} frames, seed={seed}, "
    f"scripted {scr['survived']}/{scr['clip_steps']}, "
    f"brain {brn['survived']}/{brn['clip_steps']}, full={full})",
    flush=True,
  )
  write_contact_sheet(clip_id, frames)
  return {
    "clip": clip_id,
    "seed": seed,
    "survived": brn["survived"],
    "clip_steps": brn["clip_steps"],
    "full": full,
    "frames": frames,
    "reused_existing": False,
  }


def make_card(lines: list[str], seconds: float, fps: int = FPS) -> list[np.ndarray]:
  w, h = REEL_SIZE
  img = Image.new("RGB", (w, h), (10, 10, 15))
  d = ImageDraw.Draw(img)
  y = h // 2 - 16 * len(lines)
  for ln in lines:
    tw = d.textlength(ln, font=FONT)
    d.text(((w - tw) / 2, max(y, 4)), ln, fill=(255, 255, 255), font=FONT)
    y += 34
  frame = np.asarray(img)
  return [frame] * int(round(seconds * fps))


def _wrap(text: str, width: int = 60) -> list[str]:
  return textwrap.wrap(text, width=width)


# Verbatim title-card texts per the P4 spec.
TITLE_CARDS = [
  ["v15 VLA: pretrained-VLM intent bottleneck", "vs v14 ResNet18+BoW"],
  _wrap(
    "OFFLINE: v15 better -- chunk RMSE 0.83 vs 0.99; "
    "vision now HELPS (+0.16)"
  ),
  _wrap(
    "DEPLOY: v15 gives the FIRST fully-surviving brain-driven "
    "rollouts (6376, 6428); v14 never did"
  ),
  _wrap(
    "REACTIVITY: honest negative -- v15 deltas smaller "
    "(freeze +0.016 vs +0.070, push +0.056 vs +0.187); "
    "fusion over-relies on the per-clip caption; fix = caption "
    "dropout / temporal-contrastive vision / counterfactual data"
  ),
]


def build_reel(rollout_results: list[dict]) -> Path:
  out = VIDEO_DIR / "comparison_v14_vs_v15.mp4"
  frames: list[np.ndarray] = []
  for card_lines in TITLE_CARDS:
    frames += make_card(card_lines, seconds=2.0)
  for res in rollout_results:
    frames += res["frames"]
  media.write_video(str(out), frames, fps=FPS)
  print(f"[reel] -> {out} ({len(frames)} frames, {len(frames) / FPS:.1f}s)", flush=True)
  return out


def main() -> None:
  configure_torch_backends()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)
  brain = Brain(device)

  results = []
  for clip_id in HEADLINE_CLIPS:
    results.append(render_headline_clip(brain, device, clip_id))
  results.append(
    render_near_miss_clip(brain, device, NEAR_MISS_CLIP, NEAR_MISS_SEED)
  )

  reel_path = build_reel(results)

  print("\n=== P4 RENDER SUMMARY ===")
  for res in results:
    print(
      f"  clip={res['clip']} seed={res['seed']} "
      f"survived={res['survived']}/{res['clip_steps']} full={res['full']} "
      f"reused_existing={res['reused_existing']} -> {_sidebyside_path(res['clip'])}"
    )
  print("  reel:", reel_path)


if __name__ == "__main__":
  main()
