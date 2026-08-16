"""Rebuild v14_vs_v15_reel.mp4 with corrected title cards.

Reads the already-rendered per-clip mp4s back from disk (no new GPU rollouts)
and reassembles the reel. Only 6376 (100/100) is treated as a clean full
brain-driven survivor; 6428 is labelled non-robust (survives inside the
analysis scripts but falls ~22/127 in fresh renders).
"""

from __future__ import annotations

from pathlib import Path

import mediapy as media

from vla_deploy_v15 import FPS, VIDEO_DIR
from render_vla_v15_demo import make_card, _wrap, _resize_to, REEL_SIZE

CLIPS = {
  "6376": {"scripted": 100, "brain": 100, "steps": 100},
  "6428": {"scripted": 127, "brain": 22, "steps": 127},
  "3587": {"scripted": 75, "brain": 61, "steps": 75},
}


def load_frames(clip: str):
  path = VIDEO_DIR / f"demo_{clip}_scripted_vs_brain.mp4"
  return list(media.read_video(str(path)))


def main() -> None:
  frames = []

  frames += make_card(
    ["V15 VLA UPGRADE", "v14 (ResNet18+BoW) vs v15 (SigLIP intent bottleneck)"], 3.0
  )

  frames += make_card(_wrap(
    "OFFLINE: v15 better (chunk RMSE 0.83 vs 0.99 rad; vision now helps, "
    "+0.16 rad when vision is dropped -- reversed v14's -0.16)."
  ), 3.5)

  frames += make_card(["DEPLOY:", "v15's 6376 is the FIRST reproducible fully-surviving",
                        "brain-driven rollout (100/100) -- v14 never achieved this."], 3.0)
  f6376 = load_frames("6376")
  snippet = f6376[:: max(1, len(f6376) // (2 * FPS))][: 3 * FPS]
  frames += [_resize_to(f, REEL_SIZE) for f in snippet]

  frames += make_card(_wrap(
    "CAVEAT: clip 6428 reached 127/127 TWICE inside the P3 analysis scripts, "
    "but fell (~22/127) in 5/5 fresh render attempts -- brain-driven survival "
    "is context/seed-sensitive, not yet a robust capability."
  ), 5.0)
  f6428 = load_frames("6428")
  snippet = f6428[:: max(1, len(f6428) // (2 * FPS))][: 3 * FPS]
  frames += [_resize_to(f, REEL_SIZE) for f in snippet]

  frames += make_card(["NEAR-MISS: 3587", "scripted 75/75 -- brain reaches 61/75"], 2.5)
  f3587 = load_frames("3587")
  snippet = f3587[:: max(1, len(f3587) // (2 * FPS))][: 3 * FPS]
  frames += [_resize_to(f, REEL_SIZE) for f in snippet]

  frames += make_card(_wrap(
    "REACTIVITY: HONEST NEGATIVE -- v15 deltas smaller "
    "(freeze +0.016 vs +0.070, push +0.056 vs +0.187)."
  ) + [""] + _wrap(
    "Fusion leans on the per-clip-constant caption, underweighting visual "
    "change. Fix: caption dropout / temporal-contrastive vision / "
    "counterfactual data."
  ), 5.0)

  frames += make_card([
    "SUMMARY",
    "Offline: v15 wins.  Deploy: 1 reproducible full survivor (6376), not 2.",
    "Reactivity: v15 loses (smaller deltas) -- honest negative.",
    "Net: real progress; closed-loop survival/reactivity not yet solved.",
  ], 4.0)

  out = VIDEO_DIR / "v14_vs_v15_reel.mp4"
  media.write_video(str(out), frames, fps=FPS)
  print(f"[reel] REBUILT -> {out} ({len(frames)} frames, {len(frames) / FPS:.1f}s)")


if __name__ == "__main__":
  main()
