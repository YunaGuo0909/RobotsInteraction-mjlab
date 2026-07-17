"""Rebuild v14_vs_v15_reel.mp4 with CORRECTED, honest title cards.

Finding that forced this rebuild: the first reel claimed BOTH 6376 and 6428
as reproducible full brain-driven survivors. Human-check on the rendered
footage (contact sheets) showed 6428 actually falls (~22/127) in every fresh
render attempt (1 initial + 4 retries, 5/5 falls), even though it reached
127/127 twice inside the P3 intervention.py / intervention-driven.py script
contexts. This is a real (not cherry-picked) finding: brain-driven survival
on 6428 is NOT robust to render context (closed-loop chaos / GPU kernel
nondeterminism), so the reel must not claim it as a proven full-survivor.
6376 (100/100, reproduced cleanly in this fresh render) remains solid.

Reads the already-rendered per-clip mp4s back from disk (no new GPU rollouts)
and reassembles the reel.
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

  # HONEST caveat card about 6428's non-reproducibility -- this is the
  # human-check finding, not a cherry-picked omission.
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
