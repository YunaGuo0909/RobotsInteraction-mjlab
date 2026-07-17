"""Reassemble the dyadic montage from cached per-clip mp4s with LARGER labels.

Reads the raw (unlabeled) rollout clips from work_dir/clip_<id>.mp4, draws a
legible panel label, tiles into the grid with a HELD last frame, and rewrites
data/videos/best/dyadic_interactions_montage.mp4. No sim re-render needed.
"""
from __future__ import annotations
import os, json
from pathlib import Path
import numpy as np

# make mediapy's reader find the bundled ffmpeg as `ffmpeg`
import imageio_ffmpeg, tempfile
_d = tempfile.mkdtemp()
_link = os.path.join(_d, "ffmpeg")
if not os.path.exists(_link):
  os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), _link)
os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
import mediapy as media
from PIL import Image, ImageDraw, ImageFont

STANDING = ["2130", "3370", "6634", "173", "2940", "6592",
            "5476", "6330", "1534", "5111", "5952"]
WORK = Path("mjlab_motions/dyadic_montage")
OUTV = Path("../data/videos/best")
FRAME_W, FRAME_H = 640, 480
FPS = 50
HOLD_S = 1.2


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
  d.rectangle([0, 0, 210, 44], fill=(0, 0, 0))
  d.text((8, 6), text, fill=(255, 255, 0), font=FONT)
  return np.asarray(img)


def main():
  clips = {}
  for c in STANDING:
    v = media.read_video(str(WORK / f"clip_{c}.mp4"))
    clips[c] = [np.asarray(f) for f in v]
  n = len(STANDING)
  rows, cols = 3, 4
  max_len = max(len(clips[c]) for c in STANDING)
  hold = int(round(HOLD_S * FPS))
  total = max_len + hold

  seqs = {}
  for c in STANDING:
    s = [label(f, f"pair {c}") for f in clips[c]]
    s += [s[-1]] * (total - len(s))  # HOLD last frame, no loop-teleport
    seqs[c] = s

  blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
  frames = []
  for t in range(total):
    rimgs = []
    for r in range(rows):
      cimgs = []
      for cc in range(cols):
        idx = r * cols + cc
        cimgs.append(seqs[STANDING[idx]][t] if idx < n else blank)
      rimgs.append(np.concatenate(cimgs, axis=1))
    frames.append(np.concatenate(rimgs, axis=0))

  out = OUTV / "dyadic_interactions_montage.mp4"
  media.write_video(str(out), frames, fps=FPS)
  media.write_image(str(WORK / "_montage_mid.png"), frames[max_len // 2])
  media.write_image(str(WORK / "_montage_last.png"), frames[-1])
  print(json.dumps({"grid": [rows, cols], "panels": n, "frames": total,
                    "dur_s": round(total / FPS, 2), "path": str(out)}))


if __name__ == "__main__":
  main()
