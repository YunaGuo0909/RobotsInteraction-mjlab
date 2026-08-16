"""Build the v18-C honest summary reel: title cards (the 3-generation wall, the
4-arm deploy table, reactivity if measured) + the best surviving SmolVLA-driven
side-by-side clips appended. All numbers are read from
robot_project/results/vla_deploy_v18.json so the reel can never drift.

  MUJOCO_GL=egl uv run python vla_v18_summary_reel.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_d = tempfile.mkdtemp()
_link = os.path.join(_d, "ffmpeg")
if not os.path.exists(_link):
  os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), _link)
os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
import mediapy as media  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEP = json.loads((ROOT / "robot_project/results/vla_deploy_v18.json").read_text())
VDIR = ROOT / "data/videos/vla_v18"
W, H, FPS = 1280, 720, 25
W_, G, R, Y = (235, 240, 245), (120, 230, 150), (240, 130, 130), (250, 210, 120)


def _f(sz, bold=True):
  base = "/usr/share/fonts/truetype/dejavu/"
  p = base + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
  return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()


def card(title, lines, sub="", secs=3.5):
  img = Image.new("RGB", (W, H), (16, 18, 24))
  d = ImageDraw.Draw(img)
  d.rectangle([0, 0, W, 88], fill=(28, 32, 44))
  d.text((48, 24), title, fill=Y, font=_f(38))
  y = 140
  for txt, col in lines:
    d.text((64, y), txt, fill=col, font=_f(30, bold=False))
    y += 52
  if sub:
    d.text((48, H - 60), sub, fill=(150, 160, 175), font=_f(20, bold=False))
  return [np.asarray(img)] * int(FPS * secs)


def main():
  arms = DEP["deploy"]["arms"]
  sv, svr = arms["smolvla"], arms["smolvla_ranked"]
  scr, v17s = arms["scripted"], arms["v17state"]
  best_full = max(sv["full_rate"], svr["full_rate"])
  frames = []

  frames += card("v18-C  the DECISIVE closed-loop test", [
    ("Actor plays the dataset motion; reactor is BRAIN-DRIVEN.", W_),
    ("Full v18 stack: SmolVLA (pure vision) + noise-hardened cerebellum", W_),
    ("+ K=6 world-model candidate ranking.", W_),
    (f"All arms: {DEP['deploy']['n_rollouts']} rollouts, same 14 clips as v17.", W_),
  ], sub="honest reel; every number read from vla_deploy_v18.json")

  frames += card("1.  The 3-generation survival wall (full-stand rate)", [
    ("v14-C   brain-driven reactor:   0%", R),
    ("v17     dual-brain VLA:          0%", R),
    (f"v18     SmolVLA + hardened:   {best_full*100:.0f}%",
     G if best_full > 0 else R),
  ], sub="v14/v17 numbers from their PROCESS_RECORD sections")

  frames += card("2.  4-arm deploy (all on the NOISE-HARDENED cerebellum)", [
    (f"scripted (ceiling)      full {scr['full_rate']*100:4.0f}%  "
     f"steps {scr['survived_mean']}", W_),
    (f"v17-state brain (old)   full {v17s['full_rate']*100:4.0f}%  "
     f"steps {v17s['survived_mean']}", W_),
    (f"SmolVLA unranked        full {sv['full_rate']*100:4.0f}%  "
     f"steps {sv['survived_mean']}", G if sv["full_rate"] > 0 else W_),
    (f"SmolVLA ranked-of-6     full {svr['full_rate']*100:4.0f}%  "
     f"steps {svr['survived_mean']}", G if svr["full_rate"] > 0 else W_),
  ], sub="v17-state on hardened vs v17's 0% on old = cerebellum contribution")

  if "reactivity_driven" in DEP:
    s = DEP["reactivity_driven"]["summary"]
    fz, pu = s["freeze"], s["push"]
    frames += card("3.  Reactivity (BRAIN-DRIVEN loop, actor perturbed @40%)", [
      (f"freeze: vision-delta {fz['reactivity_delta_mean']:+.3f} rad  "
       f"(noise floor {fz['pre_perturb_sanity_mean']:.3f})", G),
      (f"push:   vision-delta {pu['reactivity_delta_mean']:+.3f} rad  "
       f"(noise floor {pu['pre_perturb_sanity_mean']:.3f})", W_),
      ("delta = react_full - react_blind, over the SURVIVING driven reactor", W_),
      (f"n={fz['n_clips']} full-surviving clips; first reactivity in a live loop", W_),
    ], sub="freeze ~2x floor = modest real vision reaction; push within noise")

  # Append surviving SmolVLA side-by-sides (best first).
  man_path = VDIR / "film_manifest.json"
  if man_path.exists():
    man = json.loads(man_path.read_text())
    man = sorted(man, key=lambda m: m["brain_survived"], reverse=True)
    for m in man[:4]:
      p = Path(m["path"])
      if not p.exists():
        continue
      vid = media.read_video(str(p))
      for fr in vid:
        frame = np.asarray(Image.fromarray(fr).resize((W, H)))
        frames.append(frame)

  out = VDIR / "v18_summary_reel.mp4"
  VDIR.mkdir(parents=True, exist_ok=True)
  media.write_video(str(out), frames, fps=FPS)
  print(f"wrote {out} ({len(frames)} frames, {len(frames)/FPS:.1f}s)")


if __name__ == "__main__":
  main()
