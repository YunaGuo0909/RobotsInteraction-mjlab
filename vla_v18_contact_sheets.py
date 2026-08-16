"""V18-C human-check contact sheets: extract an evenly-spaced frame strip from
each side-by-side film clip so survival can be eyeballed without trusting the
summary JSON.

Reads data/videos/vla_v18/film_manifest.json; writes one <clip>_strip.png per
clip (scripted | SmolVLA panels already side-by-side in the source video).

  MUJOCO_GL=egl uv run python vla_v18_contact_sheets.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np

_d = tempfile.mkdtemp()
_link = os.path.join(_d, "ffmpeg")
if not os.path.exists(_link):
  os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), _link)
os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
import mediapy as media  # noqa: E402
from PIL import Image  # noqa: E402

VDIR = Path("/home/gnotuyoug/Desktop/MUJOCO/data/videos/vla_v18")
N_COLS = 6


def main():
  man_path = VDIR / "film_manifest.json"
  if not man_path.exists():
    print("no film_manifest.json")
    return
  man = json.loads(man_path.read_text())
  made = []
  for m in man:
    p = Path(m["path"])
    if not p.exists():
      continue
    vid = media.read_video(str(p))
    n = len(vid)
    if n == 0:
      continue
    idx = np.linspace(0, n - 1, N_COLS).astype(int)
    strip = np.concatenate([vid[i] for i in idx], axis=1)
    out = VDIR / f"{m['clip']}_s{m['seed']}_strip.png"
    Image.fromarray(strip).save(out)
    made.append({"clip": m["clip"], "seed": m["seed"],
                 "brain_survived": m["brain_survived"],
                 "brain_full": m["brain_full"], "clip_steps": m["clip_steps"],
                 "strip": str(out)})
    print(f"{m['clip']} s{m['seed']}: brain {m['brain_survived']}/{m['clip_steps']}"
          f" full={m['brain_full']} -> {out.name}", flush=True)
  (VDIR / "contact_sheets_index.json").write_text(json.dumps(made, indent=2))
  print(f"\n{len(made)} contact strips -> {VDIR}")


if __name__ == "__main__":
  main()
