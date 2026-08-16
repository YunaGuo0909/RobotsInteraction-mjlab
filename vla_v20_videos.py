"""v20-step2 videos: action-reaction side-by-sides + human-check contact sheets +
an honest EN/CN summary reel for the Inter-X simple-interaction reactor.

The side-by-side clips themselves are rendered by vla_deploy_v20.film (actor=GT
simple motion | reactor=SmolVLA-v20, honest survival labels burned in). This
script:
  * strips  : an evenly-spaced 6-frame contact sheet per film clip (eyeball the
              survival without trusting the JSON),
  * reel    : title cards (deploy 3-arm table + brain-driven reactivity, read
              from vla_deploy_v20.json) + EN/CN interaction-type/caption cards
              before each surviving clip, then the best surviving side-by-sides.

CN labels use Noto CJK (/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc).

  MUJOCO_GL=egl uv run python vla_v20_videos.py strips
  MUJOCO_GL=egl uv run python vla_v20_videos.py reel
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import tyro
from PIL import Image, ImageDraw, ImageFont

_d = tempfile.mkdtemp()
_link = os.path.join(_d, "ffmpeg")
if not os.path.exists(_link):
  os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), _link)
os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
import mediapy as media  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VDIR = ROOT / "data" / "videos" / "v20"
DEPLOY_JSON = ROOT / "robot_project" / "results" / "vla_deploy_v20.json"
FEASIBLE = (ROOT / "robot_project" / "dyadic" / "closedloop"
            / "train_set_interx_feasible.json")
CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
DEJA = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, H, FPS = 1280, 720, 25
W_, G, R, Y = (235, 240, 245), (120, 230, 150), (240, 130, 130), (250, 210, 120)

CN = {
  "Handshake": "握手", "Wave": "挥手", "Point finger at": "指向对方",
  "High-five": "击掌", "Thumb up": "竖起大拇指", "Fly kiss": "飞吻",
  "Look back": "回头", "Posing": "摆姿势", "Rock-paper-scissors": "石头剪刀布",
  "Chat": "交谈",
}


def _font(sz, cjk=False):
  p = CJK if (cjk and os.path.exists(CJK)) else DEJA
  try:
    return ImageFont.truetype(p, sz)
  except Exception:  # noqa: BLE001
    return ImageFont.load_default()


def _meta():
  per = json.loads(FEASIBLE.read_text())["per_clip"]
  return {str(r["clip"]): r for r in per}


def strips() -> None:
  man_path = VDIR / "film_manifest.json"
  if not man_path.exists():
    print("no film_manifest.json; run vla_deploy_v20.py film first")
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
    idx = np.linspace(0, n - 1, 6).astype(int)
    strip = np.concatenate([vid[i] for i in idx], axis=1)
    out = VDIR / f"{m['clip']}_s{m['seed']}_strip.png"
    Image.fromarray(strip).save(out)
    made.append({"clip": m["clip"], "seed": m["seed"], "category": m.get("category"),
                 "brain_survived": m["brain_survived"], "brain_full": m["brain_full"],
                 "clip_steps": m["clip_steps"], "strip": str(out)})
    print(f"{m['clip']} [{m.get('category')}] s{m['seed']}: brain "
          f"{m['brain_survived']}/{m['clip_steps']} full={m['brain_full']} "
          f"-> {out.name}", flush=True)
  (VDIR / "contact_sheets_index.json").write_text(json.dumps(made, indent=2))
  print(f"\n{len(made)} contact strips -> {VDIR}")


def _card(title, lines, sub="", secs=3.5, title_cjk=False):
  img = Image.new("RGB", (W, H), (16, 18, 24))
  d = ImageDraw.Draw(img)
  d.rectangle([0, 0, W, 96], fill=(28, 32, 44))
  d.text((48, 26), title, fill=Y, font=_font(38, cjk=title_cjk))
  y = 150
  for txt, col, cjk in lines:
    d.text((64, y), txt, fill=col, font=_font(32, cjk=cjk))
    y += 58
  if sub:
    d.text((48, H - 56), sub, fill=(150, 160, 175), font=_font(20))
  return [np.asarray(img)] * int(FPS * secs)


def reel() -> None:
  frames: list[np.ndarray] = []
  dep = json.loads(DEPLOY_JSON.read_text()) if DEPLOY_JSON.exists() else {}
  meta = _meta()

  frames += _card("v20  action-reaction: reactor watches & responds", [
    ("Actor plays a SIMPLE Inter-X motion (wave / handshake / point / high-five).",
     W_, False),
    ("Reactor = SmolVLA-v20 vision brain on the noise-hardened cerebellum.", W_, False),
    ("Trained on 874 clean simple-interaction clips + C3 counterfactual recipe.", W_, False),
  ], sub="honest reel; deploy numbers read from vla_deploy_v20.json")

  arms = dep.get("deploy", {}).get("arms", {})
  if arms:
    scr = arms.get("scripted", {})
    sv = arms.get("smolvla", {})
    svr = arms.get("smolvla_ranked", {})
    frames += _card("deploy: 3-arm survival (noise-hardened cerebellum)", [
      (f"scripted (GT ceiling)     full {scr.get('full_rate', 0)*100:4.0f}%", W_, False),
      (f"SmolVLA-v20 unranked      full {sv.get('full_rate', 0)*100:4.0f}%",
       G if sv.get("full_rate", 0) > 0 else R, False),
      (f"SmolVLA-v20 ranked-of-6   full {svr.get('full_rate', 0)*100:4.0f}%  "
       f"(risk_head_v19)", G if svr.get("full_rate", 0) > 0 else R, False),
    ], sub=f"{dep.get('deploy', {}).get('n_rollouts', '?')} rollouts, "
          f"{len(dep.get('deploy', {}).get('clips', []))} simple clips x seeds")

  rd = dep.get("reactivity_driven", {}).get("summary")
  if rd:
    fz, pu = rd.get("freeze", {}), rd.get("push", {})
    frames += _card("reactivity (BRAIN-DRIVEN loop, actor perturbed @40%)", [
      (f"freeze: vision-delta {fz.get('reactivity_delta_mean', 0):+.3f} rad  "
       f"(floor {fz.get('pre_perturb_sanity_mean', 0):.3f})", G, False),
      (f"push:   vision-delta {pu.get('reactivity_delta_mean', 0):+.3f} rad  "
       f"(floor {pu.get('pre_perturb_sanity_mean', 0):.3f})", W_, False),
      ("delta = react_full - react_blind over the surviving driven reactor", W_, False),
    ], sub="vision-transmitted reaction to the actor's perturbation")

  # Best surviving side-by-sides, each preceded by an EN/CN interaction card.
  man_path = VDIR / "film_manifest.json"
  if man_path.exists():
    man = json.loads(man_path.read_text())
    man = sorted(man, key=lambda m: m["brain_survived"], reverse=True)
    shown = 0
    for m in man:
      if shown >= 6:
        break
      p = Path(m["path"])
      if not p.exists() or not m.get("brain_full"):
        continue
      cat = m.get("category") or meta.get(m["clip"], {}).get("category", "")
      cap = (meta.get(m["clip"], {}).get("caption", "") or "")[:70]
      frames += _card(f"{cat}", [
        (f"{CN.get(cat, '')}", Y, True),
        (f"clip {m['clip']}   brain FULL-STAND {m['brain_survived']}/"
         f"{m['clip_steps']}", G, False),
        (cap, W_, False),
      ], title_cjk=False, secs=2.5)
      vid = media.read_video(str(p))
      for fr in vid:
        frames.append(np.asarray(Image.fromarray(fr).resize((W, H))))
      shown += 1
    print(f"appended {shown} surviving side-by-sides")

  VDIR.mkdir(parents=True, exist_ok=True)
  out = VDIR / "v20_summary_reel.mp4"
  media.write_video(str(out), frames, fps=FPS)
  print(f"wrote {out} ({len(frames)} frames, {len(frames)/FPS:.1f}s)")


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict({"strips": strips, "reel": reel})
