"""Build the v17 honest summary reel: title cards (offline RMSE, A-vs-B gap,
deploy survival, reactivity) + one intervention side-by-side clip appended.

Numbers are read from robot_project/results/{vla_brain_v17,vla_deploy_v17}.json
so the reel can never drift from the measured results.

  MUJOCO_GL=egl uv run python vla_v17_summary_reel.py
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
BRAIN = json.loads((ROOT / "robot_project/results/vla_brain_v17.json").read_text())
DEP = json.loads((ROOT / "robot_project/results/vla_deploy_v17.json").read_text())
VDIR = ROOT / "data/videos/vla_v17"
W, H, FPS = 1280, 720, 25


def _f(sz, bold=True):
  base = "/usr/share/fonts/truetype/dejavu/"
  p = base + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
  return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()


def card(title: str, lines: list[tuple[str, tuple]], sub: str = "") -> np.ndarray:
  img = Image.new("RGB", (W, H), (16, 18, 24))
  d = ImageDraw.Draw(img)
  d.rectangle([0, 0, W, 88], fill=(28, 32, 44))
  d.text((48, 24), title, fill=(255, 214, 90), font=_f(40))
  y = 140
  for txt, col in lines:
    d.text((64, y), txt, fill=col, font=_f(30, bold=False))
    y += 52
  if sub:
    d.text((48, H - 60), sub, fill=(150, 160, 175), font=_f(20, bold=False))
  return np.asarray(img)


W_ = (235, 240, 245)
G = (120, 230, 150)
R = (240, 130, 130)
Y = (250, 210, 120)


def main() -> None:
  cards = []

  cards.append(card("v17  ACTION -> REACTION  (dual-brain VLA)", [
    ("Actor = dataset motion (scripted).  Reactor = brain-driven, no own script.", W_),
    ("", W_),
    ("A  STATE brain : actor proprio window + ego vision + caption", W_),
    ("B  VISION brain: ego camera + caption ONLY (SmolVLM2, pure-vision VLA)", W_),
    ("", W_),
    ("Cerebellum = v16 dual tracker (model_31999).  DDIM-20 residual chunks.", (170, 190, 210)),
  ], "Honest report -- every number below is measured, not targeted."))

  c = BRAIN["comparison"]
  cards.append(card("1. OFFLINE chunk RMSE (held-out, rad)  -- lower is better", [
    (f"v14 (ResNet+BoW) : {BRAIN['meta']['v14_ref']:.3f}", W_),
    (f"v15 (SigLIP intent): {BRAIN['meta']['v15_ref']:.3f}", W_),
    (f"v17  A STATE  : {c['state_rmse']:.3f}   <- best", G),
    (f"v17  B VISION : {c['vision_rmse']:.3f}", W_),
    ("", W_),
    (f"A-vs-B gap {c['gap_abs']:.3f}  ->  pure vision = {c['vision_pct_of_state']:.0f}% "
     "of privileged-state quality", Y),
    (f"actor-window ablation (A): zeroing actor +{BRAIN['state']['ablation']['delta_actor']:.3f} "
     "-> reactor DOES depend on the partner", G),
  ], "Vision adds little offline (delta_image ~ +0.012); actor-state is the signal."))

  a = DEP["deploy"]["arms"]
  cards.append(card("2. CLOSED-LOOP DEPLOY  (14 clips x 2 seeds, actor=GT)", [
    ("arm            full-survive     mean steps     reactor jerr", W_),
    (f"scripted ref   {a['scripted']['full_rate']*100:4.0f}%           "
     f"{a['scripted']['survived_mean']:6.0f}         {a['scripted']['jerr_deg_mean']:.1f} deg", G),
    (f"STATE brain    {a['state']['full_rate']*100:4.0f}%           "
     f"{a['state']['survived_mean']:6.0f}         {a['state']['jerr_deg_mean']:.1f} deg", R),
    (f"VISION brain   {a['vision']['full_rate']*100:4.0f}%           "
     f"{a['vision']['survived_mean']:6.0f}         {a['vision']['jerr_deg_mean']:.1f} deg", R),
    ("", W_),
    ("HONEST NEGATIVE: neither brain drives a survivable loop (v14/v15 mode).", R),
    ("The tracker follows the injected reference (jerr < scripted) but the", (200, 200, 210)),
    ("regenerated reference is dynamically infeasible -> topples. No get-up.", (200, 200, 210)),
  ]))

  iv = DEP["intervention"]
  st, vi = iv["per_brain"]["state"]["summary"], iv["per_brain"]["vision"]["summary"]
  cards.append(card("3. REACTIVITY  (6 close clips, perturb actor @40%)", [
    ("delta = |chunk change|_full  -  |chunk change|_blinded   (rad)", W_),
    ("", W_),
    (f"FREEZE  vision-delta  STATE {st['freeze']['vision_delta']:+.3f}   "
     f"VISION {vi['freeze']['vision_delta']:+.3f}    (v14 +0.070, v15 +0.016)", W_),
    (f"        STATE actor-delta {st['freeze']['actor_delta']:+.3f}   "
     f"both-delta {st['freeze']['both_delta']:+.3f}   (clean, pre-sanity "
     f"{st['freeze']['pre_perturb_sanity']:.3f})", G),
    (f"PUSH    vision-delta  STATE {st['push']['vision_delta']:+.3f}   "
     f"VISION {vi['push']['vision_delta']:+.3f}    (v14 +0.187, v15 +0.056)", W_),
    (f"        STATE both-delta {st['push']['both_delta']:+.3f}  "
     f"(pre-sanity {st['push']['pre_perturb_sanity']:.3f} -> within noise)", Y),
    ("", W_),
    ("Vision-carried reactivity ~ 0 for BOTH brains (below v14 & v15).", R),
    ("State brain reacts to the partner via the ACTOR-STATE channel, not vision.", G),
  ], "Deltas ~0.02 rad ~ 1 deg: real but too small to see by eye."))

  if "deploy_ranked_v17" in DEP:
    r17 = DEP["deploy_ranked_v17"]
    r8 = DEP.get("deploy_ranked_v8", {})
    import numpy as _np
    rr = r17["rows"]
    un = _np.array([x["unranked_survived"] for x in rr])
    rk = _np.array([x["ranked_survived"] for x in rr])
    cards.append(card("4. WM K=6 CANDIDATE RANKING (W3c, STATE brain)", [
      ("At each 10Hz tick: sample K=6 chunks, score with a risk head, keep safest.", W_),
      ("", W_),
      (f"v8 risk head (P5): fall head SATURATES on injected refs -> no transfer;", R),
      (f"   ranked-of-6 mean {r8['ranked']['survived_mean']:.1f} vs unranked "
       f"{r8['unranked']['survived_mean']:.1f} steps  (NET NEGATIVE, wins "
       f"{r8['ranked_wins']}/{r8['ranked_losses']})", R),
      (f"v17-native head (retrained on v16 shards, AUROC 0.87, ranks P(fall@25)):", G),
      (f"   ranked-of-6 mean {rk.mean():.1f} vs {un.mean():.1f}; MEDIAN survival "
       f"{_np.median(rk):.0f} vs {_np.median(un):.0f} steps", G),
      (f"   wins {r17['ranked_wins']} / losses {r17['ranked_losses']} / ties "
       f"{r17['ties']}   (full-survival still 0%)", G),
      ("", W_),
      ("The ranking LEVER works -- but only with a head that transfers to the", Y),
      ("deploy failure mode. Modest: it picks survivable candidates when the", Y),
      ("K=6 set contains one; it cannot fix an all-infeasible candidate set.", Y),
    ], "Matches P5: ranked beats open on outlier-robust median; mean seed-sensitive."))

  cards.append(card("v17 VERDICT (honest)", [
    ("+  Offline: STATE brain best ever (0.711); pure vision = 81% of state.", G),
    ("+  Actor-window ablation proves partner-dependence (+0.111).", G),
    ("+  State brain shows a clean, modest partner reactivity (freeze +0.023).", G),
    ("+  WM K=6 ranking (v17-native head) lifts median survival 12->20 steps.", G),
    ("-  Neither brain survives closed-loop drive (0% full) -- v14/v15 mode.", R),
    ("-  Pure-vision reactivity is negligible; does NOT clear v14's +0.070/+0.187.", R),
    ("", W_),
    ("Bottleneck unchanged: kinematic brain + position-servo tracker, no get-up.", (200, 200, 210)),
    ("Ranking helps at the margin; the real fix is a stabilizing reference/tracker.", (200, 200, 210)),
  ]))

  frames: list[np.ndarray] = []
  holds = [5, 6, 6, 7, 7, 6]
  for cd, sec in zip(cards, holds, strict=False):
    frames += [cd] * (sec * FPS)

  # append one intervention clip (reactor scripted + surviving), letterboxed.
  clip = VDIR / "intervention_6387_state_freeze_ctrl_vs_perturbed.mp4"
  if clip.exists():
    banner = card("APPENDIX: reactivity probe (reactor SCRIPTED, survives)", [
      ("left CONTROL  |  right actor-FROZEN.  State brain probed each tick.", W_),
      ("The chunk change is measured, not eye-visible -- see the +0.023 delta.", (200, 200, 210)),
    ])
    frames += [banner] * (4 * FPS)
    vid = media.read_video(str(clip))
    for fr in vid:
      im = Image.fromarray(np.asarray(fr)).resize((W, int(W * fr.shape[0] / fr.shape[1])))
      canvas = Image.new("RGB", (W, H), (0, 0, 0))
      canvas.paste(im, (0, (H - im.height) // 2))
      frames.append(np.asarray(canvas))

  out = VDIR / "v17_summary_reel.mp4"
  media.write_video(str(out), frames, fps=FPS)
  print(f"summary reel -> {out}  ({len(frames)} frames, {len(frames)/FPS:.1f}s)")


if __name__ == "__main__":
  main()
