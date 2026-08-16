"""V20-step2 deploy: "reactor watches & responds" test with the
Inter-X simple-interaction brain (smolvla_v20.pt).

Reuses the entire v18 deploy machinery (vla_deploy_v18.deploy_rollout: the
noise-hardened cerebellum, MultiMotionCommand injection, ego cam, freeze/push
perturbation, deterministic-noise reactivity probe) but:
  * BRAIN   = smolvla_v20.pt, served by brain_server_v20 over the two-venv socket,
  * RANKER  = risk_head_v19 (K=6), via v17.RiskRankerV17(ckpt=risk_head_v19.pt),
  * CLIPS   = Inter-X simple interactions (registered in MULTI_CLIP_NAMES because
              interx_screen.json drives the -Dual-Multi-Noise clip library),
  * CAPTIONS= the Inter-X action-reaction annotations (vla_captions_interx.json).

Subcommands:
  deploy            3-arm survival (scripted / smolvla / smolvla_ranked_v19), seeds
  reactivity-driven brain-DRIVEN freeze/push probe (react_full - react_blind)
  film              scripted | smolvla side-by-side videos

  MUJOCO_GL=egl uv run python vla_deploy_v20.py deploy --seeds 0 1
  MUJOCO_GL=egl uv run python vla_deploy_v20.py reactivity-driven
  MUJOCO_GL=egl uv run python vla_deploy_v20.py film
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.utils.torch import configure_torch_backends

import vla_deploy_v17 as v17
import vla_deploy_v18 as v18

MUJOCO_ROOT = v18.MUJOCO_ROOT
V19_RISK = MUJOCO_ROOT / "models" / "worldmodel" / "risk_head_v19.pt"
V20_CKPT = MUJOCO_ROOT / "models" / "vla" / "smolvla_v20.pt"
CAPTIONS_INTERX = MUJOCO_ROOT / "mjlab_motions" / "vla_captions_interx.json"
FEASIBLE = (MUJOCO_ROOT / "robot_project" / "dyadic" / "closedloop"
            / "train_set_interx_feasible.json")
RESULTS_OUT = MUJOCO_ROOT / "robot_project" / "results" / "vla_deploy_v20.json"
VIDEO_DIR = MUJOCO_ROOT / "data" / "videos" / "v20"
LEROBOT_PY = v18.REPO_ROOT / ".venv_lerobot" / "bin" / "python"

# Point the shared deploy machinery at the Inter-X captions + output/video dirs.
v18.CAPTIONS = CAPTIONS_INTERX
v18._CAP_CACHE = None
v18.RESULTS_OUT = RESULTS_OUT
v18.VIDEO_DIR = VIDEO_DIR


class SmolVLAClientV20(v18.SmolVLAClient):
  """v18 socket client, but spawns brain_server_v20 (loads smolvla_v20.pt)."""

  def __init__(self, sock_path: str = "/tmp/vla_v20_deploy.sock",
               ckpt: str = str(V20_CKPT), attach: bool = False) -> None:
    import socket
    self.sock_path = sock_path
    self.proc = None
    if not attach:
      if os.path.exists(sock_path):
        os.unlink(sock_path)
      env = dict(os.environ)
      env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
      env["TOKENIZERS_PARALLELISM"] = "false"
      env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
      self.proc = subprocess.Popen(
        [str(LEROBOT_PY), "-m", "robot_project.vla.brain_server_v20",
         "--socket", sock_path, "--ckpt", ckpt],
        cwd=str(MUJOCO_ROOT), env=env)
    for _ in range(240):
      if os.path.exists(sock_path):
        break
      time.sleep(1)
    else:
      raise RuntimeError("brain server socket never appeared")
    self.conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    for _ in range(120):
      try:
        self.conn.connect(sock_path)
        break
      except OSError:
        time.sleep(1)
    else:
      raise RuntimeError("could not connect to brain server")
    r = self._rpc({"cmd": "ping"})
    self.chunk_len = int(r["chunk_len"])
    print(f"[SmolVLAClientV20] connected; chunk_len={self.chunk_len}", flush=True)


def _default_clips(n: int = 10) -> list[str]:
  """Balanced across the demo categories, lowest max joint-err first (best-
  tracking full-stand clips)."""
  man = json.loads(FEASIBLE.read_text())
  per = man["per_clip"]
  # keep only clips actually registered in the Multi task (npz present).
  reg = set(v18.MULTI_CLIP_NAMES)
  rows = [r for r in per if str(r["clip"]) in reg and r.get("full_stand")]
  from collections import defaultdict
  bycat: dict[str, list] = defaultdict(list)
  for r in rows:
    bycat[r["category"]].append(r)
  for c in bycat:
    bycat[c].sort(key=lambda r: max(r.get("jerr_a", 99), r.get("jerr_b", 99)))
  # round-robin across the "showcase" categories first.
  pref = ["Wave", "Handshake", "High-five", "Point finger at", "Thumb up",
          "Fly kiss", "Posing", "Look back", "Rock-paper-scissors", "Chat"]
  cats = [c for c in pref if c in bycat] + [c for c in bycat if c not in pref]
  out: list[str] = []
  it = {c: iter(bycat[c]) for c in cats}
  while len(out) < n and it:
    for c in list(it.keys()):
      try:
        out.append(str(next(it[c])["clip"]))
      except StopIteration:
        del it[c]
      if len(out) >= n:
        break
  return out


def deploy(seeds: tuple[int, ...] = (0, 1), clips: tuple[str, ...] = (),
           n_clips: int = 10, k: int = 6, device: str | None = None) -> None:
  """3-arm survival matrix: scripted (ceiling) / smolvla / smolvla_ranked_v19."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  clip_list = list(clips) if clips else _default_clips(n_clips)
  print(f"[deploy-v20] clips={clip_list}", flush=True)
  ranker = v17.RiskRankerV17(device, ckpt=V19_RISK)
  sv = SmolVLAClientV20()

  rows, done = [], set()
  if RESULTS_OUT.exists():
    prev = json.loads(RESULTS_OUT.read_text()).get("deploy", {}).get("rows", [])
    for r in prev:
      done.add((r["clip"], r["seed"]))
      rows.append(r)
    if rows:
      print(f"[resume] {len(rows)} rows already done", flush=True)
  try:
    for cid in clip_list:
      for seed in seeds:
        if (cid, seed) in done:
          continue
        r_scr = v18.deploy_rollout(cid, seed, "scripted", device)
        r_sv = v18.deploy_rollout(cid, seed, "smolvla", device, smolvla=sv)
        r_svr = v18.deploy_rollout(cid, seed, "smolvla", device, smolvla=sv,
                                   ranker=ranker, rank_k=k)
        row = {
          "clip": cid, "seed": seed, "clip_steps": r_scr["clip_steps"],
          "scripted_survived": r_scr["survived"], "scripted_full": r_scr["full_survive"],
          "smolvla_survived": r_sv["survived"], "smolvla_full": r_sv["full_survive"],
          "smolvla_jerr_deg": r_sv["jerr_b_mean_deg"],
          "smolvla_ranked_survived": r_svr["survived"],
          "smolvla_ranked_full": r_svr["full_survive"],
          "smolvla_ranked_jerr_deg": r_svr["jerr_b_mean_deg"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        v18._write_results("deploy", {"rows": rows, "clips": clip_list,
                                      "seeds": list(seeds), "K": k,
                                      "note": "partial"})
  finally:
    sv.close()

  def _rate(key):
    return round(float(np.mean([r[key] for r in rows])), 3) if rows else None

  def _median(key):
    xs = [r[key] for r in rows if r.get(key) is not None]
    return round(float(np.median(xs)), 1) if xs else None

  arms = {}
  for arm in ("scripted", "smolvla", "smolvla_ranked"):
    arms[arm] = {"full_rate": _rate(f"{arm}_full"),
                 "survived_median": _median(f"{arm}_survived")}
  summary = {"n_rollouts": len(rows), "K": k, "clips": clip_list,
             "seeds": list(seeds), "brain": V20_CKPT.name,
             "risk_head": V19_RISK.name,
             "cerebellum": str(v18.NOISE_CKPT.parent.name),
             "arms": arms, "rows": rows}
  print("\n=== V20 3-ARM DEPLOY SUMMARY ===")
  print(json.dumps(arms, indent=2))
  v18._write_results("deploy", summary)


def reactivity_driven(clips: tuple[str, ...] = (), n_clips: int = 8,
                      seed: int = 0, device: str | None = None) -> None:
  """Brain-DRIVEN reactivity probe on the v20 brain (freeze/push actor @40%);
  delta = react_full - react_blind (vision-transmitted reaction)."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  clip_list = list(clips) if clips else _default_clips(n_clips)
  sv = SmolVLAClientV20()
  out = {"seed": seed, "perturb_frac": 0.4, "push_vel_mps": v18.PUSH_VEL,
         "brain": V20_CKPT.name,
         "design": "BRAIN-DRIVEN reactor, actor perturbed, deterministic noise; "
                   "delta = react_full - react_blind (vision-transmitted)",
         "refs": {"v18_freeze": 0.030, "v19c3_offline_ratio": 1.23},
         "per_clip": []}
  agg = {p: [] for p in ("freeze", "push")}
  presan = {p: [] for p in ("freeze", "push")}
  done_clips = set()
  if RESULTS_OUT.exists():
    prev = json.loads(RESULTS_OUT.read_text()).get("reactivity_driven", {})
    for r in prev.get("per_clip", []):
      out["per_clip"].append(r); done_clips.add(r["clip"])
      for p in ("freeze", "push"):
        if r.get(p, {}).get("reactivity_delta") is not None:
          agg[p].append(r[p]["reactivity_delta"])
        if r.get(p, {}).get("pre_perturb_sanity") is not None:
          presan[p].append(r[p]["pre_perturb_sanity"])
  try:
    for cid in clip_list:
      if cid in done_clips:
        continue

      def _roll(perturb, bl):
        return v18.deploy_rollout(cid, seed, "smolvla", device, smolvla=sv,
                                  perturb=perturb, blind=bl, det_seed=True,
                                  record_chunk_joints=True)
      row = {"clip": cid}
      for ptype in ("freeze", "push"):
        fc, fp = _roll("none", False), _roll(ptype, False)
        bc, bp = _roll("none", True), _roll(ptype, True)
        rf = v18._chunk_div_by_step(fp, fc, post=True)
        rb = v18._chunk_div_by_step(bp, bc, post=True)
        pre = v18._chunk_div_by_step(fp, fc, post=False)
        delta = (round(rf - rb, 5) if rf is not None and rb is not None else None)
        row[ptype] = {"reactivity_delta": delta, "react_full": rf,
                      "react_blind": rb, "pre_perturb_sanity": pre,
                      "full_survived": fp["survived"], "clip_steps": fp["clip_steps"]}
        if delta is not None:
          agg[ptype].append(delta)
        if pre is not None:
          presan[ptype].append(pre)
      out["per_clip"].append(row)
      print(json.dumps(row), flush=True)
      v18._write_results("reactivity_driven", out)
  finally:
    sv.close()
  out["summary"] = {
    p: {"reactivity_delta_mean": round(float(np.mean(agg[p])), 5) if agg[p] else None,
        "pre_perturb_sanity_mean": round(float(np.mean(presan[p])), 5) if presan[p] else None,
        "n_clips": len(agg[p])} for p in ("freeze", "push")}
  print("\n=== V20 BRAIN-DRIVEN REACTIVITY ===")
  print(json.dumps(out["summary"], indent=2))
  v18._write_results("reactivity_driven", out)


def film(clips: tuple[str, ...] = (), n_clips: int = 10,
         seeds: tuple[int, ...] = (0,), device: str | None = None) -> None:
  """scripted | smolvla-driven side-by-side per clip (honest survival labels)."""
  import mediapy as media  # noqa: F401
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  clip_list = list(clips) if clips else _default_clips(n_clips)
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)
  cat_of = {str(r["clip"]): r["category"]
            for r in json.loads(FEASIBLE.read_text())["per_clip"]}
  sv = SmolVLAClientV20()
  manifest, done_fs = [], set()
  man_path = VIDEO_DIR / "film_manifest.json"
  if man_path.exists():
    manifest = json.loads(man_path.read_text())
    for m in manifest:
      if Path(m["path"]).exists():
        done_fs.add((m["clip"], m["seed"]))
  try:
    for cid in clip_list:
      for seed in seeds:
        if (cid, seed) in done_fs:
          continue
        scr = v18.deploy_rollout(cid, seed, "scripted", device, record_video=True)
        brn = v18.deploy_rollout(cid, seed, "smolvla", device, smolvla=sv,
                                 record_video=True)
        path = _write_sidebyside(cid, seed, scr, brn, cat_of.get(cid, ""))
        manifest.append({"clip": cid, "seed": seed, "category": cat_of.get(cid, ""),
                         "scripted_survived": scr["survived"],
                         "brain_survived": brn["survived"],
                         "brain_full": brn["full_survive"],
                         "clip_steps": scr["clip_steps"], "path": str(path)})
        print(json.dumps(manifest[-1]), flush=True)
        man_path.write_text(json.dumps(manifest, indent=2))
  finally:
    sv.close()
  print(f"\nfilm manifest -> {man_path}")


def _write_sidebyside(clip_id, seed, scr, brn, category) -> Path:
  import mediapy as media
  sf, bf = scr.get("frames") or [], brn.get("frames") or []
  n = max(len(sf), len(bf))
  surv_s = f"upright {len(sf)}/{scr['clip_steps']}"
  surv_b = ("FULL-STAND" if brn["full_survive"]
            else f"fell @ {brn['survived']}/{brn['clip_steps']}")
  lab = category or "interaction"
  sf = [v17._label(f, f"{lab} | reactor=SCRIPTED", f"{clip_id} {surv_s}") for f in sf]
  bf = [v17._label(f, f"{lab} | reactor=SmolVLA-v20", f"{clip_id} {surv_b}") for f in bf]
  sf += [sf[-1]] * (n - len(sf)) if sf else []
  bf += [bf[-1]] * (n - len(bf)) if bf else []
  comb = [np.concatenate([a, b], axis=1) for a, b in zip(sf, bf, strict=False)]
  out = VIDEO_DIR / f"actionreaction_{clip_id}_s{seed}_v20.mp4"
  if comb:
    media.write_video(str(out), comb, fps=v18.FPS)
  return out


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict({
    "deploy": deploy, "reactivity-driven": reactivity_driven, "film": film,
  })
