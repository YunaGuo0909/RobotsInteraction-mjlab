"""v20 action-reaction films via QPOS REPLAY (fixes the two-renderer ego-cam
corruption: with a world renderer active DURING a brain rollout the ego image the
brain reads is clobbered and the reactor falls spuriously -- Handshake survives
305/305 clean but 122 with record_video).

So we (1) run a CLEAN deterministic brain rollout (ego renderer only) and capture
the full qpos each step, then (2) render the world video STANDALONE (single raw
mujoco.Renderer) from those exact qpos. The video is therefore a faithful replay
of the trajectory whose survival we report.

Everything deterministic (det_seed) so the film is reproducible.

  MUJOCO_GL=egl MJLAB_MULTI_CLIP_JSON=<deploy json> uv run python vla_film_v20.py
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import cast

import mujoco
import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp.multi_commands import (
  MultiMotionCommand, MultiMotionCommandCfg)
from mjlab.utils.torch import configure_torch_backends

import vla_deploy_v17 as v17
import vla_deploy_v20 as d  # sets interx captions + client + default clips

VIDEO_DIR = d.VIDEO_DIR
FEASIBLE = d.FEASIBLE
CN = {"Handshake": "握手", "Wave": "挥手", "Point finger at": "指向对方",
      "High-five": "击掌", "Thumb up": "竖起大拇指", "Fly kiss": "飞吻",
      "Look back": "回头", "Posing": "摆姿势", "Rock-paper-scissors": "石头剪刀布",
      "Chat": "交谈"}
W, HH = 640, 480


def _replay_frames(clip_id, qpos_list, device):
  """Render the world view from a captured qpos trajectory with ONE raw renderer."""
  clip_idx = d.v18._CLIP2IDX[clip_id]
  env_cfg = load_env_cfg(d.v18.TASK_ID, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)
  for name in ("motion", "motion_b"):
    cmd = env_cfg.commands[name]
    assert isinstance(cmd, MultiMotionCommandCfg)
    cmd.ref_noise_enabled = False
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  cmd_a = cast(MultiMotionCommand, env.command_manager.get_term("motion"))
  cmd_b = cast(MultiMotionCommand, env.command_manager.get_term("motion_b"))
  clip_len = int(cmd_b.motion.lengths[clip_idx].item())
  env_origin = env.scene.env_origins[0].cpu().numpy()
  mid_a = cmd_a.motion.body_pos_w[clip_idx, :clip_len, 0].mean(0).cpu().numpy()
  mid_b = cmd_b.motion.body_pos_w[clip_idx, :clip_len, 0].mean(0).cpu().numpy()
  sep = float(np.linalg.norm(mid_a[:2] - mid_b[:2]))
  mid = (mid_a + mid_b) / 2.0 + env_origin
  m = env.sim.mj_model
  data = mujoco.MjData(m)
  cam = mujoco.MjvCamera()
  mujoco.mjv_defaultFreeCamera(m, cam)
  cam.lookat[:] = [float(mid[0]), float(mid[1]), 0.9]
  cam.distance = max(4.0, 2.2 + sep)
  cam.elevation = -12.0
  cam.azimuth = 90.0
  rend = mujoco.Renderer(m, height=HH, width=W)
  frames = []
  for q in qpos_list:
    data.qpos[:] = q
    mujoco.mj_forward(m, data)
    rend.update_scene(data, cam)
    frames.append(rend.render().copy())
  rend.close()
  env.close()
  del env
  torch.cuda.empty_cache()
  return frames, clip_len


def film(clips: tuple[str, ...] = (), n_clips: int = 10, seed: int = 0,
         device: str | None = None) -> None:
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  clip_list = list(clips) if clips else d._default_clips(n_clips)
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)
  cat_of = {str(r["clip"]): r["category"]
            for r in json.loads(FEASIBLE.read_text())["per_clip"]}
  cap_of = {str(r["clip"]): r["caption"]
            for r in json.loads(FEASIBLE.read_text())["per_clip"]}
  import mediapy as media
  sv = d.SmolVLAClientV20()
  manifest = []
  man_path = VIDEO_DIR / "film_manifest.json"
  if man_path.exists():
    manifest = json.loads(man_path.read_text())
  done = {(m["clip"], m["seed"]) for m in manifest if Path(m["path"]).exists()}
  try:
    for cid in clip_list:
      if (cid, seed) in done:
        continue
      # Clean rollouts (no world renderer) -> capture qpos + deterministic survival.
      r_scr = d.v18.deploy_rollout(cid, seed, "scripted", device,
                                   capture_qpos=True)
      r_brn = d.v18.deploy_rollout(cid, seed, "smolvla", device, smolvla=sv,
                                   det_seed=True, capture_qpos=True)
      f_scr, clip_len = _replay_frames(cid, r_scr["qpos"], device)
      f_brn, _ = _replay_frames(cid, r_brn["qpos"], device)
      cat = cat_of.get(cid, "")
      lab = f"{cat} / {CN.get(cat, '')}"
      surv_s = (f"upright {r_scr['survived']}/{clip_len}")
      surv_b = ("FULL-STAND" if r_brn["full_survive"]
                else f"fell @ {r_brn['survived']}/{clip_len}")
      f_scr = [v17._label(f, f"{lab} | reactor=SCRIPTED", f"{cid} {surv_s}")
               for f in f_scr]
      f_brn = [v17._label(f, f"{lab} | reactor=SmolVLA-v20", f"{cid} {surv_b}")
               for f in f_brn]
      n = max(len(f_scr), len(f_brn))
      f_scr += [f_scr[-1]] * (n - len(f_scr)) if f_scr else []
      f_brn += [f_brn[-1]] * (n - len(f_brn)) if f_brn else []
      comb = [np.concatenate([a, b], axis=1)
              for a, b in zip(f_scr, f_brn, strict=False)]
      out = VIDEO_DIR / f"actionreaction_{cid}_s{seed}_v20.mp4"
      if comb:
        media.write_video(str(out), comb, fps=d.v18.FPS)
      manifest = [m for m in manifest if not (m["clip"] == cid and m["seed"] == seed)]
      manifest.append({"clip": cid, "seed": seed, "category": cat,
                       "caption": cap_of.get(cid, ""),
                       "scripted_survived": r_scr["survived"],
                       "brain_survived": r_brn["survived"],
                       "brain_full": bool(r_brn["full_survive"]),
                       "clip_steps": clip_len, "path": str(out)})
      man_path.write_text(json.dumps(manifest, indent=2))
      print(json.dumps(manifest[-1]), flush=True)
  finally:
    sv.close()
  print(f"\nfilm manifest -> {man_path}")


if __name__ == "__main__":
  tyro.cli(film)
