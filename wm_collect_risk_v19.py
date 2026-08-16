"""v19-C1 collection: SmolVLA-native candidate->fall data via a SIM-ORACLE fork.

At each 10 Hz replan tick of a SmolVLA-brain-DRIVEN rollout we sample K=6
candidate chunks, then for EACH candidate FORK the mjwarp sim (snapshot qpos/
qvel/act/ctrl/warmstart + command time_steps + action-manager buffers +
episode counters), inject that candidate, roll H=25 control steps under the
noise-hardened cerebellum, and label it fell=1 if the reactor terminates
(tracking-failure / low pelvis) within H, else 0. Then restore and continue the
REAL rollout on the unranked base candidate (cands[0]) so the collected states
match the unranked-SmolVLA deploy distribution (DAgger round-0 base).

Fork fidelity validated in wm_fork_roundtrip_test.py: restored 25-step pelvis
reproduces the true continuation to ~0.015 m (the sim's own chaotic-determinism
floor, far under the 0.46 m fall margin) -> the fork gives faithful, and
crucially PER-CANDIDATE COUNTERFACTUAL, labels (different candidates at the SAME
state get DIFFERENT labels -- the signal the v17 proxy head never had).

Feature is byte-identical to risk_head_v17 (406 = prop_b 51 + prop_a 51 +
cand joints 16x19), so wm_train_risk_v19 reuses that exact head/trainer.

  MUJOCO_GL=egl PYTORCH_NO_CUDA_MEMORY_CACHING=1 uv run python \
      wm_collect_risk_v19.py --seeds 0 1
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import torch
import tyro

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO.parent))
sys.path.insert(0, str(REPO))

import mjlab  # noqa: F401,E402
import mjlab.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import (  # noqa: E402
  load_env_cfg,
  load_rl_cfg,
  load_runner_cls,
)
from mjlab.tasks.tracking.mdp.multi_commands import (  # noqa: E402
  MultiMotionCommand,
  MultiMotionCommandCfg,
)
from mjlab.utils.torch import configure_torch_backends  # noqa: E402
from mjlab.viewer.offscreen_renderer import OffscreenRenderer  # noqa: E402
from mjlab.viewer.viewer_config import ViewerConfig  # noqa: E402

import vla_deploy_v18 as v18  # noqa: E402
from vla_collect import BRAIN_SUBSAMPLE, IMG_SIZE, _make_spec_fn, _proprio  # noqa: E402

N_JOINTS = 19
CHUNK_LEN = 16
FALL_H = 25
FALL_Z = 0.5
OUT_DIR = REPO.parent / "mjlab_motions" / "wm_risk_v19"


def _snapshot(env, cmd_a, cmd_b):
  d = env.sim.data
  s = {
    "qpos": d.qpos[:].clone(), "qvel": d.qvel[:].clone(),
    "ctrl": d.ctrl[:].clone(),
    "ts_a": cmd_a.time_steps.clone(), "ts_b": cmd_b.time_steps.clone(),
    "am": env.action_manager._action.clone(),
    "amp": env.action_manager._prev_action.clone(),
    "app": env.action_manager._prev_prev_action.clone(),
    "elb": env.episode_length_buf.clone(),
    "csc": int(env.common_step_counter),
  }
  for k in ("act", "qacc_warmstart"):
    try:
      s[k] = getattr(d, k)[:].clone()
    except Exception:  # noqa: BLE001
      s[k] = None
  return s


def _restore(env, cmd_a, cmd_b, s):
  d = env.sim.data
  d.qpos[:] = s["qpos"]; d.qvel[:] = s["qvel"]; d.ctrl[:] = s["ctrl"]
  if s["act"] is not None:
    d.act[:] = s["act"]
  if s["qacc_warmstart"] is not None:
    d.qacc_warmstart[:] = s["qacc_warmstart"]
  cmd_a.time_steps[:] = s["ts_a"]; cmd_b.time_steps[:] = s["ts_b"]
  env.action_manager._action[:] = s["am"]
  env.action_manager._prev_action[:] = s["amp"]
  env.action_manager._prev_prev_action[:] = s["app"]
  env.episode_length_buf[:] = s["elb"]
  env.common_step_counter = s["csc"]
  env._manual_reset_pending[:] = False
  env.sim.forward()


def _build(clip_id, seed, device):
  clip_idx = v18._CLIP2IDX[clip_id]
  env_cfg = load_env_cfg(v18.TASK_ID, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)
  for name in ("motion", "motion_b"):
    cmd = env_cfg.commands[name]
    assert isinstance(cmd, MultiMotionCommandCfg)
    cmd.ref_noise_enabled = False
    cmd.joint_position_range = (0.0, 0.0)
  env_cfg.scene.spec_fn = _make_spec_fn()
  torch.manual_seed(seed); np.random.seed(seed)
  agent_cfg = load_rl_cfg(v18.TASK_ID)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env.cfg.auto_reset = False  # forked lookahead must not reset in-place
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(v18.TASK_ID) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(str(v18.NOISE_CKPT), map_location=device)
  policy = runner.get_inference_policy(device=device)
  cmd_a = cast(MultiMotionCommand, env.command_manager.get_term("motion"))
  cmd_b = cast(MultiMotionCommand, env.command_manager.get_term("motion_b"))
  assign = torch.full((env.num_envs,), clip_idx, dtype=torch.long, device=device)
  for c in (cmd_a, cmd_b):
    c.pin_clip = True
    c.clip_idx[:] = assign
  env._multi_clip_ids = assign.clone()
  return env, wrapped, policy, cmd_a, cmd_b, clip_idx


def collect_clip(clip_id, seed, smolvla, device, K=6):
  env, wrapped, policy, cmd_a, cmd_b, clip_idx = _build(clip_id, seed, device)
  wrapped.env.reset()
  obs = wrapped.get_observations()
  clip_len = int(cmd_b.motion.lengths[clip_idx].item())
  env_origin = env.scene.env_origins[0]
  caption = v18._caption(clip_id)
  ego = OffscreenRenderer(
    model=env.sim.mj_model, cfg=ViewerConfig(height=IMG_SIZE, width=IMG_SIZE),
    scene=env.scene, sim_model=env.sim.model)
  ego.initialize()

  feats, labels, meta = [], [], []

  def lookahead():
    ol = wrapped.get_observations()
    fell = False; pmin = 1e9; lsurv = 0
    for i in range(FALL_H):
      with torch.no_grad():
        a = policy(ol)
      p = float(cmd_b.robot_anchor_pos_w[0, 2].item())
      pmin = min(pmin, p)
      ol, _, dones, _ = wrapped.step(a)
      lsurv = i + 1
      if bool(dones[0].item()) or p < FALL_Z:
        fell = True
        break
    return fell, pmin, lsurv

  survived = 0
  for step in range(clip_len):
    if step % BRAIN_SUBSAMPLE == 0:
      ego.update(env.sim.data, camera="ego_b")
      img_b = ego.render()
      prop_b = _proprio(cmd_b); prop_a = _proprio(cmd_a)
      cands = smolvla.sample(img_b, prop_b, caption, K)  # (K,16,28)
      snap = _snapshot(env, cmd_a, cmd_b)
      for k in range(cands.shape[0]):
        _restore(env, cmd_a, cmd_b, snap)
        v18.inject_chunk_multi(cmd_b, cands[k], clip_idx, clip_len,
                               env_origin, device)
        fell, pmin, lsurv = lookahead()
        cj = cands[k][:, :N_JOINTS].astype(np.float32)  # (16,19)
        feats.append(np.concatenate(
          [prop_b, prop_a, cj.reshape(-1)]).astype(np.float32))
        labels.append(np.float32(1.0 if fell else 0.0))
        meta.append((step, k, round(pmin, 4), lsurv))
      _restore(env, cmd_a, cmd_b, snap)
      # real base = unranked cands[0] (matches unranked-SmolVLA deploy).
      v18.inject_chunk_multi(cmd_b, cands[0], clip_idx, clip_len,
                             env_origin, device)
    with torch.no_grad():
      a = policy(obs)
    obs, _, dones, _ = wrapped.step(a)
    survived = step + 1
    if bool(dones[0].item()):
      break

  ego.close()
  env.close()
  del env, wrapped, policy
  torch.cuda.empty_cache()
  X = np.stack(feats) if feats else np.zeros((0, 406), np.float32)
  y = np.asarray(labels, np.float32)
  m = np.asarray(meta, np.float32)
  return {"clip": clip_id, "seed": seed, "clip_len": clip_len,
          "base_survived": survived, "X": X, "y": y, "meta": m}


def main(seeds: tuple[int, ...] = (0, 1),
         clips: tuple[str, ...] = v18.DEPLOY_CLIPS,
         device: str | None = None, K: int = 6) -> None:
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  sv = v18.SmolVLAClient()
  manifest_path = OUT_DIR / "manifest.json"
  manifest = (json.loads(manifest_path.read_text())
              if manifest_path.exists() else [])
  done = {(m["clip"], m["seed"]) for m in manifest}
  try:
    for cid in clips:
      for seed in seeds:
        if (cid, seed) in done:
          print(f"[skip] {cid} s{seed} (done)", flush=True)
          continue
        out_npz = OUT_DIR / f"{cid}_s{seed}.npz"
        t0 = time.time()
        try:
          r = collect_clip(cid, seed, sv, device, K=K)
        except Exception as e:  # noqa: BLE001
          print(f"[FAIL] {cid} s{seed}: {type(e).__name__}: {e}", flush=True)
          continue
        np.savez_compressed(out_npz, X=r["X"], y=r["y"], meta=r["meta"])
        info = {"clip": cid, "seed": seed, "clip_len": r["clip_len"],
                "base_survived": r["base_survived"], "n_rows": int(r["y"].size),
                "n_pos": int(r["y"].sum()), "pos_frac": round(float(r["y"].mean()), 3)
                if r["y"].size else None, "secs": round(time.time() - t0, 1),
                "path": str(out_npz)}
        manifest.append(info)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print("ROW " + json.dumps(info), flush=True)
  finally:
    sv.close()
  tot = sum(m["n_rows"] for m in manifest)
  pos = sum(m["n_pos"] for m in manifest)
  print(f"\nDONE {len(manifest)} rollouts | rows {tot} | pos {pos} "
        f"({100*pos/max(tot,1):.1f}%) -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
  tyro.cli(main)
