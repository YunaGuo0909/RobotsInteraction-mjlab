"""v8 W2 world-model DATA COLLECTION.

Roll the trained dual-H1 tracker (model_15998) on the 40-clip v7 library with
RSI random starts across many small parallel envs, logging per control step:
  - the 368-dim world-model feature (both agents' compact state + subsampled
    next-25 reference windows for BOTH agents), via risk_head.build_feature;
  - per-agent fall flags (pelvis-z rule, matching the closed-loop ablation),
    per-agent mean joint tracking error (rad), clip id, and the done flag.
Windows + outcome labels are constructed offline in wm_train_risk.py so labeling
can be re-tuned from the raw log.

model_15998 predates W1's partner-aware obs (368-dim policy obs); we pop the
appended partner_* obs terms at runtime to restore the exact 332-dim obs the
checkpoint was trained with. No source files are touched.

Run:
  MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python \
    wm_collect_rollouts.py --num-envs 256 --total-steps 1500
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                                 "robot_project")))
from dyadic.worldmodel.risk_head import OFFSETS, build_feature  # noqa: E402

TASK = "Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi"
CKPT_DEFAULT = "logs/rsl_rl/h1_dual_tracking/2026-07-13_19-07-57/model_15998.pt"
FALL_Z = 0.5
FALL_HI = 0.4  # rob_z > ref_z + 0.4 => flying/launched => also a fall


def strip_partner_obs(env_cfg):
  for grp in ("actor", "critic"):
    og = env_cfg.observations[grp]
    og.terms = {k: v for k, v in og.terms.items() if "partner" not in k}


def agent_arrays(cmd, offsets):
  """Extract per-agent feature inputs from a MultiMotionCommand (all torch)."""
  ci, ts = cmd.clip_idx, cmd.time_steps
  L = cmd._clip_lengths
  root = cmd.robot_body_pos_w[:, 0]
  quat = cmd.robot_body_quat_w[:, 0]
  lv = cmd.robot_body_lin_vel_w[:, 0]
  av = cmd.robot_body_ang_vel_w[:, 0]
  jp = cmd.robot_joint_pos
  jv = cmd.robot_joint_vel
  ref_jp = cmd.joint_pos
  ref_anchor = cmd.body_pos_w[:, 0]
  cur_anchor = cmd.motion.body_pos_w[ci, ts, 0]  # no env origin (delta only)
  win_jp, win_and = [], []
  for k in offsets:
    fts = torch.minimum(ts + k, L - 1)
    win_jp.append(cmd.motion.joint_pos[ci, fts])
    win_and.append(cmd.motion.body_pos_w[ci, fts, 0] - cur_anchor)
  win_jp = torch.stack(win_jp, dim=1)   # (N,K,19)
  win_and = torch.stack(win_and, dim=1)  # (N,K,3)
  return dict(root=root, quat=quat, linvel=lv, angvel=av, jpos=jp, jvel=jv,
              ref_jp=ref_jp, ref_anchor=ref_anchor, win_jp=win_jp,
              win_and=win_and)


def main(
  checkpoint_file: str = CKPT_DEFAULT,
  out_dir: str = "mjlab_motions/wm_data",
  num_envs: int = 256,
  total_steps: int = 1500,
  warmup: int = 0,
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  os.makedirs(out_dir, exist_ok=True)

  env_cfg = load_env_cfg(TASK, play=False)  # play=False => RSI random_start
  agent_cfg = load_rl_cfg(TASK)
  env_cfg.scene.num_envs = num_envs
  for k in ("push_robot", "push_robot_b"):
    env_cfg.events.pop(k, None)
  strip_partner_obs(env_cfg)
  # Disable the early-termination bands (keep only time_out) so a failing robot
  # ACTUALLY collapses (pelvis < 0.5) instead of the grace-10 tilt/anchor/quality
  # bands resetting the shared episode first (which left the oracle-consistent
  # pelvis-z fall unobserved). Trajectories are re-segmented on clip-wrap/RSI via
  # the recorded time_step, so each segment is one continuous tracking attempt.
  env_cfg.terminations = {
    k: v for k, v in env_cfg.terminations.items() if k == "time_out"
  }

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(checkpoint_file, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_a = env.command_manager.get_term("motion")
  cmd_b = env.command_manager.get_term("motion_b")
  clip_names = [os.path.basename(f).replace("_a.npz", "").replace("_b.npz", "")
                for f in cmd_a.cfg.motion_files]
  print(f"library: {len(clip_names)} clips; num_envs={num_envs} "
        f"total_steps={total_steps}")

  N = num_envs
  T = total_steps
  feats = np.zeros((T, N, 368), dtype=np.float16)
  fall_a = np.zeros((T, N), dtype=bool)
  fall_b = np.zeros((T, N), dtype=bool)
  err_a = np.zeros((T, N), dtype=np.float16)
  err_b = np.zeros((T, N), dtype=np.float16)
  clip_id = np.zeros((T, N), dtype=np.int16)
  time_step = np.zeros((T, N), dtype=np.int16)
  done_f = np.zeros((T, N), dtype=bool)

  obs = wrapped.get_observations()
  t0 = time.time()
  for _ in range(warmup):
    with torch.no_grad():
      obs, _, _, _ = wrapped.step(policy(obs))

  for t in range(T):
    with torch.no_grad():
      a = agent_arrays(cmd_a, OFFSETS)
      b = agent_arrays(cmd_b, OFFSETS)
      feat = build_feature(
        a["root"], a["quat"], a["linvel"], a["angvel"], a["jpos"], a["jvel"],
        a["ref_jp"], a["ref_anchor"], a["win_jp"], a["win_and"],
        b["root"], b["quat"], b["linvel"], b["angvel"], b["jpos"], b["jvel"],
        b["ref_jp"], b["ref_anchor"], b["win_jp"], b["win_and"],
      )
      za_rob = a["root"][:, 2]; za_ref = cmd_a.body_pos_w[:, 0, 2]
      zb_rob = b["root"][:, 2]; zb_ref = cmd_b.body_pos_w[:, 0, 2]
      fa = (za_rob < FALL_Z) | (za_rob > za_ref + FALL_HI)
      fb = (zb_rob < FALL_Z) | (zb_rob > zb_ref + FALL_HI)
      ea = (cmd_a.joint_pos - cmd_a.robot_joint_pos).abs().mean(dim=-1)
      eb = (cmd_b.joint_pos - cmd_b.robot_joint_pos).abs().mean(dim=-1)

    feats[t] = feat.detach().to(torch.float16).cpu().numpy()
    fall_a[t] = fa.cpu().numpy()
    fall_b[t] = fb.cpu().numpy()
    err_a[t] = ea.detach().to(torch.float16).cpu().numpy()
    err_b[t] = eb.detach().to(torch.float16).cpu().numpy()
    clip_id[t] = cmd_a.clip_idx.to(torch.int16).cpu().numpy()
    time_step[t] = cmd_a.time_steps.to(torch.int16).cpu().numpy()

    with torch.no_grad():
      obs, _, dones, _ = wrapped.step(policy(obs))
    done_f[t] = dones.bool().cpu().numpy()

    if (t + 1) % 100 == 0:
      hz = (t + 1) * N / (time.time() - t0)
      print(f"  step {t + 1}/{T}  {hz:.0f} env-steps/s  "
            f"fall_b_rate={fall_b[:t + 1].mean():.3f}")

  out_path = os.path.join(out_dir, "rollouts.npz")
  np.savez_compressed(
    out_path, feats=feats, fall_a=fall_a, fall_b=fall_b, err_a=err_a,
    err_b=err_b, clip_id=clip_id, time_step=time_step, done=done_f,
    clip_names=np.array(clip_names), offsets=np.array(OFFSETS),
  )
  n_ep = int(done_f.sum())
  dt = (time.time() - t0) / 60
  print(f"\nwrote {out_path}  ({dt:.1f} min)")
  print(f"step-rows={T * N}  episodes(done)~={n_ep}  "
        f"clips_seen={len(np.unique(clip_id))}/{len(clip_names)}")
  print(f"fall_a_rate={fall_a.mean():.3f} fall_b_rate={fall_b.mean():.3f}")
  env.close()


if __name__ == "__main__":
  tyro.cli(main)
