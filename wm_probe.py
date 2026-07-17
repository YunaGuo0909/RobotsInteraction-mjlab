"""Probe: build the Multi dual-H1 env (play=False for RSI), load ckpt, step a few
times, and print the interfaces the world-model data collector needs."""

from __future__ import annotations

from dataclasses import asdict

import torch

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

CKPT = "logs/rsl_rl/h1_dual_tracking/2026-07-13_19-07-57/model_15998.pt"
TASK = "Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi"
DEV = "cuda:0"


def main():
  env_cfg = load_env_cfg(TASK, play=False)
  agent_cfg = load_rl_cfg(TASK)
  env_cfg.scene.num_envs = 8
  # --- runtime surgery: model_15998 predates W1's partner-aware obs (332 dims).
  # Pop the appended partner_* obs terms to restore the exact 332/548 layout. ---
  for grp in ("actor", "critic"):
    og = env_cfg.observations[grp]
    before = len(og.terms)
    og.terms = {k: v for k, v in og.terms.items() if "partner" not in k}
    print(f"{grp}: dropped {before - len(og.terms)} partner terms")
  n_pop = 0
  for k in ("push_robot", "push_robot_b"):
    if env_cfg.events.pop(k, None) is not None:
      n_pop += 1
  print("popped push events:", n_pop)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=DEV)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=DEV)
  runner.load(CKPT, map_location=DEV)
  policy = runner.get_inference_policy(device=DEV)

  cmd_a = env.command_manager.get_term("motion")
  cmd_b = env.command_manager.get_term("motion_b")
  print("cmd_a type:", type(cmd_a).__name__)
  print("motion_files n:", len(cmd_a.cfg.motion_files))
  print("first files:", [f.split('/')[-1] for f in cmd_a.cfg.motion_files[:3]])
  print("random_start:", getattr(cmd_a.cfg, "random_start", None))
  print("n_clips:", cmd_a.motion.n_clips, "max_len:", cmd_a.motion.max_len)
  print("lengths[:5]:", cmd_a.motion.lengths[:5].tolist())
  print("motion.joint_pos shape:", tuple(cmd_a.motion.joint_pos.shape))
  print("motion.body_pos_w shape:", tuple(cmd_a.motion.body_pos_w.shape))

  obs = wrapped.get_observations()
  ot = obs[0] if isinstance(obs, tuple) else obs
  print("obs type:", type(obs), "actor obs shape:", tuple(ot.shape))

  for step in range(3):
    with torch.no_grad():
      act = policy(obs)
    # feature-block probes (agent A)
    print(f"--- step {step} ---")
    print(" clip_idx:", cmd_a.clip_idx.tolist())
    print(" time_steps:", cmd_a.time_steps.tolist())
    print(" robot_body_pos_w:", tuple(cmd_a.robot_body_pos_w.shape),
          " z0:", cmd_a.robot_body_pos_w[:, 0, 2].tolist())
    print(" robot_joint_pos:", tuple(cmd_a.robot_joint_pos.shape))
    print(" robot_joint_vel:", tuple(cmd_a.robot_joint_vel.shape))
    print(" ref joint_pos:", tuple(cmd_a.joint_pos.shape))
    print(" ref body_pos_w:", tuple(cmd_a.body_pos_w.shape),
          " z0:", cmd_a.body_pos_w[:, 0, 2].tolist())
    # future frame index test
    fts = torch.minimum(cmd_a.time_steps + 25, cmd_a._clip_lengths - 1)
    fjp = cmd_a.motion.joint_pos[cmd_a.clip_idx, fts]
    print(" future(+25) joint_pos:", tuple(fjp.shape))
    obs, _, dones, _ = wrapped.step(act)
    print(" dones:", dones.tolist() if hasattr(dones, "tolist") else dones)

  env.close()
  print("PROBE OK")


if __name__ == "__main__":
  main()
