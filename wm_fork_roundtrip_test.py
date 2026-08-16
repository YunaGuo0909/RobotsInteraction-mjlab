"""Round-trip test: can we snapshot/restore mjwarp sim state faithfully?

If YES -> sim-oracle per-candidate labels are feasible (v19-C1 collection).
Builds the SAME scripted deploy env as vla_deploy_v18, steps N, snapshots
(qpos,qvel,act,ctrl,time_steps), rolls H steps recording pelvis-z, restores,
rolls H steps again, compares. Match => deterministic fork works.

  MUJOCO_GL=egl uv run python wm_fork_roundtrip_test.py
"""
from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import torch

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

import vla_deploy_v18 as v18  # noqa: E402


def snapshot(env, cmd_a, cmd_b):
  d = env.sim.data
  s = {
    "qpos": d.qpos[:].clone(),
    "qvel": d.qvel[:].clone(),
    "ctrl": d.ctrl[:].clone(),
    "ts_a": cmd_a.time_steps.clone(),
    "ts_b": cmd_b.time_steps.clone(),
    "am_action": env.action_manager._action.clone(),
    "am_prev": env.action_manager._prev_action.clone(),
    "am_prevprev": env.action_manager._prev_prev_action.clone(),
  }
  try:
    s["act"] = d.act[:].clone()
  except Exception:  # noqa: BLE001
    s["act"] = None
  try:
    s["qacc_ws"] = d.qacc_warmstart[:].clone()
  except Exception:  # noqa: BLE001
    s["qacc_ws"] = None
  return s


def restore(env, cmd_a, cmd_b, s):
  d = env.sim.data
  d.qpos[:] = s["qpos"]
  d.qvel[:] = s["qvel"]
  d.ctrl[:] = s["ctrl"]
  if s["act"] is not None:
    d.act[:] = s["act"]
  if s["qacc_ws"] is not None:
    d.qacc_warmstart[:] = s["qacc_ws"]
  cmd_a.time_steps[:] = s["ts_a"]
  cmd_b.time_steps[:] = s["ts_b"]
  env.action_manager._action[:] = s["am_action"]
  env.action_manager._prev_action[:] = s["am_prev"]
  env.action_manager._prev_prev_action[:] = s["am_prevprev"]
  env.sim.forward()


def main():
  configure_torch_backends()
  device = "cuda:0"
  clip_id = "6387"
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
  torch.manual_seed(0)
  np.random.seed(0)
  agent_cfg = load_rl_cfg(v18.TASK_ID)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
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
  wrapped.env.reset()
  obs = wrapped.get_observations()

  # Warm up 20 steps.
  for _ in range(20):
    with torch.no_grad():
      a = policy(obs)
    obs, _, _, _ = wrapped.step(a)

  H = 25

  def roll(obs_in):
    obs_l = obs_in
    pelvis = []
    for _ in range(H):
      with torch.no_grad():
        a = policy(obs_l)
      pelvis.append(float(cmd_b.robot_anchor_pos_w[0, 2].item()))
      obs_l, _, _, _ = wrapped.step(a)
    return np.array(pelvis)

  o_a = wrapped.get_observations()
  o_b = wrapped.get_observations()
  print("  stochastic-obs check (two get_observations in a row): actor maxdiff "
        f"{float((o_a['actor'] - o_b['actor']).abs().max()):.4f}")
  snap = snapshot(env, cmd_a, cmd_b)
  obs_snap = {k: obs[k].clone() for k in obs.keys()}  # noqa: SIM118
  p1 = roll(obs)
  restore(env, cmd_a, cmd_b, snap)
  obs2 = wrapped.get_observations()
  d = (obs2["actor"] - obs_snap["actor"]).abs()[0]
  idx = int(d.argmax())
  print(f"  actor argmax idx {idx}/{d.numel()} diff {float(d[idx]):.4f} "
        f"a={float(obs_snap['actor'][0, idx]):.4f} b={float(obs2['actor'][0, idx]):.4f}")
  print(f"  n dims with diff>0.1: {int((d > 0.1).sum())}")
  print("  top5 idx:", torch.topk(d, 5).indices.tolist())
  for k in obs_snap:
    print(f"  obs term {k}: shape {tuple(obs_snap[k].shape)} maxdiff "
          f"{float((obs2[k] - obs_snap[k]).abs().max()):.4f}")
  omax = max(float((obs2[k] - obs_snap[k]).abs().max()) for k in obs_snap)
  p2 = roll(obs2)
  print("obs restore max abs diff:", omax)
  print("pelvis roll1[:5]:", np.round(p1[:5], 5))
  print("pelvis roll2[:5]:", np.round(p2[:5], 5))
  print("max |p1-p2| over 25 steps:", float(np.abs(p1 - p2).max()))
  print("mean|p1-p2|:", float(np.abs(p1 - p2).mean()))
  env.close()


if __name__ == "__main__":
  main()
