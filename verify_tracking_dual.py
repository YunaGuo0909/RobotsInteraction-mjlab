"""Local render + per-agent pelvis-z verification for a DUAL-H1 tracking policy.

Rolls out a shared-weight dual-H1 tracking checkpoint on a pair of local motion
NPZs (agent A = ``motion`` <- qpos_p1, agent B = ``motion_b`` <- qpos_p2), records
BOTH agents' reference vs. robot pelvis-z every control step, renders an offscreen
frame strip showing both robots, and reports per-agent survival + pelvis-z banding.

Success (phase A3a) = BOTH robots stay UPRIGHT ON THE GROUND (pelvis-z banded, no
collapse below 0.5 m, no fly above ref+0.4 m) and the episode does not terminate
early. This is the honest dyadic-feasibility gate: a robot that flies/falls
terminates and is reported as NOT standing.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig


def _agent_stats(name, ref_z, rob_z, clip_steps):
  ref_z = np.asarray(ref_z)
  rob_z = np.asarray(rob_z)
  err = np.abs(rob_z - ref_z)
  collapsed = bool((rob_z < 0.5).any())
  flew = bool((rob_z > ref_z + 0.4).any())
  return {
    "agent": name,
    "ref_z_min": float(ref_z.min()),
    "ref_z_max": float(ref_z.max()),
    "ref_z_mean": float(ref_z.mean()),
    "rob_z_min": float(rob_z.min()),
    "rob_z_max": float(rob_z.max()),
    "rob_z_mean": float(rob_z.mean()),
    "err_mean": float(err.mean()),
    "err_max": float(err.max()),
    "collapsed": collapsed,
    "flew": flew,
    "standing": (not collapsed) and (not flew),
    "clip_steps": int(clip_steps),
  }


def main(
  checkpoint_file: str,
  motion_file: str,
  motion_file_b: str,
  out_dir: str,
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual",
  max_steps: int = 250,
  n_strip: int = 8,
  device: str | None = None,
):
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  for cmd_name, mf in (("motion", motion_file), ("motion_b", motion_file_b)):
    cmd = env_cfg.commands[cmd_name]
    assert isinstance(cmd, MotionCommandCfg)
    cmd.motion_file = mf
    cmd.sampling_mode = "start"
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(checkpoint_file, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_a = cast(MotionCommand, env.command_manager.get_term("motion"))
  cmd_b = cast(MotionCommand, env.command_manager.get_term("motion_b"))
  clip_steps = int(cmd_a.motion.time_step_total)

  # Camera framing BOTH robots: fixed world camera looking at their midpoint.
  mid_a = cmd_a.motion.body_pos_w[:, 0].mean(0)
  mid_b = cmd_b.motion.body_pos_w[:, 0].mean(0)
  sep = float(torch.norm(mid_a[:2] - mid_b[:2]).item())
  midpoint = ((mid_a + mid_b) / 2.0).cpu().numpy()
  viewer_cfg = ViewerConfig(
    height=480,
    width=640,
    origin_type=ViewerConfig.OriginType.WORLD,
    lookat=(float(midpoint[0]), float(midpoint[1]), 0.9),
    distance=max(4.0, 2.2 + sep),
    elevation=-12.0,
    azimuth=90,
  )
  renderer = OffscreenRenderer(
    model=env.sim.mj_model, cfg=viewer_cfg, scene=env.scene, sim_model=env.sim.model
  )
  renderer.initialize()

  ref_za, rob_za, ref_zb, rob_zb = [], [], [], []
  frames = []
  obs = wrapped.get_observations()

  survived_steps = 0
  terminated_early = False
  for step in range(max_steps):
    with torch.no_grad():
      actions = policy(obs)
    ref_za.append(float(cmd_a.body_pos_w[0, 0, 2].item()))
    rob_za.append(float(cmd_a.robot_body_pos_w[0, 0, 2].item()))
    ref_zb.append(float(cmd_b.body_pos_w[0, 0, 2].item()))
    rob_zb.append(float(cmd_b.robot_body_pos_w[0, 0, 2].item()))
    renderer.update(env.sim.data)
    frames.append(renderer.render())

    obs, _, dones, _ = wrapped.step(actions)
    survived_steps = step + 1
    if bool(dones[0].item()):
      terminated = bool(env.termination_manager.terminated[0].item())
      timeout = bool(env.termination_manager.time_outs[0].item())
      terminated_early = terminated and not timeout
      break

  stats_a = _agent_stats("A(robot)", ref_za, rob_za, clip_steps)
  stats_b = _agent_stats("B(robot_b)", ref_zb, rob_zb, clip_steps)

  idxs = np.linspace(0, len(frames) - 1, min(n_strip, len(frames))).astype(int)
  strip = np.concatenate([frames[i] for i in idxs], axis=1)
  try:
    import mediapy as media

    media.write_image(str(out / "verify_strip.png"), strip)
    media.write_video(str(out / "verify_rollout.mp4"), frames, fps=50)
  except Exception as e:  # pragma: no cover
    from PIL import Image

    Image.fromarray(strip).save(str(out / "verify_strip.png"))
    print(f"[warn] mediapy failed ({e}); saved PNG via PIL, skipped mp4")

  np.savez(
    out / "verify_pelvis_z.npz",
    ref_za=np.asarray(ref_za),
    rob_za=np.asarray(rob_za),
    ref_zb=np.asarray(ref_zb),
    rob_zb=np.asarray(rob_zb),
  )

  both_standing = (
    stats_a["standing"] and stats_b["standing"] and not terminated_early
  )

  print("\n" + "=" * 64)
  print("DUAL-H1 RENDER-VERIFIED TRACKING RESULT")
  print("=" * 64)
  print(f"checkpoint : {checkpoint_file}")
  print(f"motion A   : {motion_file}")
  print(f"motion B   : {motion_file_b}")
  print(f"clip steps : {clip_steps}   inter-agent pelvis-xy sep ~{sep:.2f} m")
  print(f"steps run  : {survived_steps} (cap {max_steps})")
  print(f"terminated early (either agent fell/flew/drifted): {terminated_early}")
  print("-" * 64)
  for s in (stats_a, stats_b):
    print(
      f"{s['agent']:>11}: ref-z[{s['ref_z_min']:.3f},{s['ref_z_max']:.3f}] "
      f"rob-z[{s['rob_z_min']:.3f},{s['rob_z_max']:.3f}] "
      f"err(mean {s['err_mean']:.3f}/max {s['err_max']:.3f}) "
      f"collapse={s['collapsed']} fly={s['flew']} STAND={s['standing']}"
    )
  print("-" * 64)
  print(f"BOTH agents standing on the ground: {both_standing}")
  print(f"strip: {out / 'verify_strip.png'}   video: {out / 'verify_rollout.mp4'}")
  print("=" * 64)

  import json

  (out / "verify_result.json").write_text(
    json.dumps(
      {
        "checkpoint": checkpoint_file,
        "motion_a": motion_file,
        "motion_b": motion_file_b,
        "steps_run": survived_steps,
        "max_steps": max_steps,
        "terminated_early": terminated_early,
        "both_standing": both_standing,
        "agent_a": stats_a,
        "agent_b": stats_b,
        "interagent_sep_m": sep,
      },
      indent=2,
    )
  )
  env.close()
  return both_standing


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
