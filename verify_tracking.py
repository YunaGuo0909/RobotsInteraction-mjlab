"""Local render + pelvis-z verification for a trained mjlab tracking policy.

Rolls out a locally-saved checkpoint on a local motion NPZ (no WandB),
records reference vs. robot pelvis-z every control step, renders an
offscreen frame strip, and reports survival + pelvis-z banding.

This exists because the project's prior H1 tracker "flew" while joint
metrics looked fine; success here is judged by the robot pelvis staying
in the reference height band on the ground, verified by rendered frames.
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


def main(
  checkpoint_file: str,
  motion_file: str,
  out_dir: str,
  task_id: str = "Mjlab-Tracking-Flat-Unitree-G1",
  max_steps: int = 600,
  n_strip: int = 8,
  device: str | None = None,
):
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  motion_cmd = env_cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = motion_file
  motion_cmd.sampling_mode = "start"  # start at frame 0, deterministic
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)  # no perturbations during verify

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(checkpoint_file, map_location=device)
  policy = runner.get_inference_policy(device=device)

  command = cast(MotionCommand, env.command_manager.get_term("motion"))

  # Offscreen renderer following the torso.
  viewer_cfg = ViewerConfig(
    height=480,
    width=480,
    origin_type=ViewerConfig.OriginType.ASSET_ROOT,
    entity_name="robot",
    distance=3.0,
    elevation=-10.0,
    azimuth=90,
  )
  renderer = OffscreenRenderer(
    model=env.sim.mj_model,
    cfg=viewer_cfg,
    scene=env.scene,
    sim_model=env.sim.model,
  )
  renderer.initialize()

  ref_z, rob_z = [], []
  frames = []
  obs = wrapped.get_observations()

  survived_steps = 0
  terminated_early = False
  for step in range(max_steps):
    with torch.no_grad():
      actions = policy(obs)
    # reference for THIS step (pelvis == body_names[0])
    ref_z.append(float(command.body_pos_w[0, 0, 2].item()))
    rob_z.append(float(command.robot_body_pos_w[0, 0, 2].item()))
    renderer.update(env.sim.data)
    frames.append(renderer.render())

    obs, _, dones, _ = wrapped.step(actions)
    survived_steps = step + 1
    if bool(dones[0].item()):
      terminated = bool(env.termination_manager.terminated[0].item())
      timeout = bool(env.termination_manager.time_outs[0].item())
      terminated_early = terminated and not timeout
      break

  ref_z = np.asarray(ref_z)
  rob_z = np.asarray(rob_z)
  err = np.abs(rob_z - ref_z)

  # Build a horizontal frame strip.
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
    out / "verify_pelvis_z.npz", ref_z=ref_z, rob_z=rob_z, err=err
  )

  print("\n" + "=" * 60)
  print("RENDER-VERIFIED TRACKING RESULT")
  print("=" * 60)
  print(f"checkpoint : {checkpoint_file}")
  print(f"motion     : {motion_file}")
  print(f"steps run  : {survived_steps} (cap {max_steps})")
  print(f"terminated early (fell/flew/drifted): {terminated_early}")
  print(f"reached time-out (survived cap)     : {not terminated_early}")
  print("-" * 60)
  print(f"reference pelvis-z: min={ref_z.min():.3f} max={ref_z.max():.3f} "
        f"mean={ref_z.mean():.3f}")
  print(f"robot     pelvis-z: min={rob_z.min():.3f} max={rob_z.max():.3f} "
        f"mean={rob_z.mean():.3f}")
  print(f"|robot-ref| pelvis-z err: mean={err.mean():.3f} max={err.max():.3f}")
  print(f"robot z BELOW 0.5 (collapse) any step: {bool((rob_z < 0.5).any())}")
  print(f"robot z ABOVE ref+0.4 (fly)   any step: "
        f"{bool((rob_z > ref_z + 0.4).any())}")
  print(f"strip: {out/'verify_strip.png'}   video: {out/'verify_rollout.mp4'}")
  print("=" * 60)

  env.close()


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
