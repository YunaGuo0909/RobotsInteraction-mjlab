"""Render an mjlab motion NPZ as a reference replay (no policy).

Sanity-checks that a converted motion looks like a feasible standing motion
before spending time training a tracker on it. Writes a frame strip + pelvis-z
stats.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.tracking.config.h1.env_cfgs import unitree_h1_flat_tracking_env_cfg
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

H1_JOINT_NAMES = [
  "left_hip_yaw",
  "left_hip_roll",
  "left_hip_pitch",
  "left_knee",
  "left_ankle",
  "right_hip_yaw",
  "right_hip_roll",
  "right_hip_pitch",
  "right_knee",
  "right_ankle",
  "torso",
  "left_shoulder_pitch",
  "left_shoulder_roll",
  "left_shoulder_yaw",
  "left_elbow",
  "right_shoulder_pitch",
  "right_shoulder_roll",
  "right_shoulder_yaw",
  "right_elbow",
]


def main(
  motion_file: str,
  out_dir: str,
  max_steps: int = 500,
  n_strip: int = 8,
  stride: int = 1,
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)

  data = np.load(motion_file)
  jp = torch.tensor(data["joint_pos"], dtype=torch.float32, device=device)
  bp = torch.tensor(data["body_pos_w"], dtype=torch.float32, device=device)
  bq = torch.tensor(data["body_quat_w"], dtype=torch.float32, device=device)
  T = jp.shape[0]

  scene = Scene(unitree_h1_flat_tracking_env_cfg().scene, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=SimulationCfg(), model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot: Entity = scene["robot"]
  joint_idx = robot.find_joints(H1_JOINT_NAMES, preserve_order=True)[0]

  viewer_cfg = ViewerConfig(
    height=480,
    width=480,
    origin_type=ViewerConfig.OriginType.ASSET_ROOT,
    entity_name="robot",
    distance=3.0,
    elevation=-10.0,
    azimuth=90,
  )
  renderer = OffscreenRenderer(model=sim.mj_model, cfg=viewer_cfg, scene=scene)
  renderer.initialize()

  scene.reset()
  frames = []
  pelvis_z = []
  steps = list(range(0, min(T, max_steps * stride), stride))
  for t in steps:
    root_states = robot.data.default_root_state.clone()
    root_states[:, 0:3] = bp[t : t + 1, 0]
    root_states[:, :2] += scene.env_origins[:, :2]
    root_states[:, 3:7] = bq[t : t + 1, 0]
    robot.write_root_state_to_sim(root_states)
    joint_pos = robot.data.default_joint_pos.clone()
    joint_pos[:, joint_idx] = jp[t : t + 1]
    robot.write_joint_state_to_sim(joint_pos, robot.data.default_joint_vel.clone())
    sim.forward()
    scene.update(sim.mj_model.opt.timestep)
    renderer.update(sim.data)
    frames.append(renderer.render())
    pelvis_z.append(float(bp[t, 0, 2].item()))

  pelvis_z = np.asarray(pelvis_z)
  idxs = np.linspace(0, len(frames) - 1, min(n_strip, len(frames))).astype(int)
  strip = np.concatenate([frames[i] for i in idxs], axis=1)
  import mediapy as media

  media.write_image(str(out / "reference_strip.png"), strip)
  media.write_video(str(out / "reference_replay.mp4"), frames, fps=50)
  print(
    f"Reference pelvis-z: min={pelvis_z.min():.3f} max={pelvis_z.max():.3f} "
    f"mean={pelvis_z.mean():.3f} std={pelvis_z.std():.3f}"
  )
  print(f"Rendered {len(frames)} frames. strip: {out / 'reference_strip.png'}")


if __name__ == "__main__":
  tyro.cli(main)
