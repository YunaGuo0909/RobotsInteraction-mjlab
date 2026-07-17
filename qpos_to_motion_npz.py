"""Convert our (T,26) H1 qpos motion into mjlab's tracking motion-NPZ layout.

Our H1 motion clips (data/retargeted_h1/*.npz, data/feasible_h1/*.npz) store a
``qpos`` array of shape (T, 26):

    [root_x, root_y, root_z, quat_w, quat_x, quat_y, quat_z, <19 joint angles>]

with the 19 joints in the Menagerie H1 body-tree order (which is exactly the H1
model qpos order). mjlab's MotionCommand expects a motion NPZ with per-body world
frames (body_pos_w / body_quat_w / body_lin_vel_w / body_ang_vel_w for ALL bodies
in H1-model order) plus joint_pos / joint_vel. Those world frames are obtained by
forward-kinematics: we write each frame's root + joint state into the H1 sim,
``sim.forward()``, and read back the body link states -- identical to mjlab's own
csv_to_npz replay, just fed from our qpos instead of a LAFAN1 CSV.

Root linear/angular velocities are finite-differenced from the interpolated root
pose; joint velocities from the joint angles. The output is resampled to
``--output-fps`` (default 50, matching the tracking task's 200 Hz sim / decim 4).

This keeps the velocity-consistency assert that csv_to_npz uses (body 0 lin/ang
vel must equal the differenced root vel), so a clip that passes replays
consistently in the H1 model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401  (ensures TYRO_FLAGS import side effects)
from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.tracking.config.h1.env_cfgs import unitree_h1_flat_tracking_env_cfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
  quat_slerp,
)

# H1 joint order (== model qpos order == our qpos[:, 7:] order).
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


def _load_qpos(path: str, key: str | None) -> np.ndarray:
  data = np.load(path)
  if key is not None:
    q = data[key]
  elif "qpos" in data:
    q = data["qpos"]
  elif "qpos_p1" in data:
    q = data["qpos_p1"]
  else:
    raise KeyError(f"No qpos key found in {path}; keys={list(data.keys())}")
  q = np.asarray(q, dtype=np.float32)
  assert q.ndim == 2 and q.shape[1] == 26, f"expected (T,26), got {q.shape}"
  return q


class QposMotion:
  """Interpolate a (T,26) qpos clip to output_fps and finite-difference vels."""

  def __init__(self, qpos: np.ndarray, input_fps: float, output_fps: float, device):
    self.device = device
    self.output_fps = output_fps
    self.output_dt = 1.0 / output_fps
    q = torch.from_numpy(qpos).to(torch.float32).to(device)
    self.base_pos_in = q[:, 0:3]
    self.base_rot_in = q[:, 3:7]  # already wxyz
    self.dof_in = q[:, 7:]
    self.input_frames = q.shape[0]
    self.input_dt = 1.0 / input_fps
    self.duration = (self.input_frames - 1) * self.input_dt
    self._interpolate()
    self._velocities()

  def _lerp(self, a, b, blend):
    return a * (1 - blend) + b * blend

  def _slerp(self, a, b, blend):
    out = torch.zeros_like(a)
    for i in range(a.shape[0]):
      out[i] = quat_slerp(a[i], b[i], float(blend[i]))
    return out

  def _interpolate(self):
    times = torch.arange(
      0, self.duration, self.output_dt, device=self.device, dtype=torch.float32
    )
    self.output_frames = times.shape[0]
    phase = times / self.duration
    i0 = (phase * (self.input_frames - 1)).floor().long()
    i1 = torch.minimum(i0 + 1, torch.tensor(self.input_frames - 1, device=self.device))
    blend = phase * (self.input_frames - 1) - i0
    self.base_pos = self._lerp(
      self.base_pos_in[i0], self.base_pos_in[i1], blend[:, None]
    )
    self.base_rot = self._slerp(self.base_rot_in[i0], self.base_rot_in[i1], blend)
    self.dof = self._lerp(self.dof_in[i0], self.dof_in[i1], blend[:, None])

  def _so3_derivative(self, rots, dt):
    q_prev, q_next = rots[:-2], rots[2:]
    q_rel = quat_mul(q_next, quat_conjugate(q_prev))
    omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
    return torch.cat([omega[:1], omega, omega[-1:]], dim=0)

  def _velocities(self):
    self.base_lin_vel = torch.gradient(self.base_pos, spacing=self.output_dt, dim=0)[0]
    self.dof_vel = torch.gradient(self.dof, spacing=self.output_dt, dim=0)[0]
    self.base_ang_vel = self._so3_derivative(self.base_rot, self.output_dt)


def _replay_to_npz(
  qpos: np.ndarray,
  output_name: str,
  robot: Entity,
  scene: Scene,
  sim: Simulation,
  joint_idx,
  input_fps: float,
  output_fps: float,
  check_velocity: bool,
) -> None:
  """FK-replay one (T,26) qpos clip through the H1 sim and save a motion NPZ."""
  motion = QposMotion(qpos, input_fps, output_fps, sim.device)
  print(
    f"Interpolated: {motion.input_frames} -> {motion.output_frames} frames "
    f"@ {output_fps} fps"
  )

  log: dict[str, Any] = {
    "fps": [output_fps],
    "joint_pos": [],
    "joint_vel": [],
    "body_pos_w": [],
    "body_quat_w": [],
    "body_lin_vel_w": [],
    "body_ang_vel_w": [],
  }

  scene.reset()
  max_vel_err = 0.0
  for t in range(motion.output_frames):
    root_states = robot.data.default_root_state.clone()
    root_states[:, 0:3] = motion.base_pos[t : t + 1]
    root_states[:, :2] += scene.env_origins[:, :2]
    root_states[:, 3:7] = motion.base_rot[t : t + 1]
    root_states[:, 7:10] = motion.base_lin_vel[t : t + 1]
    root_states[:, 10:] = motion.base_ang_vel[t : t + 1]
    robot.write_root_state_to_sim(root_states)

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    joint_pos[:, joint_idx] = motion.dof[t : t + 1]
    joint_vel[:, joint_idx] = motion.dof_vel[t : t + 1]
    robot.write_joint_state_to_sim(joint_pos, joint_vel)

    sim.forward()
    scene.update(sim.mj_model.opt.timestep)

    log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
    log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
    log["body_pos_w"].append(robot.data.body_link_pos_w[0, :].cpu().numpy().copy())
    log["body_quat_w"].append(robot.data.body_link_quat_w[0, :].cpu().numpy().copy())
    log["body_lin_vel_w"].append(
      robot.data.body_link_lin_vel_w[0, :].cpu().numpy().copy()
    )
    log["body_ang_vel_w"].append(
      robot.data.body_link_ang_vel_w[0, :].cpu().numpy().copy()
    )

    if check_velocity:
      lv_err = (
        (robot.data.body_link_lin_vel_w[0, 0] - motion.base_lin_vel[t]).abs().max()
      )
      av_err = (
        (robot.data.body_link_ang_vel_w[0, 0] - motion.base_ang_vel[t]).abs().max()
      )
      max_vel_err = max(max_vel_err, float(lv_err), float(av_err))

  for k in (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
  ):
    log[k] = np.stack(log[k], axis=0)

  if check_velocity:
    print(f"Max body-0 vs root vel mismatch: {max_vel_err:.2e}")
    torch.testing.assert_close(
      torch.tensor(max_vel_err), torch.tensor(0.0), atol=1e-3, rtol=0.0
    )
    print("Velocity-consistency assert PASSED.")

  out_path = Path(output_name)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(str(out_path), **log)
  print(
    f"[INFO] Saved mjlab motion NPZ: {out_path}  "
    f"(frames={log['joint_pos'].shape[0]}, bodies={log['body_pos_w'].shape[1]})"
  )


def _build_h1_sim(device: str, output_fps: float):
  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps
  scene = Scene(unitree_h1_flat_tracking_env_cfg().scene, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot: Entity = scene["robot"]
  joint_idx = robot.find_joints(H1_JOINT_NAMES, preserve_order=True)[0]
  return scene, sim, robot, joint_idx


def main(
  input_file: str,
  output_name: str,
  qpos_key: str | None = None,
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
  check_velocity: bool = True,
):
  """Convert one (T,26) H1 qpos array to an mjlab motion NPZ.

  Args:
    input_file: path to our .npz containing a (T,26) qpos array.
    output_name: path to output mjlab motion .npz.
    qpos_key: key inside the npz (default: qpos, else qpos_p1).
    input_fps / output_fps: source and target frame rates.
    device: torch device.
    check_velocity: run the FK velocity-consistency assert (mjlab's gate).
  """
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"

  qpos = _load_qpos(input_file, qpos_key)
  print(
    f"Loaded {input_file}: qpos {qpos.shape}, root-z "
    f"[{qpos[:, 2].min():.3f}, {qpos[:, 2].max():.3f}]"
  )
  scene, sim, robot, joint_idx = _build_h1_sim(device, output_fps)
  _replay_to_npz(
    qpos, output_name, robot, scene, sim, joint_idx,
    input_fps, output_fps, check_velocity,
  )


def pair(
  input_file: str,
  output_a: str,
  output_b: str,
  qpos_key_a: str = "qpos_p1",
  qpos_key_b: str = "qpos_p2",
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
  check_velocity: bool = True,
):
  """Convert BOTH agents of a paired dyadic clip to two mjlab motion NPZs.

  Emits ``output_a`` from ``qpos_key_a`` (agent A) and ``output_b`` from
  ``qpos_key_b`` (agent B) of the same clip, reusing one H1 sim. The two agents
  keep their original world root poses, so the paired NPZs reproduce the real
  dyadic spatial relationship when both are loaded into the dual-H1 tracking env.
  """
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"

  qa = _load_qpos(input_file, qpos_key_a)
  qb = _load_qpos(input_file, qpos_key_b)
  assert qa.shape[0] == qb.shape[0], (
    f"paired clips must share frame count; got A={qa.shape[0]} B={qb.shape[0]}"
  )
  print(f"Loaded pair {input_file}: A {qa.shape} B {qb.shape}")
  scene, sim, robot, joint_idx = _build_h1_sim(device, output_fps)
  print("--- agent A ---")
  _replay_to_npz(
    qa, output_a, robot, scene, sim, joint_idx,
    input_fps, output_fps, check_velocity,
  )
  print("--- agent B ---")
  _replay_to_npz(
    qb, output_b, robot, scene, sim, joint_idx,
    input_fps, output_fps, check_velocity,
  )


if __name__ == "__main__":
  import sys

  if len(sys.argv) > 1 and sys.argv[1] == "pair":
    sys.argv.pop(1)
    tyro.cli(pair)
  else:
    if len(sys.argv) > 1 and sys.argv[1] == "single":
      sys.argv.pop(1)
    tyro.cli(main)
