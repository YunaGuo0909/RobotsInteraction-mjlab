"""FK helper: reactor qpos (T,26) -> mjlab motion tensors, in a standalone H1 sim.

Reuses qpos_to_motion_npz's single-H1 sim + replay so a generator-produced
reactor reference can be injected into a MotionCommand's MotionLoader at runtime
(same body_pos_w/quat_w/lin_vel_w/ang_vel_w + joint_pos/vel layout the tracker
consumes). Also reconstructs (T,26) qpos back from an mjlab motion NPZ (to feed
the generator the GT actor trajectory).
"""

from __future__ import annotations

import numpy as np
import torch

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from qpos_to_motion_npz import QposMotion, _build_h1_sim, H1_JOINT_NAMES  # noqa: E402


class H1FK:
  """Standalone single-H1 sim for FK-replaying qpos into mjlab motion tensors."""

  def __init__(self, output_fps: float = 50.0, device: str = "cuda:0"):
    if device.startswith("cuda") and not torch.cuda.is_available():
      device = "cpu"
    self.device = device
    self.output_fps = output_fps
    self.scene, self.sim, self.robot, self.joint_idx = _build_h1_sim(device, output_fps)

  @torch.no_grad()
  def qpos_to_motion(self, qpos: np.ndarray) -> dict:
    """(T,26) qpos already at output_fps -> dict of mjlab motion tensors (torch)."""
    q = torch.from_numpy(np.asarray(qpos, np.float32)).to(self.device)
    T = q.shape[0]
    # finite-diff velocities directly (input already at output_fps)
    m = QposMotion.__new__(QposMotion)
    m.device = self.device
    m.output_dt = 1.0 / self.output_fps
    m.base_pos = q[:, 0:3]
    m.base_rot = q[:, 3:7]
    m.dof = q[:, 7:]
    m._velocities()  # sets base_lin_vel, dof_vel, base_ang_vel

    jp, jv, bp, bq, bl, ba = [], [], [], [], [], []
    self.scene.reset()
    for t in range(T):
      rs = self.robot.data.default_root_state.clone()
      rs[:, 0:3] = m.base_pos[t:t + 1]
      rs[:, :2] += self.scene.env_origins[:, :2]
      rs[:, 3:7] = m.base_rot[t:t + 1]
      rs[:, 7:10] = m.base_lin_vel[t:t + 1]
      rs[:, 10:] = m.base_ang_vel[t:t + 1]
      self.robot.write_root_state_to_sim(rs)
      jpos = self.robot.data.default_joint_pos.clone()
      jvel = self.robot.data.default_joint_vel.clone()
      jpos[:, self.joint_idx] = m.dof[t:t + 1]
      jvel[:, self.joint_idx] = m.dof_vel[t:t + 1]
      self.robot.write_joint_state_to_sim(jpos, jvel)
      self.sim.forward()
      self.scene.update(self.sim.mj_model.opt.timestep)
      jp.append(self.robot.data.joint_pos[0].cpu().numpy().copy())
      jv.append(self.robot.data.joint_vel[0].cpu().numpy().copy())
      bp.append(self.robot.data.body_link_pos_w[0].cpu().numpy().copy())
      bq.append(self.robot.data.body_link_quat_w[0].cpu().numpy().copy())
      bl.append(self.robot.data.body_link_lin_vel_w[0].cpu().numpy().copy())
      ba.append(self.robot.data.body_link_ang_vel_w[0].cpu().numpy().copy())
    return {
      "joint_pos": np.stack(jp), "joint_vel": np.stack(jv),
      "body_pos_w": np.stack(bp), "body_quat_w": np.stack(bq),
      "body_lin_vel_w": np.stack(bl), "body_ang_vel_w": np.stack(ba),
    }


def motion_npz_to_qpos(npz_path: str) -> np.ndarray:
  """mjlab motion NPZ -> (T,26) qpos. Root xyz/quat from body-0 world frame."""
  d = np.load(npz_path)
  root_pos = d["body_pos_w"][:, 0, :]      # (T,3)
  root_quat = d["body_quat_w"][:, 0, :]    # (T,4) wxyz
  joints = d["joint_pos"]                  # (T,19)
  return np.concatenate([root_pos, root_quat, joints], axis=1).astype(np.float32)
