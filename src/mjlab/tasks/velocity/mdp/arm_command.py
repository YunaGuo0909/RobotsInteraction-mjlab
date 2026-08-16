"""Arm-pose interaction command for physically-tracked upper-body control.

Samples a per-environment target vector for the H1 arm joints from a small
library of interaction poses (neutral / handshake / wave). The policy is
rewarded (see :func:`track_arm_pose`) for physically driving the arm joints to
the commanded target, so at deploy time we can command an interaction pose and
the arms are RL/torque-controlled rather than a kinematic overlay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


# H1 arm joints, in a fixed canonical order. The command vector and the arm
# tracking reward both index the robot joints through this order.
H1_ARM_JOINT_NAMES: tuple[str, ...] = (
  "left_shoulder_pitch",
  "left_shoulder_roll",
  "left_shoulder_yaw",
  "left_elbow",
  "right_shoulder_pitch",
  "right_shoulder_roll",
  "right_shoulder_yaw",
  "right_elbow",
)

# Interaction pose library. Each entry maps arm joint name -> target radians
# (joints omitted default to 0.0). All targets are within the H1 arm limits.
#   0: neutral (arms down)
#   1: right-hand handshake reach (shoulder forward, elbow bent)
#   2: right-hand wave (shoulder forward+out, elbow bent high)
#   3: both-arms neutral-down
H1_ARM_POSE_LIBRARY: tuple[dict[str, float], ...] = (
  {},  # neutral
  {"right_shoulder_pitch": -1.0, "right_elbow": 0.6},  # handshake
  {"right_shoulder_pitch": -1.4, "right_shoulder_roll": -0.6, "right_elbow": 1.0},  # wave
  {},  # both-arms neutral-down
)


class ArmPoseCommand(CommandTerm):
  """Per-env arm-joint target sampled from a discrete pose library."""

  cfg: ArmPoseCommandCfg

  def __init__(self, cfg: ArmPoseCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]

    # Resolve arm joint ids in the canonical order.
    self.arm_joint_ids, self.arm_joint_names = self.robot.find_joints(
      list(cfg.arm_joint_names), preserve_order=True
    )
    self.num_arm_joints = len(self.arm_joint_ids)

    # Build the pose library tensor [num_poses, num_arm_joints].
    name_to_col = {name: i for i, name in enumerate(cfg.arm_joint_names)}
    library = torch.zeros(
      len(cfg.pose_library), self.num_arm_joints, device=self.device
    )
    for row, pose in enumerate(cfg.pose_library):
      for jname, val in pose.items():
        library[row, name_to_col[jname]] = val
    self.pose_library = library

    # Optional real-interaction arm-pose bank for ``sampling="dataset"``. Each
    # row is an 8-D arm-joint vector drawn from real retargeted interaction
    # frames, so every sampled target is realistic AND physically balanceable
    # (it was held while balanced in a real motion), unlike raw joint-limit
    # sampling which includes many un-holdable poses.
    self.pose_bank: torch.Tensor | None = None
    if cfg.sampling == "dataset":
      assert cfg.arm_pose_bank_path is not None, (
        "sampling='dataset' requires arm_pose_bank_path"
      )
      bank_np = np.load(cfg.arm_pose_bank_path).astype("float32")
      assert bank_np.ndim == 2 and bank_np.shape[1] == self.num_arm_joints, (
        f"arm-pose bank must be [N, {self.num_arm_joints}], got {bank_np.shape}"
      )
      self.pose_bank = torch.from_numpy(bank_np).to(self.device)

    self.arm_command = torch.zeros(
      self.num_envs, self.num_arm_joints, device=self.device
    )
    self.pose_idx = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )
    self.metrics["error_arm_pose"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.arm_command

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.cfg.sampling == "dataset":
      self._resample_dataset(env_ids)
      return
    if self.cfg.sampling == "continuous":
      self._resample_continuous(env_ids)
      return
    idx = torch.randint(
      0, self.pose_library.shape[0], (len(env_ids),), device=self.device
    )
    self.pose_idx[env_ids] = idx
    self.arm_command[env_ids] = self.pose_library[idx]

  def _resample_continuous(self, env_ids: torch.Tensor) -> None:
    """Sample a continuous BOTH-arm target within the H1 arm joint limits.

    Each of the 8 arm joints is drawn uniformly within its own (soft) joint
    limit, then scaled by a per-env amplitude factor so a spread of small and
    large two-armed poses is represented. ~15% of envs are held at the neutral
    (all-zero) pose so standing remains in-distribution.
    """
    n = len(env_ids)
    # Per-env soft joint limits for the arm joints: [n, N, 2].
    limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self.arm_joint_ids]
    lo = limits[..., 0]
    hi = limits[..., 1]
    u = torch.rand(n, self.num_arm_joints, device=self.device)
    raw = lo + u * (hi - lo)  # uniform within each joint's limit
    amp_lo, amp_hi = self.cfg.amplitude_range
    amp = amp_lo + torch.rand(n, 1, device=self.device) * (amp_hi - amp_lo)
    target = torch.clamp(amp * raw, lo, hi)  # neutral is 0 -> amplitude scales it
    neutral_mask = torch.rand(n, device=self.device) < self.cfg.neutral_frac
    target[neutral_mask] = 0.0
    self.arm_command[env_ids] = target
    self.pose_idx[env_ids] = 0

  def _resample_dataset(self, env_ids: torch.Tensor) -> None:
    """Sample a BOTH-arm target from the real interaction arm-pose bank.

    Draws a random real interaction frame's 8-D arm pose per env, adds small
    Gaussian jitter, and clips to the soft joint limits. Because the target
    comes from a real (balanced) motion frame, it is realistic AND holdable,
    which removes the un-balanceable targets that taught the policy to freeze
    its arms under the ``continuous`` (joint-limit) sampler. ~``neutral_frac``
    of envs are held neutral so standing stays in-distribution.
    """
    assert self.pose_bank is not None
    n = len(env_ids)
    idx = torch.randint(0, self.pose_bank.shape[0], (n,), device=self.device)
    target = self.pose_bank[idx].clone()
    if self.cfg.jitter_std > 0.0:
      target = target + self.cfg.jitter_std * torch.randn_like(target)
    limits = self.robot.data.soft_joint_pos_limits[env_ids][:, self.arm_joint_ids]
    lo = limits[..., 0]
    hi = limits[..., 1]
    target = torch.clamp(target, lo, hi)
    neutral_mask = torch.rand(n, device=self.device) < self.cfg.neutral_frac
    target[neutral_mask] = 0.0
    self.arm_command[env_ids] = target
    self.pose_idx[env_ids] = 0

  def _update_command(self) -> None:
    pass

  def _update_metrics(self) -> None:
    current = self.robot.data.joint_pos[:, self.arm_joint_ids]
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    self.metrics["error_arm_pose"] += (
      torch.mean(torch.abs(self.arm_command - current), dim=1) / max_command_step
    )


@dataclass(kw_only=True)
class ArmPoseCommandCfg(CommandTermCfg):
  entity_name: str
  arm_joint_names: tuple[str, ...] = H1_ARM_JOINT_NAMES
  pose_library: tuple[dict[str, float], ...] = field(
    default_factory=lambda: H1_ARM_POSE_LIBRARY
  )
  sampling: str = "library"
  """Command sampling mode: ``"library"`` (discrete pose library, default),
  ``"continuous"`` (per-joint uniform BOTH-arm targets within the joint limits,
  scaled by a per-env amplitude drawn from ``amplitude_range``), or
  ``"dataset"`` (a random real interaction frame's 8-D arm pose from
  ``arm_pose_bank_path`` + small jitter -- realistic and balanceable)."""
  arm_pose_bank_path: str | None = None
  """Dataset mode: path to an ``[N, 8]`` .npy of real interaction arm poses
  (canonical H1 arm-joint order). Required when ``sampling="dataset"``."""
  jitter_std: float = 0.1
  """Dataset mode: std (rad) of Gaussian jitter added to each sampled real
  arm pose before clipping to the joint limits."""
  amplitude_range: tuple[float, float] = (0.4, 1.0)
  """Continuous mode: per-env amplitude factor range applied to the sampled
  within-limit arm target (neutral is 0, so this scales the reach amplitude)."""
  neutral_frac: float = 0.15
  """Continuous mode: fraction of envs held at the neutral all-zero pose so
  standing stays in-distribution."""

  def build(self, env: ManagerBasedRlEnv) -> ArmPoseCommand:
    return ArmPoseCommand(self, env)
