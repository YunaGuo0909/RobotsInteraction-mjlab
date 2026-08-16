"""Reward for physically tracking the commanded arm pose."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.tasks.velocity.mdp.arm_command import ArmPoseCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def track_arm_pose(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float = 0.5,
) -> torch.Tensor:
  """Reward tracking the commanded arm-joint target.

  ``exp(-mse(arm_joint_pos, arm_target) / std**2)`` over the arm joints only.
  Joint ids are taken from the command term so the reward and the command stay
  aligned regardless of joint ordering. ``std=0.5`` corresponds to ``k=4`` in
  ``exp(-k*mse)``.
  """
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, ArmPoseCommand), (
    f"track_arm_pose requires an ArmPoseCommand, got {type(term).__name__}"
  )
  asset: Entity = env.scene[term.cfg.entity_name]
  target = term.command  # [B, N]
  current = asset.data.joint_pos[:, term.arm_joint_ids]  # [B, N]
  mse = torch.mean(torch.square(current - target), dim=1)  # [B]
  env.extras["log"]["Metrics/arm_pose_error_mean"] = torch.mean(
    torch.sqrt(mse + 1e-8)
  )
  return torch.exp(-mse / std**2)
