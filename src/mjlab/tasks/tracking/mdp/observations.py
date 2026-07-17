from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  subtract_frame_transforms,
)

from .commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def motion_anchor_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  pos, _ = subtract_frame_transforms(
    command.robot_anchor_pos_w,
    command.robot_anchor_quat_w,
    command.anchor_pos_w,
    command.anchor_quat_w,
  )

  return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  _, ori = subtract_frame_transforms(
    command.robot_anchor_pos_w,
    command.robot_anchor_quat_w,
    command.anchor_pos_w,
    command.anchor_quat_w,
  )
  mat = matrix_from_quat(ori)
  return mat[..., :2].reshape(mat.shape[0], -1)


def motion_future_joint_pos(
  env: ManagerBasedRlEnv, command_name: str, steps: int
) -> torch.Tensor:
  """Reference joint positions ``steps`` control-steps into the future.

  Look-ahead anticipation term: gives the policy the upcoming target pose so it
  can prepare instead of lagging. Future frame indices are clamped at the clip's
  end (last frame repeats), so end-of-clip envs just see the final pose.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  return command.future_joint_pos(steps).view(env.num_envs, -1)


def motion_future_anchor_pos_b(
  env: ManagerBasedRlEnv, command_name: str, steps: int
) -> torch.Tensor:
  """Future reference anchor position in the CURRENT robot anchor frame."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  pos, _ = subtract_frame_transforms(
    command.robot_anchor_pos_w,
    command.robot_anchor_quat_w,
    command.future_anchor_pos_w(steps),
    command.future_anchor_quat_w(steps),
  )
  return pos.view(env.num_envs, -1)


def motion_future_anchor_ori_b(
  env: ManagerBasedRlEnv, command_name: str, steps: int
) -> torch.Tensor:
  """Future reference anchor orientation in the CURRENT robot anchor frame."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  _, ori = subtract_frame_transforms(
    command.robot_anchor_pos_w,
    command.robot_anchor_quat_w,
    command.future_anchor_pos_w(steps),
    command.future_anchor_quat_w(steps),
  )
  mat = matrix_from_quat(ori)
  return mat[..., :2].reshape(mat.shape[0], -1)


# --- Partner-aware observations (v8 W1 reactive-coupling fix). ---
# Each agent's policy previously saw ONLY its own proprioception + own reference,
# so the two robots had zero reactive coupling (the "reaction" was an illusion of
# two independently-tracked world-frame clips sharing an origin). These terms give
# each agent the PARTNER's current root pose/velocity and hand (elbow-proxy)
# positions, all expressed in the OBSERVING agent's current anchor (torso) frame
# via the same ``subtract_frame_transforms`` convention as ``motion_anchor_pos_b``.
# ``command_name`` is the observing agent's command; ``partner_name`` is the other.


def _partner_hand_indexes(
  partner: MotionCommand, body_names: tuple[str, ...]
) -> list[int]:
  """Column indexes of ``body_names`` within the partner's tracked body list."""
  return [partner.cfg.body_names.index(n) for n in body_names]


def partner_root_pos_b(
  env: ManagerBasedRlEnv, command_name: str, partner_name: str
) -> torch.Tensor:
  """Partner anchor (root) position in the observing agent's anchor frame."""
  me = cast(MotionCommand, env.command_manager.get_term(command_name))
  other = cast(MotionCommand, env.command_manager.get_term(partner_name))
  pos, _ = subtract_frame_transforms(
    me.robot_anchor_pos_w,
    me.robot_anchor_quat_w,
    other.robot_anchor_pos_w,
    other.robot_anchor_quat_w,
  )
  return pos.view(env.num_envs, -1)


def partner_root_ori_b(
  env: ManagerBasedRlEnv, command_name: str, partner_name: str
) -> torch.Tensor:
  """Partner anchor orientation (2 rot-matrix columns) in the observing frame."""
  me = cast(MotionCommand, env.command_manager.get_term(command_name))
  other = cast(MotionCommand, env.command_manager.get_term(partner_name))
  _, ori = subtract_frame_transforms(
    me.robot_anchor_pos_w,
    me.robot_anchor_quat_w,
    other.robot_anchor_pos_w,
    other.robot_anchor_quat_w,
  )
  mat = matrix_from_quat(ori)
  return mat[..., :2].reshape(mat.shape[0], -1)


def partner_root_lin_vel_b(
  env: ManagerBasedRlEnv, command_name: str, partner_name: str
) -> torch.Tensor:
  """Partner anchor linear velocity rotated into the observing agent's frame."""
  me = cast(MotionCommand, env.command_manager.get_term(command_name))
  other = cast(MotionCommand, env.command_manager.get_term(partner_name))
  vel_b = quat_apply_inverse(me.robot_anchor_quat_w, other.robot_anchor_lin_vel_w)
  return vel_b.view(env.num_envs, -1)


def partner_hands_pos_b(
  env: ManagerBasedRlEnv,
  command_name: str,
  partner_name: str,
  body_names: tuple[str, ...] = ("left_elbow_link", "right_elbow_link"),
) -> torch.Tensor:
  """Partner hand-proxy (elbow) positions in the observing agent's anchor frame."""
  me = cast(MotionCommand, env.command_manager.get_term(command_name))
  other = cast(MotionCommand, env.command_manager.get_term(partner_name))
  idx = _partner_hand_indexes(other, body_names)
  n = len(idx)
  tgt_pos = other.robot_body_pos_w[:, idx]
  tgt_quat = other.robot_body_quat_w[:, idx]
  pos_b, _ = subtract_frame_transforms(
    me.robot_anchor_pos_w[:, None, :].repeat(1, n, 1),
    me.robot_anchor_quat_w[:, None, :].repeat(1, n, 1),
    tgt_pos,
    tgt_quat,
  )
  return pos_b.view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  num_bodies = len(command.cfg.body_names)
  pos_b, _ = subtract_frame_transforms(
    command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_body_pos_w,
    command.robot_body_quat_w,
  )

  return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  num_bodies = len(command.cfg.body_names)
  _, ori_b = subtract_frame_transforms(
    command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
    command.robot_body_pos_w,
    command.robot_body_quat_w,
  )
  mat = matrix_from_quat(ori_b)
  return mat[..., :2].reshape(mat.shape[0], -1)
