from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.utils.lab_api.math import quat_apply_inverse

from .commands import MotionCommand
from .rewards import _get_body_indexes

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.scene_entity_config import SceneEntityCfg


def _persistent_violation(
  env: ManagerBasedRlEnv, raw: torch.Tensor, key: str, grace_steps: int
) -> torch.Tensor:
  """Fire only after a raw violation has held for ``grace_steps`` steps.

  Training-time termination grace: a per-env counter (stashed on the env, keyed
  by ``key``) increments while the raw condition is True and resets to 0 the
  moment it goes False, so the policy gets a window to recover from a wobble
  instead of dying on the first step. ``grace_steps <= 1`` short-circuits to the
  raw condition (no state, fully backward compatible -> play/eval stay strict).
  The counter self-heals after an episode reset: the reset places the robot at
  the reference pose, so the next step reads False and zeroes the counter.
  """
  if grace_steps <= 1:
    return raw
  store = getattr(env, "_term_grace_counters", None)
  if store is None:
    store = {}
    env._term_grace_counters = store  # type: ignore[attr-defined]
  counter = store.get(key)
  if counter is None or counter.shape[0] != env.num_envs:
    counter = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
  counter = torch.where(raw, counter + 1, torch.zeros_like(counter))
  store[key] = counter
  return counter >= grace_steps


def bad_anchor_pos(
  env: ManagerBasedRlEnv, command_name: str, threshold: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  return (
    torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=1) > threshold
  )


def bad_anchor_pos_z_only(
  env: ManagerBasedRlEnv,
  command_name: str,
  threshold: float,
  grace_steps: int = 1,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  raw = (
    torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1])
    > threshold
  )
  return _persistent_violation(env, raw, f"anchor_pos_z_{command_name}", grace_steps)


def bad_anchor_ori(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  command_name: str,
  threshold: float,
  grace_steps: int = 1,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]

  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  motion_projected_gravity_b = quat_apply_inverse(
    command.anchor_quat_w, asset.data.gravity_vec_w
  )

  robot_projected_gravity_b = quat_apply_inverse(
    command.robot_anchor_quat_w, asset.data.gravity_vec_w
  )

  raw = (
    motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]
  ).abs() > threshold
  return _persistent_violation(env, raw, f"anchor_ori_{command_name}", grace_steps)


def bad_joint_pos_tracking(
  env: ManagerBasedRlEnv,
  command_name: str,
  threshold: float,
  grace_steps: int = 1,
  joint_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """Terminate when mean-absolute joint-position tracking error exceeds a band.

  Training-only tracking-QUALITY termination: the per-env mean absolute error
  between the reference joint angles and the robot's joint angles, averaged over
  the actuated joints, in radians. Firing this makes "standing but not
  tracking" (survive-by-flailing) a dead end, not just a low-reward strategy. It
  reuses the same ``_persistent_violation`` grace counter as the standing bands
  so a brief posture excursion is forgiven but a sustained one resets the episode.
  The cfg omits this term entirely in play/eval, so eval semantics are unchanged.

  ``joint_names`` (v9 X1) restricts the error average to a joint subset. The
  quality band is applied to the UPPER-BODY joints only (arms + torso, where
  interaction reads), so the legs may deviate to keep balance without killing the
  episode. Names are matched (regex) against the robot's actuated joints,
  ``preserve_order`` so the subset indexes both the reference and sim tensors
  identically. Indices are resolved once and cached on the env.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  ref = command.joint_pos
  sim = command.robot_joint_pos
  if joint_names is not None:
    store = getattr(env, "_joint_track_ids", None)
    if store is None:
      store = {}
      env._joint_track_ids = store  # type: ignore[attr-defined]
    ids = store.get(command_name)
    if ids is None:
      ids = torch.tensor(
        command.robot.find_joints(list(joint_names), preserve_order=True)[0],
        device=env.device,
      )
      store[command_name] = ids
    ref = ref.index_select(1, ids)
    sim = sim.index_select(1, ids)
  err = (ref - sim).abs().mean(dim=-1)
  raw = err > threshold
  return _persistent_violation(env, raw, f"joint_track_{command_name}", grace_steps)


def bad_motion_body_pos(
  env: ManagerBasedRlEnv,
  command_name: str,
  threshold: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  body_indexes = _get_body_indexes(command, body_names)
  error = torch.norm(
    command.body_pos_relative_w[:, body_indexes]
    - command.robot_body_pos_w[:, body_indexes],
    dim=-1,
  )
  return torch.any(error > threshold, dim=-1)


def bad_motion_body_pos_z_only(
  env: ManagerBasedRlEnv,
  command_name: str,
  threshold: float,
  body_names: tuple[str, ...] | None = None,
  grace_steps: int = 1,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))

  body_indexes = _get_body_indexes(command, body_names)
  error = torch.abs(
    command.body_pos_relative_w[:, body_indexes, -1]
    - command.robot_body_pos_w[:, body_indexes, -1]
  )
  raw = torch.any(error > threshold, dim=-1)
  return _persistent_violation(env, raw, f"ee_body_pos_{command_name}", grace_steps)
