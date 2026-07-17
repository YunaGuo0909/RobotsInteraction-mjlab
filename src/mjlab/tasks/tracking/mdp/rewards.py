from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_error_magnitude

from .commands import MotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _get_body_indexes(
  command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
  return [
    i
    for i, name in enumerate(command.cfg.body_names)
    if (body_names is None) or (name in body_names)
  ]


def motion_global_anchor_position_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.sum(
    torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1
  )
  return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(
  env: ManagerBasedRlEnv, command_name: str, std: float
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
  return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_pos_relative_w[:, body_indexes]
      - command.robot_body_pos_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = (
    quat_error_magnitude(
      command.body_quat_relative_w[:, body_indexes],
      command.robot_body_quat_w[:, body_indexes],
    )
    ** 2
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_lin_vel_w[:, body_indexes]
      - command.robot_body_lin_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _get_body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_ang_vel_w[:, body_indexes]
      - command.robot_body_ang_vel_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def _named_body_indexes(command: MotionCommand, names: tuple[str, ...]) -> list[int]:
  """Positions of ``names`` within the command's tracked ``body_names`` list.

  ``robot_body_pos_w`` / ``body_pos_w`` are indexed in ``cfg.body_names`` order,
  so this maps a body name to its column in those tensors.
  """
  order = {n: i for i, n in enumerate(command.cfg.body_names)}
  return [order[n] for n in names]


def interaction_relative_anchor_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_name_b: str,
  std: float,
) -> torch.Tensor:
  """Track the REFERENCE inter-agent anchor (torso) displacement vector.

  Rhythm (arXiv 2603.02856) interaction-graph reward, single-edge form: reward
  the relative geometry between the two agents rather than each agent's absolute
  pose. Both commands carry absolute world-frame root references sharing the same
  env origin, so the origin cancels in the difference and this is the pure
  ref-vs-sim inter-torso displacement error.
  """
  ca = cast(MotionCommand, env.command_manager.get_term(command_name))
  cb = cast(MotionCommand, env.command_manager.get_term(command_name_b))
  d_ref = cb.anchor_pos_w - ca.anchor_pos_w
  d_sim = cb.robot_anchor_pos_w - ca.robot_anchor_pos_w
  error = torch.sum(torch.square(d_sim - d_ref), dim=-1)
  return torch.exp(-error / std**2)


def interaction_body_pair_distance_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_name_b: str,
  std: float,
  pairs: tuple[tuple[str, str], ...],
  contact_threshold: float = 0.35,
  contact_boost: float = 2.0,
) -> torch.Tensor:
  """Track a small cross-agent graph of key-body pairwise distances.

  Rhythm (arXiv 2603.02856) graph reward ``exp(-1/sigma * sum_ij w_ij ||d_ij^sim -
  d_ij^ref||^2)`` restricted to inter-agent edges, combined with the InterMimic
  (arXiv 2502.20390) contact-guided idea that pairs the reference marks as being
  in contact (small reference distance) matter more. Each edge ``(a, b)`` connects
  body ``a`` on agent A to body ``b`` on agent B; ``d`` is the Euclidean distance
  between the two bodies. World-frame absolute positions are used (the env origin
  cancels in each intra-edge distance), so this measures true inter-agent geometry
  and is invariant to each agent's own anchor re-framing.

  Contact-consistency: a reference distance below ``contact_threshold`` multiplies
  that edge's weight by ``1 + contact_boost`` (a discrete stand-in for Rhythm's
  continuous ``w_ij = w_max * exp(-gamma d)``), so contact frames dominate the
  accumulated error and are tracked more sharply.
  """
  ca = cast(MotionCommand, env.command_manager.get_term(command_name))
  cb = cast(MotionCommand, env.command_manager.get_term(command_name_b))
  a_names = tuple(p[0] for p in pairs)
  b_names = tuple(p[1] for p in pairs)
  ia = torch.tensor(_named_body_indexes(ca, a_names), device=env.device)
  ib = torch.tensor(_named_body_indexes(cb, b_names), device=env.device)

  # [B, P, 3] endpoints, absolute world frame.
  sim_d = torch.norm(ca.robot_body_pos_w[:, ia] - cb.robot_body_pos_w[:, ib], dim=-1)
  ref_d = torch.norm(ca.body_pos_w[:, ia] - cb.body_pos_w[:, ib], dim=-1)  # [B, P]

  w = torch.ones_like(ref_d)
  w = w + contact_boost * (ref_d < contact_threshold).float()
  err = (w * torch.square(sim_d - ref_d)).sum(-1) / w.sum(-1)  # weighted mean, [B]
  return torch.exp(-err / std**2)


def foot_contact_phase_match(
  env: ManagerBasedRlEnv,
  command_name: str,
  ankle_body_names: tuple[str, ...] = ("left_ankle_link", "right_ankle_link"),
  height_threshold: float = 0.15,
  vz_threshold: float = 0.30,
) -> torch.Tensor:
  """Reward agreement between the SIM and REFERENCE foot-contact (stance) state.

  v8 W1 naturalness term. Floaty / out-of-phase stepping is the #1 "not human"
  tell: the tracker can hit joint targets while its feet lift and plant at the
  wrong times relative to the reference. This rewards matching WHEN each foot is
  in stance, using the dataset-QA stance rule symmetrically for sim and ref:

      stance(foot) := (ankle_z < height_threshold) AND (|ankle_v_z| < vz_threshold)

  computed from ankle-body world height + vertical speed (``robot_body_*`` for the
  sim, ``body_*`` for the reference -- both indexed in ``cfg.body_names`` order and
  both include the shared env origin, whose z is 0, so absolute-height comparison
  is valid). Reward is the per-foot fraction of feet whose sim stance-state equals
  the reference stance-state, in [0, 1] (values {0, 0.5, 1} for two feet). No new
  contact sensor is needed and the same rule is applied to both sides, so it is a
  pure phase-agreement signal, not a stance-vs-swing detector tuning problem.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  idx = [command.cfg.body_names.index(n) for n in ankle_body_names]
  sim_z = command.robot_body_pos_w[:, idx, 2]
  sim_vz = command.robot_body_lin_vel_w[:, idx, 2].abs()
  sim_stance = (sim_z < height_threshold) & (sim_vz < vz_threshold)
  ref_z = command.body_pos_w[:, idx, 2]
  ref_vz = command.body_lin_vel_w[:, idx, 2].abs()
  ref_stance = (ref_z < height_threshold) & (ref_vz < vz_threshold)
  agree = (sim_stance == ref_stance).float().mean(dim=-1)
  return agree


def motion_pelvis_height_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  pelvis_body_name: str = "pelvis",
) -> torch.Tensor:
  """Track the pelvis WORLD HEIGHT (posture backbone) with a sharp exp kernel.

  v12 anti-crouch term. The per-body ``body_pos`` reward mixes all tracked bodies
  and lets the policy buy stability by lowering the pelvis + bending knees while
  its xy body positions stay on-reference. This term makes crouching directly
  expensive: an exp kernel on the squared pelvis-height error with a small ``std``
  (~0.05 m) so a few centimeters of pelvis sag already costs meaningful reward.

  Pelvis z is read from ``robot_body_pos_w`` (sim) and ``body_pos_w`` (reference),
  both indexed in ``cfg.body_names`` order and both including the shared env origin
  (z = 0), so the absolute-height comparison is valid (same convention as
  :func:`foot_contact_phase_match`).
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  idx = command.cfg.body_names.index(pelvis_body_name)
  sim_z = command.robot_body_pos_w[:, idx, 2]
  ref_z = command.body_pos_w[:, idx, 2]
  error = torch.square(sim_z - ref_z)
  return torch.exp(-error / std**2)


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)
