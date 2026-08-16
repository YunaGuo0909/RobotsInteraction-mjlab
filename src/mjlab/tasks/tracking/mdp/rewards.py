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

  Naturalness term. Floaty / out-of-phase stepping is the #1 "not human"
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

  Anti-crouch term. The per-body ``body_pos`` reward mixes all tracked bodies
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


def motion_root_lin_vel_xy_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  root_body_name: str = "pelvis",
) -> torch.Tensor:
  """Track the REFERENCE root HORIZONTAL (xy) linear velocity with an exp kernel.

  Step term (the most important "won't step" lever). The existing
  ``motion_body_lin_vel`` split term buries the root's horizontal velocity in a
  loose (std x1.3), whole-lower-body mean that also mixes the vertical channel, so
  translating toward the partner is barely rewarded and standing in place is a fine
  local optimum. This term isolates the root's world-frame xy velocity (pelvis =
  the floating base, index-0 tracked body) with a sharp kernel, directly rewarding
  the robot for matching the reference's forward/lateral travel -- i.e. for actually
  stepping toward the partner instead of hopping in place. On near-static clips the
  reference xy velocity is ~0 so the term simply rewards holding still (harmless);
  it only creates translation pressure on clips that genuinely travel.

  Reads sim (``robot_body_lin_vel_w``) and reference (``body_lin_vel_w``) at the
  root body, both indexed in ``cfg.body_names`` order (pelvis is first) and both in
  the world frame, so the comparison is convention-consistent (same as the other
  body-velocity terms).
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  idx = command.cfg.body_names.index(root_body_name)
  ref_vxy = command.body_lin_vel_w[:, idx, :2]
  sim_vxy = command.robot_body_lin_vel_w[:, idx, :2]
  error = torch.sum(torch.square(ref_vxy - sim_vxy), dim=-1)
  return torch.exp(-error / std**2)


def _ref_stance_swing(
  command: MotionCommand,
  ankle_body_names: tuple[str, ...],
  height_threshold: float,
  vz_threshold: float,
) -> tuple[list[int], torch.Tensor]:
  """Reference per-foot stance mask (dataset-QA rule) + the ankle body indexes.

  ``stance := (ref_ankle_z < height_threshold) AND (|ref_ankle_v_z| < vz_threshold)``
  computed from the REFERENCE ankle world height + vertical speed, matching
  :func:`foot_contact_phase_match`. Returns ``(idx, stance_mask[B, F])``.
  """
  idx = [command.cfg.body_names.index(n) for n in ankle_body_names]
  ref_z = command.body_pos_w[:, idx, 2]
  ref_vz = command.body_lin_vel_w[:, idx, 2].abs()
  ref_stance = (ref_z < height_threshold) & (ref_vz < vz_threshold)
  return idx, ref_stance


def foot_swing_clearance_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  ankle_body_names: tuple[str, ...] = ("left_ankle_link", "right_ankle_link"),
  std: float = 0.10,
  height_threshold: float = 0.15,
  vz_threshold: float = 0.30,
) -> torch.Tensor:
  """Reward the SWING foot tracking the REFERENCE foot height while it is airborne.

  Step term. ``foot_contact_phase_match`` rewards agreeing on WHEN each
  foot is in stance, but says nothing about HOW HIGH the swing foot lifts -- a
  policy can satisfy phase agreement with a tiny shuffle / hop-in-place. This term
  rewards the sim swing-foot height matching the reference swing-foot height, so
  reproducing a real leg swing (lift the foot to the reference clearance, then
  place it) beats a low shuffle. Active ONLY on feet the REFERENCE marks as SWING
  (the complement of the stance rule); frames with no swing foot (double support)
  return a neutral 1.0 so this never fights standing.

  Per-foot reward is ``exp(-(sim_z - ref_z)^2 / std^2)`` averaged over the swing
  feet. ``std`` ~ 0.10 m so a ~10 cm clearance miss halves the reward.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  idx, ref_stance = _ref_stance_swing(
    command, ankle_body_names, height_threshold, vz_threshold
  )
  ref_swing = (~ref_stance).float()  # [B, F]
  sim_z = command.robot_body_pos_w[:, idx, 2]
  ref_z = command.body_pos_w[:, idx, 2]
  per_foot = torch.exp(-torch.square(sim_z - ref_z) / std**2)  # [B, F]
  w = ref_swing.sum(dim=-1)
  r = (ref_swing * per_foot).sum(dim=-1)
  return torch.where(w > 0, r / w.clamp(min=1.0), torch.ones_like(r))


def foot_slip_cost(
  env: ManagerBasedRlEnv,
  command_name: str,
  ankle_body_names: tuple[str, ...] = ("left_ankle_link", "right_ankle_link"),
  height_threshold: float = 0.15,
  vz_threshold: float = 0.30,
  speed_clip: float = 1.0,
) -> torch.Tensor:
  """Penalize horizontal SLIP of a foot the REFERENCE marks as PLANTED (no-skate).

  Step term. A planted (stance) foot should be static on the ground; a foot
  that slides while "planted" is the classic skating artifact and also means the
  robot is not really pushing off to step. This returns the mean horizontal speed
  (m/s, clipped at ``speed_clip`` so a fall spike cannot dominate) of the sim ankle
  bodies over the feet the REFERENCE marks as stance; frames with no stance foot
  return 0. Used with a NEGATIVE weight so a well-planted foot (~<0.05 m/s) is
  nearly free while a skating foot (~0.3-1.0 m/s) is penalized.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  idx, ref_stance = _ref_stance_swing(
    command, ankle_body_names, height_threshold, vz_threshold
  )
  mask = ref_stance.float()  # [B, F]
  speed = torch.norm(command.robot_body_lin_vel_w[:, idx, :2], dim=-1).clamp(
    max=speed_clip
  )  # [B, F]
  w = mask.sum(dim=-1)
  cost = (mask * speed).sum(dim=-1)
  return torch.where(w > 0, cost / w.clamp(min=1.0), torch.zeros_like(cost))


def foot_placement_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  ankle_body_names: tuple[str, ...] = ("left_ankle_link", "right_ankle_link"),
  root_body_name: str = "pelvis",
  std: float = 0.15,
  height_threshold: float = 0.15,
  vz_threshold: float = 0.30,
) -> torch.Tensor:
  """Reward a PLANTED foot landing at the REFERENCE placement (relative to root).

  Step term (the "land near the reference landing point" half of the no-skate
  term). Measures each stance foot's HORIZONTAL position RELATIVE TO the robot's own
  root (pelvis), sim vs reference: ``(foot_xy - root_xy)``. Using the root-relative
  offset (not absolute world xy) isolates stride geometry / where the foot is placed
  under the body from any residual root-position tracking error, so it rewards the
  correct step length + stance width rather than double-counting root tracking.
  Active only on REFERENCE-stance feet; neutral 1.0 when no foot is planted.

  Per-foot reward ``exp(-||sim_rel - ref_rel||^2 / std^2)`` averaged over stance
  feet; ``std`` ~ 0.15 m.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  idx, ref_stance = _ref_stance_swing(
    command, ankle_body_names, height_threshold, vz_threshold
  )
  ridx = command.cfg.body_names.index(root_body_name)
  ref_rel = command.body_pos_w[:, idx, :2] - command.body_pos_w[:, ridx, None, :2]
  sim_rel = (
    command.robot_body_pos_w[:, idx, :2]
    - command.robot_body_pos_w[:, ridx, None, :2]
  )
  per_foot = torch.exp(
    -torch.sum(torch.square(sim_rel - ref_rel), dim=-1) / std**2
  )  # [B, F]
  mask = ref_stance.float()
  w = mask.sum(dim=-1)
  r = (mask * per_foot).sum(dim=-1)
  return torch.where(w > 0, r / w.clamp(min=1.0), torch.ones_like(r))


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
