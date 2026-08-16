"""Dual Unitree H1 flat tracking environment.

Two H1 entities ("robot" = agent A, "robot_b" = agent B) live in ONE scene and
ONE env. Each agent tracks its OWN reference clip via its own MotionCommand
(``motion`` <- qpos_p1, ``motion_b`` <- qpos_p2). A single shared-weight policy
sees the CONCATENATED per-agent observation and emits the CONCATENATED per-agent
action (agent A actuators then agent B actuators) -- this mirrors how the old
dyadic harness applied one per-agent policy to two robots.

Rewards are the SUM of the two agents' single-agent tracking rewards; the episode
terminates (OR) if EITHER agent violates the standing/tracking bands. Inter-agent
collision is ON (both entities share the same env origin, so their world-frame
references reproduce the real dyadic spatial relationship and the two robots can
touch). Everything else (the absolute-root-pose reward + root-height/tilt
termination "standing recipe") is reused from the single-H1 config.
"""

from __future__ import annotations

from mjlab.asset_zoo.robots import (
  H1_ACTION_SCALE,
  get_h1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.multi_commands import MultiMotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import (
  VELOCITY_RANGE,
  make_tracking_env_cfg,
)
from mjlab.utils.noise import UniformNoiseCfg as Unoise

# H1 arm chain ends at the elbow (no wrist link); 12 tracked bodies.
_H1_BODY_NAMES = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
)
_H1_EE_BODY_NAMES = (
  "left_ankle_link",
  "right_ankle_link",
  "left_elbow_link",
  "right_elbow_link",
)
_FOOT_FRICTION_RE = r"^(left|right)_foot[1-3]_collision$"

# Cross-agent interaction graph. Each edge connects a body on agent A to a
# body on agent B; the elbow links are H1's hand/wrist proxies (the arm chain
# ends at the elbow). Chosen from the already-tracked _H1_BODY_NAMES set: both
# agents' two hands (elbows) reaching to the partner torso, plus torso<->pelvis
# both ways -> 6 symmetric cross-pairs spanning the interaction topology.
_INTERACTION_PAIRS = (
  ("left_elbow_link", "torso_link"),
  ("right_elbow_link", "torso_link"),
  ("torso_link", "left_elbow_link"),
  ("torso_link", "right_elbow_link"),
  ("pelvis", "torso_link"),
  ("torso_link", "pelvis"),
)

# Look-ahead reference window: future ref frames added to the obs so the policy
# anticipates instead of degrading to a lagging PD-follower. At 50 Hz
# control, +5 steps = +0.1 s and +15 steps = +0.3 s. Indices clamp at clip end.
_LOOKAHEAD_STEPS = (5, 15)

# TWIST teacher-student (Ze et al.): the PRIVILEGED teacher gets a longer future
# reference window than the deployable student. On top of the student's two
# offsets (+0.1 s, +0.3 s) it also sees +0.6 s (30 steps) and +1.0 s (50 steps)
# at 50 Hz control => 4 future points total, for both agents. The extra horizon
# is privileged information the student must learn to act without.
_TEACHER_LOOKAHEAD_STEPS = (5, 15, 30, 50)

# Partner-aware obs: hand proxies (H1 arm chain ends at the elbow).
_PARTNER_HAND_BODIES = ("left_elbow_link", "right_elbow_link")

# Per-joint tracking split. H1 tracking uses body-space exp kernels (there
# is no per-joint qpos reward), so the "track upper strictly / relax lower"
# expressiveness split is applied to the per-body tracking terms by body subset.
# UPPER = arms + torso (elbow/shoulder/torso bodies) where the interaction reads;
# LOWER = pelvis + leg bodies, free to deviate for balance.
_UPPER_BODY_NAMES = (
  "torso_link",
  "left_shoulder_roll_link",
  "right_shoulder_roll_link",
  "left_elbow_link",
  "right_elbow_link",
)
_LOWER_BODY_NAMES = (
  "pelvis",
  "left_hip_roll_link",
  "right_hip_roll_link",
  "left_knee_link",
  "right_knee_link",
  "left_ankle_link",
  "right_ankle_link",
)
# Anti-crouch: for the position and orientation body-tracking terms only, the
# pelvis is promoted from the relaxed lower group into the strict upper group.
# Pelvis height/orientation is the posture backbone -- crouching (bent knees, wide
# stance, lowered/tilted pelvis) directly violates pelvis-z / pelvis-ori tracking,
# so making the pelvis strict for pos+ori removes the "buy stability by crouching"
# optimum without constraining the hips/knees/ankles (they stay in _LOWER_POSE and
# keep their balance freedom). The velocity split (lin/ang vel) is unchanged and
# still uses _UPPER_BODY_NAMES / _LOWER_BODY_NAMES (pelvis in lower).
_UPPER_POSE_BODY_NAMES = ("pelvis",) + _UPPER_BODY_NAMES
_LOWER_POSE_BODY_NAMES = (
  "left_hip_roll_link",
  "right_hip_roll_link",
  "left_knee_link",
  "right_knee_link",
  "left_ankle_link",
  "right_ankle_link",
)
# Upper-body actuated joints (torso + both shoulders pitch/roll/yaw + both
# elbows = 9). The tracking-quality termination is restricted to these so the
# legs may deviate to balance without dying.
_UPPER_JOINT_NAMES = (
  "torso",
  "left_shoulder_pitch",
  "left_shoulder_roll",
  "left_shoulder_yaw",
  "left_elbow",
  "right_shoulder_pitch",
  "right_shoulder_roll",
  "right_shoulder_yaw",
  "right_elbow",
)
# Split factors: UPPER weight x1.5 / sigma tightened 20%; LOWER weight x0.6 /
# sigma loosened 30%. Multipliers apply to each term's per-half share (w/2), so
# the total tracking-reward mass is preserved to within ~5%.
_UPPER_W, _UPPER_STD = 1.5 / 2.0, 0.8
_LOWER_W, _LOWER_STD = 0.6 / 2.0, 1.3
# Upper-body crispness: the position term's upper share is bumped one more
# notch (display weight 1.5 -> 2.0, i.e. per-half 2.0/2.0 = 1.0) and its upper
# kernel tightened another 10% (0.8 -> 0.72). Applied to motion_body_pos only;
# the other split terms (ori/lin_vel/ang_vel) keep _UPPER_W/_UPPER_STD.
_UPPER_POS_W, _UPPER_POS_STD = 2.0 / 2.0, 0.8 * 0.9

# Virtual-root-assist curriculum (train only).
_ASSIST_FRAC = 0.30
_ASSIST_ANNEAL_ITERS = 6000
_ASSIST_STEPS_PER_ITER = 24
_H1_TOTAL_MASS_CACHE: float | None = None


def _h1_total_mass() -> float:
  """Total mass (kg) of one H1, summed from the compiled spec (cached)."""
  global _H1_TOTAL_MASS_CACHE
  if _H1_TOTAL_MASS_CACHE is None:
    from mjlab.asset_zoo.robots.unitree_h1.h1_constants import get_spec

    _H1_TOTAL_MASS_CACHE = float(get_spec().compile().body_mass.sum())
  return _H1_TOTAL_MASS_CACHE


def _partner_of(command_name: str) -> str:
  return "motion_b" if command_name == "motion" else "motion"


def _partner_terms(command_name: str, corrupt: bool) -> dict[str, ObservationTermCfg]:
  """Partner root pose/vel + hand positions in the OBSERVING agent's anchor frame.

  Reactive coupling: without these, each agent sees only its own proprio +
  own reference, so the pair had no reactive coupling. These 5 terms (18 dims/agent
  = 3 root pos + 6 root ori + 3 root lin vel + 6 two-hand pos) let each policy react
  to the partner. On the actor they carry modest noise (like the other robot-state
  terms: partner pose observed at anchor-term noise, velocity at vel-term noise);
  the critic (corrupt=False) sees them clean.
  """
  partner = _partner_of(command_name)
  return {
    "partner_root_pos_b": ObservationTermCfg(
      func=mdp.partner_root_pos_b,
      params={"command_name": command_name, "partner_name": partner},
      noise=Unoise(n_min=-0.05, n_max=0.05) if corrupt else None,
    ),
    "partner_root_ori_b": ObservationTermCfg(
      func=mdp.partner_root_ori_b,
      params={"command_name": command_name, "partner_name": partner},
      noise=Unoise(n_min=-0.05, n_max=0.05) if corrupt else None,
    ),
    "partner_root_lin_vel_b": ObservationTermCfg(
      func=mdp.partner_root_lin_vel_b,
      params={"command_name": command_name, "partner_name": partner},
      noise=Unoise(n_min=-0.2, n_max=0.2) if corrupt else None,
    ),
    "partner_hands_pos_b": ObservationTermCfg(
      func=mdp.partner_hands_pos_b,
      params={
        "command_name": command_name,
        "partner_name": partner,
        "body_names": _PARTNER_HAND_BODIES,
      },
      noise=Unoise(n_min=-0.05, n_max=0.05) if corrupt else None,
    ),
  }


def _lookahead_terms(
  command_name: str,
  corrupt: bool,
  steps: tuple[int, ...] = _LOOKAHEAD_STEPS,
) -> dict[str, ObservationTermCfg]:
  """Future ref joint pos + anchor pose (in current robot frame) per offset.

  Mirrors the current-frame command / anchor terms. Anchor terms carry the same
  corruption noise as their present-frame counterparts on the actor; the critic
  (corrupt=False) sees them clean. Future joint pos is noise-free, like the
  present-frame ``command`` term. ``steps`` selects the look-ahead offsets
  (default = the student window; the TWIST teacher passes a longer window).
  """
  terms: dict[str, ObservationTermCfg] = {}
  for s in steps:
    terms[f"future_joint_pos_{s}"] = ObservationTermCfg(
      func=mdp.motion_future_joint_pos,
      params={"command_name": command_name, "steps": s},
    )
    terms[f"future_anchor_pos_b_{s}"] = ObservationTermCfg(
      func=mdp.motion_future_anchor_pos_b,
      params={"command_name": command_name, "steps": s},
      noise=Unoise(n_min=-0.25, n_max=0.25) if corrupt else None,
    )
    terms[f"future_anchor_ori_b_{s}"] = ObservationTermCfg(
      func=mdp.motion_future_anchor_ori_b,
      params={"command_name": command_name, "steps": s},
      noise=Unoise(n_min=-0.05, n_max=0.05) if corrupt else None,
    )
  return terms


def _actor_terms(command_name: str) -> dict[str, ObservationTermCfg]:
  """Per-agent proprio + reference obs (with training corruption)."""
  return {
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": command_name}
    ),
    "motion_anchor_pos_b": ObservationTermCfg(
      func=mdp.motion_anchor_pos_b,
      params={"command_name": command_name},
      noise=Unoise(n_min=-0.25, n_max=0.25),
    ),
    "motion_anchor_ori_b": ObservationTermCfg(
      func=mdp.motion_anchor_ori_b,
      params={"command_name": command_name},
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    **_lookahead_terms(command_name, corrupt=True),
    **_partner_terms(command_name, corrupt=True),
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": f"{_entity_of(command_name)}/imu_lin_vel"},
      noise=Unoise(n_min=-0.5, n_max=0.5),
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": f"{_entity_of(command_name)}/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      params={"biased": True, "asset_cfg": SceneEntityCfg(_entity_of(command_name))},
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.5, n_max=0.5),
      params={"asset_cfg": SceneEntityCfg(_entity_of(command_name))},
    ),
    "actions": ObservationTermCfg(
      func=mdp.last_action, params={"action_name": f"joint_pos_{command_name}"}
    ),
  }


def _critic_terms(
  command_name: str,
  lookahead_steps: tuple[int, ...] = _LOOKAHEAD_STEPS,
) -> dict[str, ObservationTermCfg]:
  return {
    "command": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": command_name}
    ),
    "motion_anchor_pos_b": ObservationTermCfg(
      func=mdp.motion_anchor_pos_b, params={"command_name": command_name}
    ),
    "motion_anchor_ori_b": ObservationTermCfg(
      func=mdp.motion_anchor_ori_b, params={"command_name": command_name}
    ),
    **_lookahead_terms(command_name, corrupt=False, steps=lookahead_steps),
    **_partner_terms(command_name, corrupt=False),
    "body_pos": ObservationTermCfg(
      func=mdp.robot_body_pos_b, params={"command_name": command_name}
    ),
    "body_ori": ObservationTermCfg(
      func=mdp.robot_body_ori_b, params={"command_name": command_name}
    ),
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": f"{_entity_of(command_name)}/imu_lin_vel"},
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": f"{_entity_of(command_name)}/imu_ang_vel"},
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"asset_cfg": SceneEntityCfg(_entity_of(command_name))},
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      params={"asset_cfg": SceneEntityCfg(_entity_of(command_name))},
    ),
    "actions": ObservationTermCfg(
      func=mdp.last_action, params={"action_name": f"joint_pos_{command_name}"}
    ),
  }


def _entity_of(command_name: str) -> str:
  return "robot" if command_name == "motion" else "robot_b"


def _split_body_term(
  command_name: str,
  base_name: str,
  func,
  base_weight: float,
  base_std: float,
  upper_names: tuple[str, ...] = _UPPER_BODY_NAMES,
  lower_names: tuple[str, ...] = _LOWER_BODY_NAMES,
  upper_w: float = _UPPER_W,
  upper_std: float = _UPPER_STD,
) -> dict[str, RewardTermCfg]:
  """UPPER/LOWER split of one per-body exp-kernel tracking term.

  ``upper_names`` / ``lower_names`` select which tracked bodies fall in each half
  (the pelvis is in the upper half for the pos/ori terms). ``upper_w`` /
  ``upper_std`` override the upper-half weight / sigma multipliers (the position
  term bumps its upper share). The lower half always uses _LOWER_W/_LOWER_STD.
  """
  p = command_name
  return {
    f"{base_name}_upper_{p}": RewardTermCfg(
      func=func,
      weight=upper_w * base_weight,
      params={
        "command_name": p,
        "std": upper_std * base_std,
        "body_names": upper_names,
      },
    ),
    f"{base_name}_lower_{p}": RewardTermCfg(
      func=func,
      weight=_LOWER_W * base_weight,
      params={
        "command_name": p,
        "std": _LOWER_STD * base_std,
        "body_names": lower_names,
      },
    ),
  }


def _reward_terms(command_name: str, entity: str) -> dict[str, RewardTermCfg]:
  """One agent's slice of the standing-recipe tracking reward."""
  p = command_name
  return {
    f"motion_global_root_pos_{p}": RewardTermCfg(
      func=mdp.motion_global_anchor_position_error_exp,
      weight=0.5,
      params={"command_name": p, "std": 0.3},
    ),
    f"motion_global_root_ori_{p}": RewardTermCfg(
      func=mdp.motion_global_anchor_orientation_error_exp,
      weight=0.5,
      params={"command_name": p, "std": 0.4},
    ),
    # Per-body tracking split: each per-body tracking term (position,
    # orientation, linear vel, angular vel) is split into an upper (arms+torso)
    # and lower (pelvis+legs) copy. Upper gets 1.5x the per-half weight + a 20%
    # tighter kernel (track arms/torso strictly, where the interaction reads);
    # lower gets 0.6x the per-half weight + a 30% looser kernel (legs may deviate
    # to balance). Total mass preserved to ~5%. The body_pos weight of 2.0
    # (primary posture lever) is carried by the base weight below. The pelvis is
    # in the strict upper half for pos+ori (pose lists), and the position term's
    # upper share is bumped (weight 2.0/2.0, sigma x0.9).
    **_split_body_term(
      p,
      "motion_body_pos",
      mdp.motion_relative_body_position_error_exp,
      base_weight=2.0,
      base_std=0.3,
      upper_names=_UPPER_POSE_BODY_NAMES,
      lower_names=_LOWER_POSE_BODY_NAMES,
      upper_w=_UPPER_POS_W,
      upper_std=_UPPER_POS_STD,
    ),
    **_split_body_term(
      p,
      "motion_body_ori",
      mdp.motion_relative_body_orientation_error_exp,
      base_weight=1.0,
      base_std=0.4,
      upper_names=_UPPER_POSE_BODY_NAMES,
      lower_names=_LOWER_POSE_BODY_NAMES,
    ),
    # Anti-crouch: explicit sharp pelvis-height tracking (std 0.05 m, weight
    # 1.0 per agent) so lowering the pelvis to crouch is expensive even when the
    # xy body positions stay on-reference.
    f"motion_pelvis_height_{p}": RewardTermCfg(
      func=mdp.motion_pelvis_height_error_exp,
      weight=1.0,
      params={"command_name": p, "std": 0.05},
    ),
    **_split_body_term(
      p,
      "motion_body_lin_vel",
      mdp.motion_global_body_linear_velocity_error_exp,
      base_weight=1.0,
      base_std=1.0,
    ),
    **_split_body_term(
      p,
      "motion_body_ang_vel",
      mdp.motion_global_body_angular_velocity_error_exp,
      base_weight=1.0,
      base_std=3.14,
    ),
    f"joint_limit_{p}": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-10.0,
      params={"asset_cfg": SceneEntityCfg(entity, joint_names=(".*",))},
    ),
    f"self_collisions_{p}": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-10.0,
      params={"sensor_name": f"self_collision_{p}", "force_threshold": 10.0},
    ),
    # Naturalness: reward matching when each foot is in stance vs the reference
    # (dataset-QA stance rule: ankle low and slow vertically). Kills floaty /
    # out-of-phase stepping without fighting joint tracking. Weight 0.5 = modest
    # style shaping (1/4 of the motion_body_pos posture mass of 2.0).
    f"foot_contact_{p}": RewardTermCfg(
      func=mdp.foot_contact_phase_match,
      weight=0.5,
      params={
        "command_name": p,
        "ankle_body_names": ("left_ankle_link", "right_ankle_link"),
        "height_threshold": 0.15,
        "vz_threshold": 0.30,
      },
    ),
    # Naturalness: tiny electrical-power (positive tau*qd) penalty to discourage
    # high-energy jitter/flailing. Kept very small so it shapes style without
    # fighting tracking (~<1% of the tracking reward mass).
    f"power_{p}": RewardTermCfg(
      func=mdp.electrical_power_cost,
      weight=-1.0e-4,
      params={"asset_cfg": SceneEntityCfg(entity, joint_names=(".*",))},
    ),
    # Step / gait rewards: make the tracker step rather than hop in place. A
    # posture+phase-only tracker translates poorly and shuffles in place. These
    # four terms add dynamic-stepping pressure on top of the existing tracking +
    # interaction rewards; weights are sized against the per-agent positive
    # tracking mass (~7.25) so they steer without overriding it.
    #
    # (1) Root horizontal-velocity tracking (weight 1.0 == the pelvis-height term,
    # ~14% of the per-agent tracking mass). THE key "won't step" lever: rewards
    # matching the reference root xy velocity, i.e. actually translating toward the
    # partner. Sharp kernel (std 0.35 m/s) so standing still on a travelling clip is
    # clearly worse than moving; on static clips ref-vel ~= 0 so it is a no-op.
    f"root_lin_vel_xy_{p}": RewardTermCfg(
      func=mdp.motion_root_lin_vel_xy_error_exp,
      weight=1.0,
      params={"command_name": p, "std": 0.35, "root_body_name": "pelvis"},
    ),
    # (2) Swing-foot clearance (weight 0.5 == the foot_contact term). Kills
    # hop-in-place: rewards the swing foot reaching the reference foot height while
    # airborne (complements the stance-phase agreement, which ignores swing
    # height). std 0.10 m. Neutral on double-support frames.
    f"foot_swing_clearance_{p}": RewardTermCfg(
      func=mdp.foot_swing_clearance_error_exp,
      weight=0.5,
      params={
        "command_name": p,
        "ankle_body_names": ("left_ankle_link", "right_ankle_link"),
        "std": 0.10,
        "height_threshold": 0.15,
        "vz_threshold": 0.30,
      },
    ),
    # (3a) Foot placement (weight 0.4): reward a planted foot landing at the
    # reference placement RELATIVE TO the root (isolates stride length / stance
    # width from residual root-tracking error). std 0.15 m. Neutral if no foot
    # planted.
    f"foot_placement_{p}": RewardTermCfg(
      func=mdp.foot_placement_error_exp,
      weight=0.4,
      params={
        "command_name": p,
        "ankle_body_names": ("left_ankle_link", "right_ankle_link"),
        "root_body_name": "pelvis",
        "std": 0.15,
        "height_threshold": 0.15,
        "vz_threshold": 0.30,
      },
    ),
    # (3b) No-skate: penalize horizontal SLIP of a reference-planted foot (weight
    # -0.4, cost in m/s clipped at 1.0). A clean plant (~<0.05 m/s) is ~free; a
    # skating foot (~0.3-1.0 m/s) is penalized, forcing a real push-off + plant.
    f"foot_slip_{p}": RewardTermCfg(
      func=mdp.foot_slip_cost,
      weight=-0.4,
      params={
        "command_name": p,
        "ankle_body_names": ("left_ankle_link", "right_ankle_link"),
        "height_threshold": 0.15,
        "vz_threshold": 0.30,
        "speed_clip": 1.0,
      },
    ),
  }


def _termination_terms(
  command_name: str, entity: str, grace_steps: int = 1, include_quality: bool = False
) -> dict[str, TerminationTermCfg]:
  """One agent's standing/tracking termination bands.

  ``grace_steps`` (training only) makes each band fire only after the violation
  persists that many consecutive control-steps, so the policy can learn to
  recover from a wobble. Play/eval keeps grace_steps=1 (strict, first-step
  termination) so every eval number stays comparable across iterations.

  ``include_quality`` (training only) adds the tracking-quality band
  ``joint_track_{p}``: terminate when the mean-absolute joint-position tracking
  error exceeds a threshold, making survive-by-flailing a dead end. It is omitted
  in play/eval so eval semantics are unchanged.
  """
  p = command_name
  terms: dict[str, TerminationTermCfg] = {
    f"anchor_pos_{p}": TerminationTermCfg(
      func=mdp.bad_anchor_pos_z_only,
      params={"command_name": p, "threshold": 0.25, "grace_steps": grace_steps},
    ),
    f"anchor_ori_{p}": TerminationTermCfg(
      func=mdp.bad_anchor_ori,
      params={
        "asset_cfg": SceneEntityCfg(entity),
        "command_name": p,
        "threshold": 0.8,
        "grace_steps": grace_steps,
      },
    ),
    f"ee_body_pos_{p}": TerminationTermCfg(
      func=mdp.bad_motion_body_pos_z_only,
      params={
        "command_name": p,
        "threshold": 0.25,
        "body_names": _H1_EE_BODY_NAMES,
        "grace_steps": grace_steps,
      },
    ),
  }
  if include_quality:
    # Threshold 1.0 rad mean-abs (~L2 4.36 over 19 joints, cf. a converged run's
    # Metrics/motion/error_joint_pos ~= 3.0 L2 == ~0.69 rad mean-abs):
    # clearly above the converged/flailing rollout-mean, so it only fires on
    # genuine contortion and, with the K-step grace, cannot destabilize the
    # recipe -- a backstop to the reward-weight lever, not the primary pressure.
    # Quality band restricted to the upper-body joints (arms + torso).
    # Legs may deviate from the reference to keep balance without terminating.
    terms[f"joint_track_{p}"] = TerminationTermCfg(
      func=mdp.bad_joint_pos_tracking,
      params={
        "command_name": p,
        "threshold": 1.0,
        "grace_steps": grace_steps,
        "joint_names": _UPPER_JOINT_NAMES,
      },
    )
  return terms


def _motion_command(entity: str, play: bool) -> MotionCommandCfg:
  cmd = MotionCommandCfg(
    entity_name=entity,
    resampling_time_range=(1.0e9, 1.0e9),
    debug_vis=True,
    pose_range={
      "x": (-0.05, 0.05),
      "y": (-0.05, 0.05),
      "z": (-0.01, 0.01),
      "roll": (-0.1, 0.1),
      "pitch": (-0.1, 0.1),
      "yaw": (-0.2, 0.2),
    },
    velocity_range=VELOCITY_RANGE,
    joint_position_range=(-0.1, 0.1),
    motion_file="",
    anchor_body_name="torso_link",
    body_names=_H1_BODY_NAMES,
  )
  if play:
    cmd.pose_range = {}
    cmd.velocity_range = {}
    cmd.sampling_mode = "start"
  return cmd


def unitree_h1_dual_flat_tracking_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the dual-H1 flat tracking configuration.

  Built by taking the single-H1 base cfg and duplicating scene entities, motion
  commands, actions, observations, rewards, terminations and IMU/self-collision
  sensors per agent. Motion files are set later (CLI or the dual train wrapper).
  """
  cfg = make_tracking_env_cfg()

  # --- Scene: two H1 entities. ---
  cfg.scene.entities = {"robot": get_h1_robot_cfg(), "robot_b": get_h1_robot_cfg()}

  # Per-agent self-collision sensors (pelvis subtree vs pelvis subtree).
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision_motion",
      primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
    ContactSensorCfg(
      name="self_collision_motion_b",
      primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot_b"),
      secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot_b"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  # --- Actions: one JointPositionAction per agent (A then B). ---
  cfg.actions = {
    "joint_pos_motion": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=H1_ACTION_SCALE,
      use_default_offset=True,
    ),
    "joint_pos_motion_b": JointPositionActionCfg(
      entity_name="robot_b",
      actuator_names=(".*",),
      scale=H1_ACTION_SCALE,
      use_default_offset=True,
    ),
  }

  # --- Commands: one MotionCommand per agent. ---
  cfg.commands = {
    "motion": _motion_command("robot", play),
    "motion_b": _motion_command("robot_b", play),
  }

  # --- Observations: shared-weight policy sees BOTH agents concatenated. ---
  actor_terms = {}
  for p in ("motion", "motion_b"):
    for k, v in _actor_terms(p).items():
      actor_terms[f"{k}_{p}"] = v
  critic_terms = {}
  for p in ("motion", "motion_b"):
    for k, v in _critic_terms(p).items():
      critic_terms[f"{k}_{p}"] = v
  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms, concatenate_terms=True, enable_corruption=not play
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False
    ),
  }

  # --- Rewards: sum of both agents' standing-recipe tracking rewards. ---
  # action_rate_l2 penalizes the FULL concatenated action (both agents) once.
  rewards: dict[str, RewardTermCfg] = {
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-1.5e-1),
    # Naturalness: jerk penalty on the action second-difference (reuses the
    # action manager's prev_prev_action buffer -- cleaner than a joint-accel term,
    # no new state). Penalizes the full concatenated action once (both agents),
    # mirroring action_rate_l2. Weight sized so its reward magnitude is ~5-10% of
    # action_rate_l2's; action_acc is a larger raw signal than action_rate, hence
    # weight < action_rate's 0.15.
    "action_jerk_l2": RewardTermCfg(func=mdp.action_acc_l2, weight=-4.0e-3),
  }
  rewards.update(_reward_terms("motion", "robot"))
  rewards.update(_reward_terms("motion_b", "robot_b"))
  # --- Interaction reward: make the inter-agent geometry a first-class term. ---
  # Without it each agent only tracks its own world-frame reference and the
  # partner is just a disturbance. These two exp-kernel terms reward reproducing
  # the reference inter-agent geometry (Rhythm arXiv 2603.02856 graph reward +
  # InterMimic arXiv 2502.20390 contact weighting). Weights: each = 0.5x the
  # per-agent motion_body_pos weight
  # (2.0), so the interaction mass (1.0 + 1.0 = 2.0) equals ONE agent's whole-body
  # posture term and half the summed two-agent posture (4.0) -- first-class, but
  # below the per-agent posture mass so it cannot override each robot staying
  # upright/on-reference.
  rewards["interaction_anchor"] = RewardTermCfg(
    func=mdp.interaction_relative_anchor_error_exp,
    weight=1.0,
    params={"command_name": "motion", "command_name_b": "motion_b", "std": 0.5},
  )
  rewards["interaction_body_pairs"] = RewardTermCfg(
    func=mdp.interaction_body_pair_distance_error_exp,
    weight=1.0,
    params={
      "command_name": "motion",
      "command_name_b": "motion_b",
      "std": 0.3,
      "pairs": _INTERACTION_PAIRS,
      "contact_threshold": 0.35,
      "contact_boost": 2.0,
    },
  )
  cfg.rewards = rewards

  # --- Terminations: time_out + per-agent standing bands (OR). ---
  # Training grants a K-step recovery grace before a band terminates; play/eval
  # stays strict (K=1) so eval numbers remain comparable. K=5 (0.1 s at 50 Hz)
  # so the policy can no longer drift far off-reference for a fifth of a second
  # before being reset. Training also adds the tracking-quality band
  # (include_quality); play omits it (eval unchanged).
  grace_steps = 1 if play else 5
  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
  }
  terminations.update(
    _termination_terms("motion", "robot", grace_steps, include_quality=not play)
  )
  terminations.update(
    _termination_terms("motion_b", "robot_b", grace_steps, include_quality=not play)
  )
  cfg.terminations = terminations

  # --- Events: duplicate per-agent DR; keep pushes on both (interval). ---
  cfg.events = {
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.0, 3.0),
      params={"velocity_range": VELOCITY_RANGE, "asset_cfg": SceneEntityCfg("robot")},
    ),
    "push_robot_b": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.0, 3.0),
      params={
        "velocity_range": VELOCITY_RANGE,
        "asset_cfg": SceneEntityCfg("robot_b"),
      },
    ),
  }
  from mjlab.envs.mdp import dr

  for entity in ("robot", "robot_b"):
    suff = "" if entity == "robot" else "_b"
    cfg.events[f"base_com{suff}"] = EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg(entity, body_names=("torso_link",)),
        "operation": "add",
        "ranges": {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
      },
    )
    cfg.events[f"encoder_bias{suff}"] = EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={"asset_cfg": SceneEntityCfg(entity), "bias_range": (-0.01, 0.01)},
    )
    cfg.events[f"foot_friction{suff}"] = EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg(entity, geom_names=_FOOT_FRICTION_RE),
        "operation": "abs",
        "ranges": (0.3, 1.2),
        "shared_random": True,
      },
    )
    # Actuator randomization. Both HumanPlus and BeyondMimic rely on the policy
    # not exploiting exact actuator dynamics; randomizing PD gains + motor
    # strength is a standard anti-jitter/robustness lever. Scale-mode +-15% on
    # Kp/Kd, +-10% on effort.
    cfg.events[f"pd_gains{suff}"] = EventTermCfg(
      mode="startup",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg(entity),
        "kp_range": (0.85, 1.15),
        "kd_range": (0.85, 1.15),
        "operation": "scale",
      },
    )
    cfg.events[f"motor_strength{suff}"] = EventTermCfg(
      mode="startup",
      func=dr.effort_limits,
      params={
        "asset_cfg": SceneEntityCfg(entity),
        "effort_limit_range": (0.9, 1.1),
        "operation": "scale",
      },
    )

  # --- Virtual-root assist (train only; no assist in play/eval). ---
  # Anti-gravity vertical force on both pelvises, annealed 1->0 over the first
  # _ASSIST_ANNEAL_ITERS iterations so early training can learn limb tracking
  # before it must fully hold itself up (escape the deform-to-survive optimum),
  # and the final policy is fully physical (force exactly 0 after anneal).
  if not play:
    total_mass = _h1_total_mass()
    for entity in ("robot", "robot_b"):
      suff = "" if entity == "robot" else "_b"
      cfg.events[f"root_assist{suff}"] = EventTermCfg(
        func=mdp.annealed_root_assist_force,
        mode="step",
        params={
          "total_mass": total_mass,
          "assist_frac": _ASSIST_FRAC,
          "anneal_iters": _ASSIST_ANNEAL_ITERS,
          "steps_per_iter": _ASSIST_STEPS_PER_ITER,
          "asset_cfg": SceneEntityCfg(entity, body_names=("pelvis",)),
          "log_key": f"assist/alpha{suff}",
        },
      )

  cfg.viewer.body_name = "torso_link"
  cfg.viewer.entity_name = "robot"

  # Two robots => more contacts / constraints than the single-agent scene.
  cfg.scene.num_envs = 1
  cfg.sim.nconmax = 120
  cfg.sim.njmax = 600

  if play:
    cfg.episode_length_s = int(1e9)
  else:
    # Clips up to ~11.5s after time-warp; keep training episodes above them.
    cfg.episode_length_s = 14.0
    cfg.events.pop("push_robot", None)
    cfg.events.pop("push_robot_b", None)

  return cfg


def _multi_motion_command(
  entity: str, motion_files: tuple[str, ...], is_leader: bool, play: bool
) -> MultiMotionCommandCfg:
  cmd = MultiMotionCommandCfg(
    entity_name=entity,
    resampling_time_range=(1.0e9, 1.0e9),
    debug_vis=True,
    pose_range={
      "x": (-0.05, 0.05),
      "y": (-0.05, 0.05),
      "z": (-0.01, 0.01),
      "roll": (-0.1, 0.1),
      "pitch": (-0.1, 0.1),
      "yaw": (-0.2, 0.2),
    },
    velocity_range=VELOCITY_RANGE,
    joint_position_range=(-0.1, 0.1),
    motion_file="",
    motion_files=motion_files,
    is_leader=is_leader,
    anchor_body_name="torso_link",
    body_names=_H1_BODY_NAMES,
  )
  if play:
    cmd.pose_range = {}
    cmd.velocity_range = {}
    cmd.random_start = False
  return cmd


def unitree_h1_dual_multi_flat_tracking_env_cfg(
  motion_files_a: tuple[str, ...] = (),
  motion_files_b: tuple[str, ...] = (),
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Dual-H1 tracking that samples among MULTIPLE paired clips per episode.

  Identical to :func:`unitree_h1_dual_flat_tracking_env_cfg` (same scene, action,
  obs, reward, termination, DR recipe) EXCEPT the two per-agent MotionCommands are
  ``MultiMotionCommand``s over lists of clips. Agent A's command is the leader
  (samples the shared per-env clip index); agent B's follows it so both agents
  track the SAME clip index each episode -- preserving the dyadic pairing.
  ``motion_files_a`` / ``_b`` must be same-length, index-aligned lists (clip k's
  agent-A NPZ and agent-B NPZ). Set at registration/train time.
  """
  cfg = unitree_h1_dual_flat_tracking_env_cfg(play=play)
  cfg.commands = {
    "motion": _multi_motion_command("robot", motion_files_a, True, play),
    "motion_b": _multi_motion_command("robot_b", motion_files_b, False, play),
  }
  return cfg


def unitree_h1_dual_multi_noise_flat_tracking_env_cfg(
  motion_files_a: tuple[str, ...] = (),
  motion_files_b: tuple[str, ...] = (),
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Noise-robust cerebellum: the multi-clip dual tracker with brain-like
  reference-noise injection during training (off for play/eval).

  Identical scene / action / obs / reward / termination / DR recipe to
  :func:`unitree_h1_dual_multi_flat_tracking_env_cfg`; the ONLY change is that
  both agents' ``MultiMotionCommand``s enable ``ref_noise`` in train mode. Each
  episode draws a per-env noise scale in [0, 1] (uniform => a clean-to-noisy
  curriculum) and perturbs the SERVED reference with temporally-correlated
  (5-step piecewise-constant, brain-chunk-matched) offsets: ~0.7 rad/joint on the
  policy's joint CONDITIONING (obs-only -- the tracking-quality termination + RSI
  reset stay on the clean joints, so the policy is never rewarded/forced to chase
  an infeasible joint target) plus small ~0.05 m / ~0.1 rad root-pose drift that
  also enters the root/relative-body reward + standing terminations. Play/eval is
  byte-for-byte the clean env, so all eval numbers stay comparable to v16.
  """
  cfg = unitree_h1_dual_multi_flat_tracking_env_cfg(
    motion_files_a, motion_files_b, play=play
  )
  if not play:
    for name in ("motion", "motion_b"):
      cmd = cfg.commands[name]
      assert isinstance(cmd, MultiMotionCommandCfg)
      cmd.ref_noise_enabled = True
  return cfg


# ---- TWIST teacher-student (Ze et al.) ----


def _teacher_obs_terms() -> dict[str, ObservationTermCfg]:
  """Privileged teacher obs, concatenated across both agents (agent A then B).

  = the clean critic obs set (full-body ``body_pos``/``body_ori`` privileged
  state, no observation noise) PLUS the extended ``_TEACHER_LOOKAHEAD_STEPS``
  future-reference window (4 future points/agent vs the student's 2).
  """
  terms: dict[str, ObservationTermCfg] = {}
  for p in ("motion", "motion_b"):
    for k, v in _critic_terms(p, lookahead_steps=_TEACHER_LOOKAHEAD_STEPS).items():
      terms[f"{k}_{p}"] = v
  return terms


def unitree_h1_dual_multi_teacher_flat_tracking_env_cfg(
  motion_files_a: tuple[str, ...] = (),
  motion_files_b: tuple[str, ...] = (),
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """TWIST teacher variant of the multi-clip dual tracker.

  Identical scene / action / command / reward / termination / DR recipe to
  :func:`unitree_h1_dual_multi_flat_tracking_env_cfg` EXCEPT the actor is
  PRIVILEGED: it sees the clean critic obs set plus the extended
  (+0.6 s, +1.0 s) future-reference window for both agents. Critic == actor
  (both privileged). Trains with plain PPO; its checkpoint is the distillation
  teacher. The deployable student task is untouched.
  """
  cfg = unitree_h1_dual_multi_flat_tracking_env_cfg(
    motion_files_a, motion_files_b, play=play
  )
  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms=_teacher_obs_terms(), concatenate_terms=True, enable_corruption=False
    ),
    "critic": ObservationGroupCfg(
      terms=_teacher_obs_terms(), concatenate_terms=True, enable_corruption=False
    ),
  }
  return cfg


def unitree_h1_dual_multi_distill_flat_tracking_env_cfg(
  motion_files_a: tuple[str, ...] = (),
  motion_files_b: tuple[str, ...] = (),
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Distillation env: BOTH obs sets live in ONE env (rsl_rl Distillation reads a
  student and a teacher group from the same env observation dict).

  - ``actor`` group  = the deployable student obs (368-dim, training
    corruption on) -- identical to
    :func:`unitree_h1_dual_multi_flat_tracking_env_cfg`, so a distilled student
    is drop-in deployable in the existing pipeline.
  - ``teacher`` group = the privileged teacher obs (clean, extended window).

  The critic group is dropped (distillation has no value function). Rewards /
  terminations / DR are still active (they drive the rollout the student clones
  the teacher on) but PPO's advantage machinery is unused.
  """
  cfg = unitree_h1_dual_multi_flat_tracking_env_cfg(
    motion_files_a, motion_files_b, play=play
  )
  student_group = cfg.observations["actor"]  # student obs, verbatim.
  cfg.observations = {
    "actor": student_group,
    "teacher": ObservationGroupCfg(
      terms=_teacher_obs_terms(), concatenate_terms=True, enable_corruption=False
    ),
  }
  return cfg
