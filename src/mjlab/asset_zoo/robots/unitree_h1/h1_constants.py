"""Unitree H1 constants.

H1 has 19 actuated DoF: legs (2*5), waist/torso (1), arms (2*4). The MJCF is an
mjlab-adapted version of the MuJoCo Menagerie ``unitree_h1/h1.xml`` (actuators
stripped, collision geoms named ``*_collision``, IMU velocimeter/gyro sensors and
a home keyframe added, so it matches the conventions mjlab expects for a robot
Entity).

Actuator PD gains follow the widely used Unitree H1 controller gains (as in
unitree_rl_gym / whole_body_tracking): stiff hips/knees/torso, softer ankles and
arms. Effort limits and joint armature are taken from the Menagerie motor
ctrlranges and the ``<joint armature=0.1>`` default in the source MJCF.
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets.
##

H1_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_h1" / "xmls" / "h1.xml"
)
assert H1_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(H1_XML))


##
# Actuator config.
##
# Joint armature is 0.1 for all joints in the source MJCF. Effort limits mirror
# the Menagerie motor ctrlranges (N*m).
#
# Damping is set for an overdamped second-order response (damping ratio
# zeta ~= 2.0), following BeyondMimic's PD design (whole_body_tracking g1.py:
# Kd = 2*zeta*armature*omega_n, omega_n=sqrt(Kp/I)). With armature I=0.1:
# Kp=200 -> omega_n=44.7 -> Kd=2*2*0.1*44.7~=18; Kp=40 -> omega_n=20 ->
# Kd=2*2*0.1*20=8. The stock Unitree gains left the ankle and arm joints
# underdamped (zeta=0.5 at Kp=40/Kd=2). Kp is unchanged so the per-joint action
# scale (0.25*effort/stiffness) is unaffected.

# Hips (yaw/roll/pitch): large 7520-class motors.
H1_ACTUATOR_LEG = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_hip_yaw",
    ".*_hip_roll",
    ".*_hip_pitch",
  ),
  stiffness=200.0,
  damping=18.0,
  effort_limit=200.0,
  armature=0.1,
)
# Knee has a higher torque ceiling (300 N*m); split it out for the effort limit.
H1_ACTUATOR_KNEE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_knee",),
  stiffness=200.0,
  damping=18.0,
  effort_limit=300.0,
  armature=0.1,
)
# Ankles: small pitch-only motors.
H1_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle",),
  stiffness=40.0,
  damping=8.0,
  effort_limit=40.0,
  armature=0.1,
)
# Waist/torso yaw.
H1_ACTUATOR_TORSO = BuiltinPositionActuatorCfg(
  target_names_expr=("torso",),
  stiffness=200.0,
  damping=18.0,
  effort_limit=200.0,
  armature=0.1,
)
# Shoulders (pitch/roll) + elbow.
H1_ACTUATOR_ARM = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_pitch",
    ".*_shoulder_roll",
    ".*_elbow",
  ),
  stiffness=40.0,
  damping=8.0,
  effort_limit=40.0,
  armature=0.1,
)
# Shoulder yaw: smaller motor (18 N*m ctrlrange).
H1_ACTUATOR_SHOULDER_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_shoulder_yaw",),
  stiffness=40.0,
  damping=8.0,
  effort_limit=18.0,
  armature=0.1,
)

##
# Keyframe config.
##
# A knees-bent standing pose. Root height 1.0 m (pelvis default 1.06 m minus a
# small knee bend). H1 default arm pose is arms-down (all zeros).

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.98),
  joint_pos={
    ".*_hip_pitch": -0.4,
    ".*_knee": 0.8,
    ".*_ankle": -0.4,
    ".*_shoulder_pitch": 0.0,
    ".*_elbow": 0.0,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={r"^(left|right)_foot[1-3]_collision$": 3, ".*_collision": 1},
  priority={r"^(left|right)_foot[1-3]_collision$": 1},
  friction={r"^(left|right)_foot[1-3]_collision$": (0.6,)},
)

##
# Final config.
##

H1_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    H1_ACTUATOR_LEG,
    H1_ACTUATOR_KNEE,
    H1_ACTUATOR_ANKLE,
    H1_ACTUATOR_TORSO,
    H1_ACTUATOR_ARM,
    H1_ACTUATOR_SHOULDER_YAW,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_h1_robot_cfg() -> EntityCfg:
  """Get a fresh H1 robot configuration instance.

  Returns a new EntityCfg instance each time to avoid mutation issues when the
  config is shared across multiple places.
  """
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=H1_ARTICULATION,
  )


# Action scale per actuator, following the G1 convention: 0.25 * effort / stiffness.
H1_ACTION_SCALE: dict[str, float] = {}
for a in H1_ARTICULATION.actuators:
  assert isinstance(a, BuiltinPositionActuatorCfg)
  e = a.effort_limit
  s = a.stiffness
  names = a.target_names_expr
  assert e is not None
  for n in names:
    H1_ACTION_SCALE[n] = 0.25 * e / s


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_h1_robot_cfg())
  viewer.launch(robot.spec.compile())
