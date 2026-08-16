"""Unitree H1 velocity environment configurations.

Ported from the G1 velocity config. H1-specific differences:
  - H1 has NO ankle roll (only ankle pitch) -> foot bodies are ``*_ankle_link``
    (not ``*_ankle_roll_link``); lateral balance is harder, so ankle/hip-roll
    stds are kept tight.
  - H1 has a single ``torso`` joint (no waist yaw/roll/pitch split) and no wrists.
  - Foot collision geoms are ``*_foot[1-3]_collision`` (3 per foot, vs G1's 7);
    per-foot sites ``left_foot`` / ``right_foot`` were added to the H1 MJCF for
    the clearance/slip rewards and the foot-height sensor.
"""

from mjlab.asset_zoo.robots import (
  H1_ACTION_SCALE,
  get_h1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.arm_command import ArmPoseCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


def unitree_h1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree H1 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  cfg.scene.entities = {"robot": get_h1_robot_cfg()}

  # Raycast sensor frame -> H1 pelvis.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 4)
  )

  # Foot-height scan -> per-foot sites.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in site_names
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_link|right_ankle_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = H1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  # Per-joint pose std (H1 joint set; no ankle_roll / waist-split / wrist).
  # H1 has only ankle PITCH -> lateral stability leans on tight hip_roll.
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    r".*hip_pitch.*": 0.3,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.35,
    r".*ankle.*": 0.25,
    r".*torso.*": 0.1,
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.15,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.15,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.2,
    r".*hip_yaw.*": 0.2,
    r".*knee.*": 0.6,
    r".*ankle.*": 0.35,
    r".*torso.*": 0.2,
    r".*shoulder_pitch.*": 0.5,
    r".*shoulder_roll.*": 0.2,
    r".*shoulder_yaw.*": 0.15,
    r".*elbow.*": 0.35,
  }

  cfg.rewards["upright"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)

  for reward_name in ["foot_clearance", "foot_slip"]:
    cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["air_time"].weight = 0.0

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_h1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree H1 flat terrain velocity configuration."""
  cfg = unitree_h1_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.0, 1.5)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  return cfg


def unitree_h1_armpose_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """H1 flat velocity locomotion + physically-tracked upper-body arm pose.

  Extends the flat velocity task: the legs/torso keep the walking + gait
  rewards and the velocity command, while an ``arm_pose`` command samples a
  per-env target for the 8 arm joints from a small interaction-pose library
  (neutral / handshake / wave). A ``track_arm_pose`` reward drives those joints
  physically to the commanded target, and the target is exposed to actor+critic
  observations. Action space is unchanged (all 19 joints).
  """
  cfg = unitree_h1_flat_env_cfg(play=play)

  # v6 PURE-STAND: deploy is 100% twist=0, yet v5 (rel_standing_envs=0.5) still
  # CREEPS the base ~0.08-0.17 m over a clip (gate <0.05). The remaining lever is
  # to make standing the overwhelming majority scenario so the foot-anchor /
  # stand-still penalties (active only at |twist|<0.1) dominate the gradient and
  # the feet genuinely plant. 0.5 -> 0.9 (v5 -> v6).
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.rel_standing_envs = 0.9

  # Arm-pose interaction command (resampled every few seconds).
  # DATASET sampling: each target is a random real retargeted interaction
  # frame's 8-D arm pose (+ small jitter), so every commanded pose is realistic
  # AND physically balanceable (it was held while balanced in a real motion).
  # This removes the un-holdable joint-limit poses that previously taught the
  # policy to distrust and FREEZE the arm command (v2 frozen-arm failure).
  arm_bank_path = "/home/gnotuyoug/Desktop/MUJOCO/mjlab_motions/interaction_arm_bank.npy"
  cfg.commands["arm_pose"] = ArmPoseCommandCfg(
    entity_name="robot",
    resampling_time_range=(2.0, 5.0),
    sampling="dataset",
    arm_pose_bank_path=arm_bank_path,
    jitter_std=0.1,
    neutral_frac=0.15,
  )

  # Expose the arm target to actor + critic observations.
  arm_cmd_obs = ObservationTermCfg(
    func=mdp.generated_commands,
    params={"command_name": "arm_pose"},
  )
  cfg.observations["actor"].terms["arm_command"] = arm_cmd_obs
  cfg.observations["critic"].terms["arm_command"] = arm_cmd_obs

  # Physically track the commanded arm pose. Weight raised 1.0 -> 3.0 and std
  # tightened 0.5 -> 0.35 (exp(-mse/std^2)) so FREEZING the arms is no longer
  # the optimal trade against the fall penalty: realizing the commanded arm
  # motion now pays enough to overcome the small balance cost of moving.
  cfg.rewards["track_arm_pose"] = RewardTermCfg(
    func=mdp.track_arm_pose,
    weight=3.0,
    params={"command_name": "arm_pose", "std": 0.35},
  )

  # Stand-still: when the twist command is ~0, penalize base horizontal/yaw
  # velocity and foot xy motion so the feet PLANT instead of shuffling/scooting
  # in place (the residual-gait-at-zero-command failure). Only bites below the
  # command threshold, so real walking is unaffected.
  # stand_still weight raised -1.5 -> -4.0 (v4); v6: -4.0 -> -8.0. Deploy is 100%
  # standing and standing is now 90% of envs, so make planting dominate.
  site_names = ("left_foot", "right_foot")
  cfg.rewards["stand_still"] = RewardTermCfg(
    func=mdp.stand_still,
    weight=-8.0,
    params={
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )

  # v4 foot-anchor: at ~zero twist command, penalize each foot's xy DISPLACEMENT
  # from an anchor latched when the command dropped to zero (velocity-only
  # stand_still let slow creep through). m^2 units are tiny (0.1 m drift ->
  # 0.01 m^2), so weight -10.0 makes it bite: 0.1 m drift -> ~0.1/step penalty,
  # comparable to the +track_arm_pose reward. Cap per foot at 0.25 m^2 (0.5 m).
  # v5: bump anchor weight -10 -> -15 now that standing is 50% of envs (the term
  # finally sees enough gradient). v6: -15 -> -25 (standing 90%, deploy 100%);
  # make the foot-displacement anchor dominate to kill the deploy foot-creep.
  # Watch that it does not swamp the +3.0 track_arm_pose reward and collapse the
  # arm win (sanity-checked in the first 200 iters; halve if arm reward collapses).
  cfg.rewards["foot_anchor"] = RewardTermCfg(
    func=mdp.foot_anchor,
    weight=-25.0,
    params={
      "command_name": "twist",
      "command_threshold": 0.1,
      "max_sq_dist": 0.25,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names),
    },
  )

  # Strengthen foot-slip penalty during locomotion too (-0.1 -> -0.25).
  cfg.rewards["foot_slip"].weight = -0.25

  return cfg
