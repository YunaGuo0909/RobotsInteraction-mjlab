"""Multi-clip motion command for the dual-H1 tracker (phase A3b).

The stock ``MotionCommand`` loads ONE motion NPZ and every env tracks the same
clip. For A3b we want ONE shared-weight dual-H1 policy that GENERALIZES across
several bilaterally-feasible pairs, so each env must sample among MULTIPLE clips
per episode -- and, crucially, the TWO agents must stay PAIRED (env i tracks
clip k for agent A *and* agent B in the same episode, so their world-frame refs
keep the real dyadic spatial relationship).

Design:
- ``MultiMotionLoader`` stacks N clips, padding joint/body arrays to the longest
  clip's length and recording each clip's true ``lengths``. Frame access is 2D:
  ``arr[clip_idx, time_step]``.
- ``MultiMotionCommand`` subclasses ``MotionCommand`` and overrides the frame
  accessors to index ``[clip_idx, time_steps]``. A per-env ``clip_idx`` is chosen
  on every resample. To keep the two agents paired, the FIRST multi-clip command
  built in a scene ("motion") is the LEADER: it samples ``clip_idx`` and stashes
  it on the env as ``_multi_clip_ids``; the follower ("motion_b") reads that shared
  tensor instead of resampling. Reset iterates command terms in dict order
  (motion before motion_b), so the leader always writes before the follower reads.
- Episodes reset to frame 0 of the sampled clip and loop within that clip's true
  length (short clips, ~0.6-0.9 s each), matching how the reactor is used in the
  closed loop. Domain-randomization pose/vel/joint perturbations still apply.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.tasks.tracking.mdp.commands import (
  MotionCommand,
  MotionCommandCfg,
)
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class MultiMotionLoader:
  """Load and pad multiple motion NPZs to a common frame length."""

  def __init__(
    self, motion_files: list[str], body_indexes: torch.Tensor, device: str = "cpu"
  ) -> None:
    joint_pos, joint_vel = [], []
    body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w = [], [], [], []
    lengths = []
    for f in motion_files:
      d = np.load(f)
      lengths.append(int(d["joint_pos"].shape[0]))
      joint_pos.append(torch.tensor(d["joint_pos"], dtype=torch.float32))
      joint_vel.append(torch.tensor(d["joint_vel"], dtype=torch.float32))
      body_pos_w.append(torch.tensor(d["body_pos_w"], dtype=torch.float32))
      body_quat_w.append(torch.tensor(d["body_quat_w"], dtype=torch.float32))
      body_lin_vel_w.append(torch.tensor(d["body_lin_vel_w"], dtype=torch.float32))
      body_ang_vel_w.append(torch.tensor(d["body_ang_vel_w"], dtype=torch.float32))

    self.n_clips = len(motion_files)
    self.lengths = torch.tensor(lengths, dtype=torch.long, device=device)
    self.max_len = int(self.lengths.max().item())

    def _pad_stack(arrs: list[torch.Tensor]) -> torch.Tensor:
      # Pad each (T, ...) clip up to max_len by repeating its LAST valid frame,
      # then stack to (n_clips, max_len, ...). Padded frames are never sampled as
      # a start (time_steps stays < the clip's true length) and only ever appear
      # if a clip is the shortest -- they hold the final pose so nothing snaps.
      out = []
      for a in arrs:
        t = a.shape[0]
        if t < self.max_len:
          pad = a[-1:].repeat((self.max_len - t, *([1] * (a.ndim - 1))))
          a = torch.cat([a, pad], dim=0)
        out.append(a)
      return torch.stack(out, dim=0).to(device)

    self._joint_pos = _pad_stack(joint_pos)
    self._joint_vel = _pad_stack(joint_vel)
    self._body_pos_w_all = _pad_stack(body_pos_w)
    self._body_quat_w_all = _pad_stack(body_quat_w)
    self._body_lin_vel_w_all = _pad_stack(body_lin_vel_w)
    self._body_ang_vel_w_all = _pad_stack(body_ang_vel_w)

    self._body_indexes = body_indexes
    self.joint_pos = self._joint_pos
    self.joint_vel = self._joint_vel
    self.body_pos_w = self._body_pos_w_all[:, :, self._body_indexes]
    self.body_quat_w = self._body_quat_w_all[:, :, self._body_indexes]
    self.body_lin_vel_w = self._body_lin_vel_w_all[:, :, self._body_indexes]
    self.body_ang_vel_w = self._body_ang_vel_w_all[:, :, self._body_indexes]
    # Longest clip, used only for the (unused) adaptive-bin bookkeeping.
    self.time_step_total = self.max_len


class MultiMotionCommand(MotionCommand):
  """MotionCommand that samples among multiple clips, keeping agents paired."""

  cfg: "MultiMotionCommandCfg"

  def __init__(self, cfg: "MultiMotionCommandCfg", env: "ManagerBasedRlEnv"):
    # Bypass MotionCommand.__init__'s single-file MotionLoader; replicate the
    # rest of its setup with a MultiMotionLoader.
    from mjlab.managers import CommandTerm

    CommandTerm.__init__(self, cfg, env)

    self.robot = env.scene[cfg.entity_name]
    self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
    self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
    self.body_indexes = torch.tensor(
      self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
      dtype=torch.long,
      device=self.device,
    )

    self.motion = MultiMotionLoader(
      list(cfg.motion_files), self.body_indexes, device=self.device
    )
    self.clip_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.body_pos_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 3, device=self.device
    )
    self.body_quat_relative_w = torch.zeros(
      self.num_envs, len(cfg.body_names), 4, device=self.device
    )
    self.body_quat_relative_w[:, :, 0] = 1.0

    # Adaptive-sampling bookkeeping (kept for API parity; sampling_mode is forced
    # to per-clip uniform-start below, so these are effectively inert).
    self.bin_count = 1
    self.bin_failed_count = torch.zeros(1, device=self.device)
    self._current_bin_failed = torch.zeros(1, device=self.device)
    self.kernel = torch.ones(1, device=self.device)

    for k in (
      "error_anchor_pos",
      "error_anchor_rot",
      "error_anchor_lin_vel",
      "error_anchor_ang_vel",
      "error_body_pos",
      "error_body_rot",
      "error_joint_pos",
      "error_joint_vel",
      "sampling_entropy",
      "sampling_top1_prob",
      "sampling_top1_bin",
    ):
      self.metrics[k] = torch.zeros(self.num_envs, device=self.device)

    self._ghost_model = None
    self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

    # --- v18-A reference-noise injection (brain-like, TRAINING only). -----------
    # Perturb the reference the policy CONDITIONS on with noise matched to the
    # measured VLA-brain residual spectrum (~0.7 rad/joint, temporally correlated:
    # the brain emits a fresh action chunk every ~5 control steps, so the residual
    # is PIECEWISE-CONSTANT per 5-step block, not white). Per episode we draw a
    # noise SCALE in [0, 1] (uniform => the policy sees clean s~=0 AND fully-noisy
    # s~=1: a built-in curriculum). See the accessor overrides for WHERE the noise
    # enters (joint obs is obs-only; root pose enters obs+reward), and the module
    # docstring / v18-A notes for the reasoning.
    self._rn_enabled = bool(getattr(cfg, "ref_noise_enabled", False))
    nj = self.motion.joint_pos.shape[-1]
    z1 = lambda k: torch.zeros(self.num_envs, k, device=self.device)  # noqa: E731
    self._rn_scale = torch.zeros(self.num_envs, device=self.device)  # per-episode
    self._rn_joint = z1(nj)  # current smoothed joint offset (rad)
    self._rn_joint_tgt = z1(nj)  # per-block joint target
    self._rn_root_pos = z1(3)  # current smoothed root-pos offset (m)
    self._rn_root_pos_tgt = z1(3)
    self._rn_root_euler = z1(3)  # current smoothed root-ori offset (rad, xyz euler)
    self._rn_root_euler_tgt = z1(3)
    self._rn_step = 0  # global control-step counter for block refresh

  # --- v18-A reference-noise helpers. -----------------------------------------
  def _rn_draw_targets(self, env_ids: torch.Tensor) -> None:
    """Draw fresh per-block, symmetric-uniform noise targets for ``env_ids``.

    Amplitude scales with each env's per-episode ``_rn_scale`` in [0, 1] times the
    configured maxima, so a block target is uniform in
    ``[-scale*max, +scale*max]`` per component.
    """
    c = self.cfg
    s = self._rn_scale[env_ids].unsqueeze(-1)
    self._rn_joint_tgt[env_ids] = (
      (torch.rand_like(self._rn_joint[env_ids]) * 2 - 1) * s * c.ref_noise_joint_scale
    )
    self._rn_root_pos_tgt[env_ids] = (
      (torch.rand_like(self._rn_root_pos[env_ids]) * 2 - 1)
      * s
      * c.ref_noise_root_pos_scale
    )
    self._rn_root_euler_tgt[env_ids] = (
      (torch.rand_like(self._rn_root_euler[env_ids]) * 2 - 1)
      * s
      * c.ref_noise_root_ori_scale
    )

  def set_fixed_noise(self, scale: float) -> None:
    """Enable ref-noise at a FIXED per-episode scale on all envs (eval helper).

    Used by the robustness eval to probe a checkpoint at a synthetic noise level
    (0.3 / 0.5 / 0.7 rad) without the per-episode curriculum sampling. Immediately
    seeds a block so the very first obs is already noisy.
    """
    self._rn_enabled = True
    all_ids = torch.arange(self.num_envs, device=self.device)
    self._rn_scale[:] = float(scale)
    self._rn_draw_targets(all_ids)
    self._rn_joint[:] = self._rn_joint_tgt
    self._rn_root_pos[:] = self._rn_root_pos_tgt
    self._rn_root_euler[:] = self._rn_root_euler_tgt

  @property
  def _clip_lengths(self) -> torch.Tensor:
    return self.motion.lengths[self.clip_idx]

  # --- Observation-only command (v18-A: carries the joint reference noise). ---
  @property
  def command(self) -> torch.Tensor:
    """Reference [joint_pos, joint_vel] the POLICY conditions on.

    v18-A: the joint block carries the brain-like reference noise. This property
    is read ONLY by the ``generated_commands`` observation term -- the clean
    ``joint_pos`` property (below) still feeds metrics + the tracking-quality
    termination + the RSI reset write, so the noise corrupts CONDITIONING without
    ever rewarding/forcing the policy to chase an infeasible joint target.
    """
    jp = self.joint_pos
    if self._rn_enabled:
      jp = jp + self._rn_joint
    return torch.cat([jp, self.joint_vel], dim=1)

  # --- Frame accessors: index [clip_idx, time_steps] instead of [time_steps]. ---
  @property
  def joint_pos(self) -> torch.Tensor:
    return self.motion.joint_pos[self.clip_idx, self.time_steps]

  @property
  def joint_vel(self) -> torch.Tensor:
    return self.motion.joint_vel[self.clip_idx, self.time_steps]

  @property
  def body_pos_w(self) -> torch.Tensor:
    return (
      self.motion.body_pos_w[self.clip_idx, self.time_steps]
      + self._env.scene.env_origins[:, None, :]
    )

  @property
  def body_quat_w(self) -> torch.Tensor:
    return self.motion.body_quat_w[self.clip_idx, self.time_steps]

  @property
  def body_lin_vel_w(self) -> torch.Tensor:
    return self.motion.body_lin_vel_w[self.clip_idx, self.time_steps]

  @property
  def body_ang_vel_w(self) -> torch.Tensor:
    return self.motion.body_ang_vel_w[self.clip_idx, self.time_steps]

  # --- Look-ahead accessors: clamp per-env at each clip's OWN true length. ---
  def future_time_steps(self, steps: int) -> torch.Tensor:
    return torch.minimum(self.time_steps + steps, self._clip_lengths - 1)

  def future_joint_pos(self, steps: int) -> torch.Tensor:
    fp = self.motion.joint_pos[self.clip_idx, self.future_time_steps(steps)]
    if self._rn_enabled:
      # Obs-only look-ahead: hold the current block offset across the window
      # (matches the brain emitting one piecewise-constant chunk per block).
      fp = fp + self._rn_joint
    return fp

  def future_anchor_pos_w(self, steps: int) -> torch.Tensor:
    p = (
      self.motion.body_pos_w[
        self.clip_idx, self.future_time_steps(steps), self.motion_anchor_body_index
      ]
      + self._env.scene.env_origins
    )
    if self._rn_enabled:
      p = p + self._rn_root_pos
    return p

  def future_anchor_quat_w(self, steps: int) -> torch.Tensor:
    q = self.motion.body_quat_w[
      self.clip_idx, self.future_time_steps(steps), self.motion_anchor_body_index
    ]
    if self._rn_enabled:
      dq = quat_from_euler_xyz(
        self._rn_root_euler[:, 0], self._rn_root_euler[:, 1], self._rn_root_euler[:, 2]
      )
      q = quat_mul(dq, q)
    return q

  @property
  def anchor_pos_w(self) -> torch.Tensor:
    p = (
      self.motion.body_pos_w[
        self.clip_idx, self.time_steps, self.motion_anchor_body_index
      ]
      + self._env.scene.env_origins
    )
    if self._rn_enabled:
      # Small root-position drift (~0.05 m). Unlike the joint noise this enters
      # obs AND the (root-pos / relative-body) reward + standing terminations --
      # bounded well under their thresholds, it makes the tracked root reference
      # itself slightly imperfect, exactly as the brain's injected root does.
      p = p + self._rn_root_pos
    return p

  @property
  def anchor_quat_w(self) -> torch.Tensor:
    q = self.motion.body_quat_w[
      self.clip_idx, self.time_steps, self.motion_anchor_body_index
    ]
    if self._rn_enabled:
      dq = quat_from_euler_xyz(
        self._rn_root_euler[:, 0], self._rn_root_euler[:, 1], self._rn_root_euler[:, 2]
      )
      q = quat_mul(dq, q)
    return q

  @property
  def anchor_lin_vel_w(self) -> torch.Tensor:
    return self.motion.body_lin_vel_w[
      self.clip_idx, self.time_steps, self.motion_anchor_body_index
    ]

  @property
  def anchor_ang_vel_w(self) -> torch.Tensor:
    return self.motion.body_ang_vel_w[
      self.clip_idx, self.time_steps, self.motion_anchor_body_index
    ]

  # --- Clip selection: leader samples, follower reads the shared tensor. ---
  def _select_clips(self, env_ids: torch.Tensor) -> None:
    # Re-screen mode: keep whatever clip each env is pinned to (no resampling on
    # episode reset OR clip wrap), so a forced clip persists across loops.
    if getattr(self, "pin_clip", False):
      return
    if self.cfg.is_leader:
      new = torch.randint(0, self.motion.n_clips, (len(env_ids),), device=self.device)
      self.clip_idx[env_ids] = new
      shared = getattr(self._env, "_multi_clip_ids", None)
      if shared is None or shared.shape[0] != self.num_envs:
        shared = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._env._multi_clip_ids = shared
      shared[env_ids] = new
    else:
      shared = getattr(self._env, "_multi_clip_ids", None)
      if shared is not None and shared.shape[0] == self.num_envs:
        self.clip_idx[env_ids] = shared[env_ids]
      # else: leader hasn't run yet (first reset); keep current (0) -- transient.

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    # Choose which clip each resampled env tracks (paired across agents).
    self._select_clips(env_ids)
    # Reference State Initialization (RSI): start at a random frame within the
    # chosen clip so the middle/tail of longer (1-6 s) clips get training
    # coverage even when early episodes terminate. Upper bound is clip_len-2 so
    # at least one step remains before the wrap. Disabled (frame 0) for
    # play/eval so deterministic-start paths (rescreen/verifier) are unaffected;
    # those additionally force reset_to_frame(0) after reset.
    if getattr(self.cfg, "random_start", True):
      cl = self._clip_lengths[env_ids]  # per-env true clip length
      hi = (cl - 1).clamp(min=1)  # sample in [0, cl-2]
      rand = torch.rand(len(env_ids), device=self.device)
      self.time_steps[env_ids] = (rand * hi.float()).long()
    else:
      self.time_steps[env_ids] = 0

    root_pos = self.body_pos_w[env_ids, 0].clone()
    root_ori = self.body_quat_w[env_ids, 0].clone()
    root_lin_vel = self.body_lin_vel_w[env_ids, 0].clone()
    root_ang_vel = self.body_ang_vel_w[env_ids, 0].clone()

    from mjlab.utils.lab_api.math import (
      quat_from_euler_xyz,
      quat_mul,
      sample_uniform,
    )

    range_list = [
      self.cfg.pose_range.get(k, (0.0, 0.0))
      for k in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), self.device)
    root_pos += rand[:, 0:3]
    root_ori = quat_mul(
      quat_from_euler_xyz(rand[:, 3], rand[:, 4], rand[:, 5]), root_ori
    )
    range_list = [
      self.cfg.velocity_range.get(k, (0.0, 0.0))
      for k in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=self.device)
    rand = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), self.device)
    root_lin_vel += rand[:, :3]
    root_ang_vel += rand[:, 3:]

    joint_pos = self.joint_pos[env_ids].clone()
    joint_vel = self.joint_vel[env_ids]
    joint_pos += sample_uniform(
      self.cfg.joint_position_range[0],
      self.cfg.joint_position_range[1],
      joint_pos.shape,
      joint_pos.device,
    )
    self._write_reference_state_to_sim(
      env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
    )

    # v18-A: (re)draw this episode's reference-noise scale + seed its first block.
    # NOTE: the reset WRITE above reads only the CLEAN joint_pos / pelvis-frame-0
    # accessors, so the robot is always initialised to the true reference pose;
    # the noise then only ever corrupts the running obs/reward stream below.
    if self._rn_enabled:
      if self.cfg.ref_noise_fixed_scale is None:
        self._rn_scale[env_ids] = torch.rand(len(env_ids), device=self.device)
      else:
        self._rn_scale[env_ids] = float(self.cfg.ref_noise_fixed_scale)
      self._rn_draw_targets(env_ids)
      self._rn_joint[env_ids] = self._rn_joint_tgt[env_ids]
      self._rn_root_pos[env_ids] = self._rn_root_pos_tgt[env_ids]
      self._rn_root_euler[env_ids] = self._rn_root_euler_tgt[env_ids]

  def _update_command(self) -> None:
    self.time_steps += 1
    # Loop within each env's OWN clip length (clips have different lengths).
    wrap = torch.where(self.time_steps >= self._clip_lengths)[0]
    if wrap.numel() > 0:
      self._resample_command(wrap)
      self._env.sim.forward()
    # v18-A: advance the reference noise BEFORE update_relative_body_poses so the
    # noised anchor propagates into this step's relative-body reward targets.
    # Piecewise-constant per ``ref_noise_block_steps`` (a fresh target every block,
    # matching the brain's chunk cadence) with a light per-step EMA so transitions
    # are smoothed rather than razor discontinuities.
    if self._rn_enabled:
      self._rn_step += 1
      if self._rn_step % max(1, self.cfg.ref_noise_block_steps) == 0:
        self._rn_draw_targets(torch.arange(self.num_envs, device=self.device))
      a = self.cfg.ref_noise_smooth
      self._rn_joint = a * self._rn_joint + (1 - a) * self._rn_joint_tgt
      self._rn_root_pos = a * self._rn_root_pos + (1 - a) * self._rn_root_pos_tgt
      self._rn_root_euler = a * self._rn_root_euler + (1 - a) * self._rn_root_euler_tgt
    self.update_relative_body_poses()

  def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
    # Used by the verifier: keep the currently-selected clip, jump to a frame.
    self.time_steps[env_ids] = frame
    self._write_reference_state_to_sim(
      env_ids,
      self.body_pos_w[env_ids, 0],
      self.body_quat_w[env_ids, 0],
      self.body_lin_vel_w[env_ids, 0],
      self.body_ang_vel_w[env_ids, 0],
      self.joint_pos[env_ids],
      self.joint_vel[env_ids],
    )

  def set_clip(self, env_ids: torch.Tensor, clip: int) -> None:
    """Force a specific clip (used by the per-pair re-screen verifier)."""
    self.clip_idx[env_ids] = clip
    shared = getattr(self._env, "_multi_clip_ids", None)
    if shared is None or shared.shape[0] != self.num_envs:
      shared = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
      self._env._multi_clip_ids = shared
    shared[env_ids] = clip


@dataclass(kw_only=True)
class MultiMotionCommandCfg(MotionCommandCfg):
  """Config for a multi-clip motion command.

  ``motion_files`` replaces the single ``motion_file`` (which is left "" and
  unused). ``is_leader`` marks the command that SAMPLES the shared per-env clip
  index; the other (follower) command reads it so the two agents stay paired.
  """

  motion_files: tuple[str, ...] = field(default_factory=tuple)
  is_leader: bool = True
  random_start: bool = True
  """RSI: sample a random within-clip start frame on resample (training). Set
  False for play/eval to force deterministic frame-0 starts."""

  # --- v18-A reference-noise injection (TRAINING only; OFF for play/eval). -----
  ref_noise_enabled: bool = False
  """Inject brain-like noise into the served reference (see MultiMotionCommand)."""
  ref_noise_joint_scale: float = 0.7
  """Max per-joint reference-noise amplitude (rad) at per-episode scale = 1.
  Calibrated to the measured brain_v17 residual RMSE (~0.7 rad/joint)."""
  ref_noise_root_pos_scale: float = 0.05
  """Max root-position noise amplitude (m) at scale = 1."""
  ref_noise_root_ori_scale: float = 0.1
  """Max root-orientation noise amplitude (rad, per euler axis) at scale = 1."""
  ref_noise_block_steps: int = 5
  """Control steps a noise target is held (brain chunk cadence: 5 steps @ 50 Hz)."""
  ref_noise_smooth: float = 0.5
  """Per-step EMA retention toward the block target (0 = hard piecewise-constant,
  higher = smoother transitions). 0.5 settles a block in ~4-5 steps."""
  ref_noise_fixed_scale: float | None = None
  """If set, use this fixed per-episode noise scale instead of sampling U[0,1]
  (eval-only, to probe a checkpoint at a specific synthetic noise level)."""

  def build(self, env: "ManagerBasedRlEnv") -> MultiMotionCommand:
    return MultiMotionCommand(self, env)
