import json
import os
from pathlib import Path

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import (
  MotionTrackingDistillationRunner,
  MotionTrackingOnPolicyRunner,
)

from .env_cfgs import (
  unitree_h1_dual_flat_tracking_env_cfg,
  unitree_h1_dual_multi_distill_flat_tracking_env_cfg,
  unitree_h1_dual_multi_flat_tracking_env_cfg,
  unitree_h1_dual_multi_noise_flat_tracking_env_cfg,
  unitree_h1_dual_multi_teacher_flat_tracking_env_cfg,
)
from .rl_cfg import (
  unitree_h1_dual_distill_runner_cfg,
  unitree_h1_dual_noise_tracking_ppo_runner_cfg,
  unitree_h1_dual_teacher_ppo_runner_cfg,
  unitree_h1_dual_tracking_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Unitree-H1-Dual",
  env_cfg=unitree_h1_dual_flat_tracking_env_cfg(),
  play_env_cfg=unitree_h1_dual_flat_tracking_env_cfg(play=True),
  rl_cfg=unitree_h1_dual_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)


# ---- Multi-clip dual tracker ----
# Bake the paired-clip NPZs into the env cfg so no per-clip CLI motion-file is
# needed. Clip order defines clip_idx -> clip name and the per-pair re-screen
# relies on that order. The curated set is chosen by a preference chain over the
# train_set_*.json files (first that exists wins); all are read the same way (a
# list of clip-name stems intersected with the dual NPZs on disk), so the
# "Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi" semantics are unchanged.
_REPO_ROOT = Path(__file__).resolve().parents[6]  # .../MUJOCO/mjlab
_MUJOCO_ROOT = _REPO_ROOT.parent  # .../MUJOCO
_DUAL_NPZ_DIR = Path(
  os.environ.get("MJLAB_DUAL_NPZ_DIR", _MUJOCO_ROOT / "mjlab_motions" / "dual_npz")
)
_CLOSEDLOOP = _MUJOCO_ROOT / "robot_project" / "dyadic" / "closedloop"
# Inter-X tier1 screen set (2334 clips). Preferred when present so
# MULTI_CLIP_NAMES enumerates the Inter-X pool for the feasibility screen.
_TRAIN_SET_INTERX = _CLOSEDLOOP / "interx_screen.json"
_TRAIN_SET_FINETUNE = _CLOSEDLOOP / "train_set_finetune.json"
_TRAIN_SET_V16 = _CLOSEDLOOP / "train_set_v16_candidates.json"
_TRAIN_SET_V13 = _CLOSEDLOOP / "train_set_v13_candidates.json"
_TRAIN_SET_V10B = _CLOSEDLOOP / "train_set_v10b.json"
_TRAIN_SET_V7 = _CLOSEDLOOP / "train_set_v7.json"
_TRAIN_SET_V6 = _CLOSEDLOOP / "train_set_v6.json"
_TRAIN_SET_V5 = _CLOSEDLOOP / "train_set_v5.json"
_TRAIN_SET_V3 = _CLOSEDLOOP / "train_set_v3.json"
_SCENARIO_JSON = _CLOSEDLOOP / "scenario_set_bilateral.json"


def _clip_names_from_json(path: Path) -> list[str]:
  """Extract an ordered list of clip-name stems from a set JSON.

  Accepts either a bare JSON list ``["200", "743", ...]`` or a dict carrying
  the names under ``"scenarios"`` (bilateral set) or ``"clips"`` (v3 set).
  """
  obj = json.load(open(path))
  if isinstance(obj, list):
    return [str(c) for c in obj]
  for key in ("scenarios", "clips"):
    if key in obj:
      return [str(c) for c in obj[key]]
  raise KeyError(f"{path.name}: expected a list or a 'scenarios'/'clips' key")


def _multi_clip_lists():
  # Optional override: MJLAB_MULTI_CLIP_JSON lets a caller (e.g. the v20 deploy)
  # load a SMALL clip subset into the Multi task instead of the full screen pool,
  # so env builds are fast and avoid moving a multi-GB motion tensor onto a
  # driver-mismatched GPU. Unset -> unchanged default behavior.
  _override = os.environ.get("MJLAB_MULTI_CLIP_JSON")
  # Prefer train_set_v6.json > v5 > v3 > scenario_set_bilateral.json.
  src = next(
    (
      p
      for p in (
        *([Path(_override)] if _override else []),
        _TRAIN_SET_INTERX,
        _TRAIN_SET_FINETUNE,
        _TRAIN_SET_V16,
        _TRAIN_SET_V13,
        _TRAIN_SET_V10B,
        _TRAIN_SET_V7,
        _TRAIN_SET_V6,
        _TRAIN_SET_V5,
        _TRAIN_SET_V3,
        _SCENARIO_JSON,
      )
      if p.exists()
    ),
    _SCENARIO_JSON,
  )
  if not src.exists():
    return (), (), ()
  clips = _clip_names_from_json(src)
  a, b, names = [], [], []
  for c in clips:
    pa = _DUAL_NPZ_DIR / f"{c}_a.npz"
    pb = _DUAL_NPZ_DIR / f"{c}_b.npz"
    if pa.exists() and pb.exists():
      a.append(str(pa))
      b.append(str(pb))
      names.append(str(c))
  return tuple(a), tuple(b), tuple(names)


_MC_A, _MC_B, MULTI_CLIP_NAMES = _multi_clip_lists()

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi",
  env_cfg=unitree_h1_dual_multi_flat_tracking_env_cfg(_MC_A, _MC_B, play=False),
  play_env_cfg=unitree_h1_dual_multi_flat_tracking_env_cfg(_MC_A, _MC_B, play=True),
  rl_cfg=unitree_h1_dual_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)


# ---- Noise-robust cerebellum (reference-noise injection) ----
# Same 300-clip v16 library + same PPO recipe as the plain -Dual-Multi task; the
# only change is brain-like reference-noise injection during training (play/eval
# clean). Registered as a separate task so the v16 tracker + its task stay
# reproducible and the old-vs-new robustness eval can load both checkpoints into
# the identical (clean) play env.
register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi-Noise",
  env_cfg=unitree_h1_dual_multi_noise_flat_tracking_env_cfg(_MC_A, _MC_B, play=False),
  play_env_cfg=unitree_h1_dual_multi_noise_flat_tracking_env_cfg(
    _MC_A, _MC_B, play=True
  ),
  rl_cfg=unitree_h1_dual_noise_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)


# ---- TWIST teacher-student (Ze et al.) ----
# Teacher: SAME multi-clip dual task, but the actor is PRIVILEGED (clean critic
# obs + extended future-reference window for both agents). Trained by PPO; its
# checkpoint is the distillation teacher. Student task above is untouched.
register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi-Teacher",
  env_cfg=unitree_h1_dual_multi_teacher_flat_tracking_env_cfg(_MC_A, _MC_B, play=False),
  play_env_cfg=unitree_h1_dual_multi_teacher_flat_tracking_env_cfg(
    _MC_A, _MC_B, play=True
  ),
  rl_cfg=unitree_h1_dual_teacher_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

# Distillation: ONE env exposes both the deployable student obs ('actor' group,
# 368-dim) and the privileged teacher obs ('teacher' group). rsl_rl's
# Distillation behavior-clones the teacher checkpoint into the student.
register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi-Distill",
  env_cfg=unitree_h1_dual_multi_distill_flat_tracking_env_cfg(_MC_A, _MC_B, play=False),
  play_env_cfg=unitree_h1_dual_multi_distill_flat_tracking_env_cfg(
    _MC_A, _MC_B, play=True
  ),
  rl_cfg=unitree_h1_dual_distill_runner_cfg(),
  runner_cls=MotionTrackingDistillationRunner,
)
