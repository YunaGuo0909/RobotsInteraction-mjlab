"""V14-A: offline multimodal expert-demonstration collector for the VLA brain.

Drives the CURRENT-BEST dual-H1 tracking policy (checkpoint = a CLI arg, since
v13 may supersede v12) through curated clips exactly like
``render_dyadic_montage_v10.rollout_pair`` and records, at 10Hz (every 5th
50Hz control step), for EACH agent as "ego":
  (a) egocentric head/torso camera RGB (224x224, forward-facing, ~90deg fovy);
  (b) proprioception (own joint pos/vel, own anchor(torso) pose/vel);
  (c) a pseudo-caption string (clip -> caption map, ``vla_captions.json``);
  (d) the TARGET action chunk: the next 16 frames (0.32s @ 50Hz) of the ego
      agent's reference joint positions (19) + reference anchor(torso) pose
      relative to the CURRENT ego anchor frame (3 pos + 6 rotmat-cols) -- this
      is deliberately the exact format of the tracker's own
      ``motion_future_joint_pos`` / ``motion_future_anchor_pos_b`` /
      ``motion_future_anchor_ori_b`` observation terms (see
      ``mjlab/src/mjlab/tasks/tracking/mdp/observations.py``), so the brain's
      output slots directly into the existing MotionCommand/cerebellum
      interface with no reformatting.

Egocentric camera: the H1 XML (``asset_zoo/robots/unitree_h1/xmls/h1.xml``) has
no head camera. We add one programmatically via the ``MjSpec`` API
(``SceneCfg.spec_fn`` hook, run after entities+sensors are merged but before
compile) at the ``torso_link`` body of each entity (torso_link's own origin
coincides with the pelvis-height origin; head geoms sit at local z~=0.66-0.68,
see h1.xml ``head_collision``/``helmet_collision``). This is a **plain MjSpec
camera** (no CameraSensor/SensorContext/mujoco_warp GPU-render machinery
touched) so it renders through the same proven CPU/EGL
``OffscreenRenderer.update(data, camera=name)`` path already used by
``render_dyadic_montage_v10.py``.

Run (smoke test, 1 env, 2 clips):
  MUJOCO_GL=egl uv run python vla_collect.py smoke-test \
    --checkpoint-file logs/rsl_rl/h1_dual_tracking/2026-07-15_17-20-23/model_15999.pt

Full collection (later, once the GPU is free -- see arithmetic in
``report_storage_estimate()``):
  MUJOCO_GL=egl uv run python vla_collect.py collect \
    --checkpoint-file <ckpt> \
    --clips-file ../robot_project/dyadic/closedloop/train_set_v13_candidates.json \
    --seeds 0 1 2
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.lab_api.math import matrix_from_quat, subtract_frame_transforms
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

_d = tempfile.mkdtemp()
_link = os.path.join(_d, "ffmpeg")
if not os.path.exists(_link):
  os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), _link)
os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
from PIL import Image  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
MUJOCO_ROOT = REPO_ROOT.parent
NPZ_DIR = MUJOCO_ROOT / "mjlab_motions" / "dual_npz"
VLA_DATA_DIR = MUJOCO_ROOT / "mjlab_motions" / "vla_data"
CAPTIONS_PATH = MUJOCO_ROOT / "mjlab_motions" / "vla_captions.json"
V13_CANDIDATES = (
  MUJOCO_ROOT
  / "robot_project"
  / "dyadic"
  / "closedloop"
  / "train_set_v13_candidates.json"
)

CHUNK_LEN = 16  # future reference frames recorded per tick (0.32s @ 50Hz).
BRAIN_SUBSAMPLE = 5  # 50Hz sim -> 10Hz brain tick.
IMG_SIZE = 224
FOVY = 90.0
# Camera pos in torso_link's LOCAL frame. torso_link has NO ``pos`` attribute
# in h1.xml, i.e. its origin coincides with the pelvis-height origin, and its
# own geoms reach head height at local z~=0.6-0.68 (head_collision capsule
# "0.05 0 0.68 0.05 0 0.6", helmet_collision sphere at "0.045 0 0.68"). Camera
# sits at head height, slightly forward (matches the helmet geom).
EGO_CAM_POS = (0.05, 0.0, 0.66)
# xyaxes = (local X axis, local Y axis) expressed in the parent (torso_link)
# frame. Verified numerically (see V14-A results) with an isolated MjSpec:
# xyaxes=(0,-1,0, 0,0,1) makes the camera's forward (-Z_cam) point along
# body +X and its up (+Y_cam) point along body +Z -- i.e. forward-facing,
# upright, matching the H1's own +X-forward / +Z-up convention.
EGO_CAM_XYAXES = (0.0, -1.0, 0.0, 0.0, 0.0, 1.0)

_DEMO_CAPTIONS = {
  "6971": "walk to your partner and reach toward them",
  "7576": "pull your partner by the arm",
  "3390": "support your partner as they lean down",
  "3351": "put your hand on your partner's shoulder",
  "3950": "reach out and pull your partner",
}


def _make_spec_fn():
  """SceneCfg.spec_fn callback: add one forward-facing head camera per H1."""

  def _fn(spec: mujoco.MjSpec) -> None:
    for entity, cam_name in (("robot", "ego_a"), ("robot_b", "ego_b")):
      body = spec.body(f"{entity}/torso_link")
      body.add_camera(
        name=cam_name,
        pos=EGO_CAM_POS,
        xyaxes=EGO_CAM_XYAXES,
        fovy=FOVY,
        resolution=[IMG_SIZE, IMG_SIZE],
      )

  return _fn


# --------------------------------------------------------------------------
# Caption map (pseudo-captions until real InterHuman annots/ are available).
# --------------------------------------------------------------------------


def _generic_caption(meta: dict) -> str:
  """Truthful generic caption from dynamic_interaction / IAMR-manifest stats.

  Not a real annotation -- a heuristic sentence grounded in per-clip contact
  and proximity statistics computed earlier in the pipeline (44_v13_qa_and_
  candidates.py), so it is truthful (never claims contact that wasn't
  measured) even though it is not human-written.
  """
  prox = float(meta.get("proximity_frac") or 0.0)
  trans = int(meta.get("contact_transitions") or 0)
  inter = float(meta.get("interaction_component") or 0.0)
  if trans >= 3:
    return "reach toward your partner and make repeated contact"
  if trans >= 1 or prox > 0.3:
    return "approach your partner and make contact"
  if inter > 0.3:
    return "move together with your partner in close proximity"
  return "interact with your partner"


def build_caption_map(write: bool = True) -> dict[str, str]:
  """Build clip_id -> pseudo-caption for every v13 candidate clip.

  The 5 demo clips get hand-written captions (task brief); the remaining
  115 (of the 120-clip v13 candidate list) get a generic-but-truthful caption
  derived from their dynamic_interaction / contact metadata. Real InterHuman
  annots/ (not yet downloaded) should replace this map wholesale later --
  only the clip_id keys need to stay stable.
  """
  captions = dict(_DEMO_CAPTIONS)
  if V13_CANDIDATES.exists():
    manifest = json.loads(V13_CANDIDATES.read_text())
    per_clip = {str(r["clip"]): r for r in manifest.get("per_clip", [])}
    for cid in manifest.get("scenarios", []):
      cid = str(cid)
      if cid in captions:
        continue
      meta = per_clip.get(cid, {})
      captions[cid] = _generic_caption(meta)
  if write:
    VLA_DATA_DIR.mkdir(parents=True, exist_ok=True)
    CAPTIONS_PATH.write_text(json.dumps(captions, indent=2, sort_keys=True))
  return captions


# --------------------------------------------------------------------------
# Rollout + record.
# --------------------------------------------------------------------------


def _proprio(cmd: MotionCommand) -> np.ndarray:
  """Own joint pos(19)/vel(19) + own anchor(torso) pose(7)/vel(6) = 51 dims."""
  vec = torch.cat(
    [
      cmd.robot_joint_pos[0],
      cmd.robot_joint_vel[0],
      cmd.robot_anchor_pos_w[0],
      cmd.robot_anchor_quat_w[0],
      cmd.robot_anchor_lin_vel_w[0],
      cmd.robot_anchor_ang_vel_w[0],
    ]
  )
  return vec.detach().cpu().numpy().astype(np.float32)


def _future_chunk(cmd: MotionCommand) -> tuple[np.ndarray, np.ndarray]:
  """Next CHUNK_LEN frames of ego reference joint_pos(19) + anchor pose_b(9).

  anchor pose_b = 3 pos + 6 rotmat-cols, both expressed in the CURRENT ego
  anchor(torso) frame via ``subtract_frame_transforms`` -- identical
  convention to ``motion_future_anchor_pos_b``/``_ori_b`` in
  ``mjlab/tasks/tracking/mdp/observations.py``, just evaluated at every
  step 1..CHUNK_LEN instead of the fixed {5, 15} lookahead set. Returns
  (chunk[CHUNK_LEN,28] float32, valid[CHUNK_LEN] uint8); valid=0 marks steps
  clamped past the clip end (last-frame padding).
  """
  total = cmd.motion.time_step_total
  cur = int(cmd.time_steps[0].item())
  jp_list, pos_list, ori_list, valid_list = [], [], [], []
  for k in range(1, CHUNK_LEN + 1):
    jp_list.append(cmd.future_joint_pos(k)[0])
    pos_b, ori_b = subtract_frame_transforms(
      cmd.robot_anchor_pos_w,
      cmd.robot_anchor_quat_w,
      cmd.future_anchor_pos_w(k),
      cmd.future_anchor_quat_w(k),
    )
    mat = matrix_from_quat(ori_b)
    ori6 = mat[..., :2].reshape(mat.shape[0], -1)[0]
    pos_list.append(pos_b[0])
    ori_list.append(ori6)
    valid_list.append(1 if (cur + k) < total else 0)
  chunk = torch.cat(
    [torch.stack(jp_list), torch.stack(pos_list), torch.stack(ori_list)], dim=-1
  )
  return (
    chunk.detach().cpu().numpy().astype(np.float32),
    np.asarray(valid_list, dtype=np.uint8),
  )


def rollout_and_record(
  clip_id: str,
  seed: int,
  checkpoint_file: str,
  task_id: str,
  device: str,
  image_size: int = IMG_SIZE,
  save_check_frames: bool = False,
) -> tuple[dict[str, np.ndarray], dict, list[np.ndarray]]:
  """Roll out the tracker on one clip and record one 10Hz VLA shard.

  Mirrors ``render_dyadic_montage_v10.rollout_pair`` (same env cfg / policy
  loading path) but adds the ego cameras and records the VLA tuples instead
  of a viewer-follow-cam video. Returns (arrays_dict, info, check_frames) --
  check_frames is a handful of (ego_a, ego_b) frame pairs for visual QA (only
  populated if ``save_check_frames``).
  """
  env_cfg = load_env_cfg(task_id, play=True)
  for cmd_name, mf in (
    ("motion", f"{NPZ_DIR}/{clip_id}_a.npz"),
    ("motion_b", f"{NPZ_DIR}/{clip_id}_b.npz"),
  ):
    cmd_cfg = env_cfg.commands[cmd_name]
    assert isinstance(cmd_cfg, MotionCommandCfg)
    cmd_cfg.motion_file = mf
    cmd_cfg.sampling_mode = "start"
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)
  env_cfg.scene.spec_fn = _make_spec_fn()

  torch.manual_seed(seed)
  np.random.seed(seed)

  agent_cfg = load_rl_cfg(task_id)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(checkpoint_file, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_a = cast(MotionCommand, env.command_manager.get_term("motion"))
  cmd_b = cast(MotionCommand, env.command_manager.get_term("motion_b"))
  clip_steps = int(cmd_a.motion.time_step_total)

  viewer_cfg = ViewerConfig(height=image_size, width=image_size)
  renderer = OffscreenRenderer(
    model=env.sim.mj_model, cfg=viewer_cfg, scene=env.scene, sim_model=env.sim.model
  )
  renderer.initialize()

  buf = {
    "images_a": [],
    "images_b": [],
    "proprio_a": [],
    "proprio_b": [],
    "chunk_a": [],
    "chunk_b": [],
    "chunk_valid_a": [],
    "chunk_valid_b": [],
    "sim_step": [],
  }
  check_frames = []

  obs = wrapped.get_observations()
  survived = 0
  for step in range(clip_steps):
    with torch.no_grad():
      actions = policy(obs)

    if step % BRAIN_SUBSAMPLE == 0:
      renderer.update(env.sim.data, camera="ego_a")
      img_a = renderer.render()
      renderer.update(env.sim.data, camera="ego_b")
      img_b = renderer.render()
      chunk_a, valid_a = _future_chunk(cmd_a)
      chunk_b, valid_b = _future_chunk(cmd_b)
      buf["images_a"].append(img_a.copy())
      buf["images_b"].append(img_b.copy())
      buf["proprio_a"].append(_proprio(cmd_a))
      buf["proprio_b"].append(_proprio(cmd_b))
      buf["chunk_a"].append(chunk_a)
      buf["chunk_b"].append(chunk_b)
      buf["chunk_valid_a"].append(valid_a)
      buf["chunk_valid_b"].append(valid_b)
      buf["sim_step"].append(step)
      if save_check_frames:
        check_frames.append((img_a.copy(), img_b.copy()))

    obs, _, dones, _ = wrapped.step(actions)
    survived = step + 1
    if bool(dones[0].item()):
      break

  info = {
    "clip": clip_id,
    "seed": seed,
    "clip_steps": clip_steps,
    "survived": survived,
    "n_ticks": len(buf["sim_step"]),
  }
  arrays = {
    "images_a": np.stack(buf["images_a"]).astype(np.uint8),
    "images_b": np.stack(buf["images_b"]).astype(np.uint8),
    "proprio_a": np.stack(buf["proprio_a"]),
    "proprio_b": np.stack(buf["proprio_b"]),
    "chunk_a": np.stack(buf["chunk_a"]),
    "chunk_b": np.stack(buf["chunk_b"]),
    "chunk_valid_a": np.stack(buf["chunk_valid_a"]),
    "chunk_valid_b": np.stack(buf["chunk_valid_b"]),
    "sim_step": np.asarray(buf["sim_step"], dtype=np.int32),
  }

  renderer.close()
  env.close()
  del env, wrapped, runner, policy
  torch.cuda.empty_cache()
  return arrays, info, check_frames


def _shard_bytes(arrays: dict[str, np.ndarray]) -> int:
  return sum(int(a.nbytes) for a in arrays.values())


def collect_clip(
  clip_id: str,
  seed: int,
  checkpoint_file: str,
  task_id: str,
  device: str,
  save_check_frames: bool = False,
) -> dict:
  arrays, info, check_frames = rollout_and_record(
    clip_id,
    seed,
    checkpoint_file,
    task_id,
    device,
    save_check_frames=save_check_frames,
  )
  VLA_DATA_DIR.mkdir(parents=True, exist_ok=True)
  shard_path = VLA_DATA_DIR / f"{clip_id}_{seed}.npz"
  np.savez_compressed(shard_path, **cast(dict[str, Any], arrays))
  info["path"] = str(shard_path)
  info["bytes"] = _shard_bytes(arrays)
  info["bytes_on_disk"] = shard_path.stat().st_size
  if save_check_frames and check_frames:
    checks_dir = VLA_DATA_DIR / "checks"
    checks_dir.mkdir(exist_ok=True)
    idxs = np.linspace(0, len(check_frames) - 1, min(4, len(check_frames))).astype(int)
    for i in idxs:
      img_a, img_b = check_frames[i]
      Image.fromarray(img_a).save(checks_dir / f"vla_check_{clip_id}_a_t{i}.png")
      Image.fromarray(img_b).save(checks_dir / f"vla_check_{clip_id}_b_t{i}.png")
  return info


# --------------------------------------------------------------------------
# Storage arithmetic.
# --------------------------------------------------------------------------


def report_storage_estimate(
  bytes_per_tick: float,
  disk_bytes_per_tick: float,
  n_clips: int = 120,
  n_egos: int = 2,
  n_seeds: int = 3,
  mean_seconds: float = 3.1445833333333337,
) -> dict:
  """Extrapolate the full-run size from smoke-test-measured per-tick bytes.

  ``mean_seconds`` defaults to the actual mean duration of the 120 v13
  candidate clips (train_set_v13_candidates.json). Reports both the RAW
  in-memory size (uint8 images + float32 chunks/proprio, ``np.nbytes``) and
  the on-disk size after ``np.savez_compressed`` (measured ~4.9-5.2x smaller
  in the smoke test -- mostly flat sky/floor pixels compress well; real
  compression will vary with scene content, so treat the raw figure as the
  conservative upper bound).
  """
  ticks_per_clip = mean_seconds * (50.0 / BRAIN_SUBSAMPLE)
  total_ticks = ticks_per_clip * n_clips * n_egos * n_seeds
  total_bytes = total_ticks * bytes_per_tick
  total_disk_bytes = total_ticks * disk_bytes_per_tick
  return {
    "bytes_per_tick_measured_raw": bytes_per_tick,
    "bytes_per_tick_measured_disk": disk_bytes_per_tick,
    "ticks_per_clip_est": ticks_per_clip,
    "n_clips": n_clips,
    "n_egos": n_egos,
    "n_seeds": n_seeds,
    "total_ticks_est": total_ticks,
    "total_bytes_raw_est": total_bytes,
    "total_gib_raw_est": total_bytes / (1024**3),
    "total_bytes_disk_est": total_disk_bytes,
    "total_gib_disk_est": total_disk_bytes / (1024**3),
  }


# --------------------------------------------------------------------------
# CLI.
# --------------------------------------------------------------------------


def smoke_test(
  checkpoint_file: str = (
    "logs/rsl_rl/h1_dual_tracking/2026-07-15_17-20-23/model_15999.pt"
  ),
  clips: tuple[str, ...] = ("6971", "7576"),
  seed: int = 0,
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual",
  device: str | None = None,
) -> None:
  """Collect 2 clips end-to-end at num_envs=1; verify shapes + save check PNGs."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  build_caption_map()

  results = []
  total_bytes_raw = 0
  total_bytes_disk = 0
  total_rows = 0
  for cid in clips:
    print(f"\n===== smoke-test clip {cid} =====")
    info = collect_clip(
      cid, seed, checkpoint_file, task_id, device, save_check_frames=True
    )
    print(json.dumps(info, indent=2))
    results.append(info)
    total_bytes_raw += info["bytes"]
    total_bytes_disk += info["bytes_on_disk"]
    total_rows += info["n_ticks"] * 2  # both egos.

  # Print shapes/dtypes of the last shard for verification.
  last_path = results[-1]["path"]
  with np.load(last_path) as z:
    print(f"\n--- shapes/dtypes: {last_path} ---")
    for k in z.files:
      print(f"  {k}: shape={z[k].shape} dtype={z[k].dtype}")

  n_ticks_total = max(sum(r["n_ticks"] for r in results), 1)
  bytes_per_tick = total_bytes_raw / n_ticks_total
  disk_bytes_per_tick = total_bytes_disk / n_ticks_total
  est = report_storage_estimate(bytes_per_tick, disk_bytes_per_tick)
  print("\n--- storage arithmetic (measured bytes/tick extrapolated) ---")
  print(json.dumps(est, indent=2))
  print(
    f"\nDATASET ROW COUNT (this smoke test): {total_rows} rows (= sum ticks x 2 egos)"
  )
  print("Check PNGs written to:", VLA_DATA_DIR / "checks")


def collect(
  checkpoint_file: str,
  clips_file: str = str(V13_CANDIDATES),
  clips: tuple[str, ...] = (),
  seeds: tuple[int, ...] = (0, 1, 2),
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual",
  device: str | None = None,
) -> None:
  """Full collection run (NOT run in this smoke pass -- GPU busy with v13)."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  captions = build_caption_map()

  if clips:
    clip_list = list(clips)
  else:
    manifest = json.loads(Path(clips_file).read_text())
    clip_list = [str(c) for c in manifest["scenarios"]]

  index = []
  for cid in clip_list:
    for seed in seeds:
      shard = VLA_DATA_DIR / f"{cid}_{seed}.npz"
      if shard.exists():
        print(f"[skip] {cid}_{seed} exists")
        continue
      print(f"\n===== collecting clip {cid} seed {seed} =====")
      info = collect_clip(cid, seed, checkpoint_file, task_id, device)
      info["caption"] = captions.get(cid, "interact with your partner")
      index.append(info)
      print(json.dumps(info))

  index_path = VLA_DATA_DIR / "index.json"
  index_path.write_text(
    json.dumps(
      {
        "checkpoint": checkpoint_file,
        "task_id": task_id,
        "n_clips": len(clip_list),
        "seeds": list(seeds),
        "shards": index,
      },
      indent=2,
    )
  )
  print(f"\nWrote index: {index_path} ({len(index)} shards)")


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict(
    {
      "smoke-test": smoke_test,
      "collect": collect,
    }
  )
