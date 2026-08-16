"""V18-C deploy: does the full v18 stack produce surviving brain-driven
action-reaction?

STACK (all four arms share the NOISE-HARDENED cerebellum, v18-A):
  CEREBELLUM = logs/rsl_rl/h1_dual_tracking_noise/.../model_31999.pt on the
               Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi-Noise task (play=clean).
  BRAIN      = one of:
    scripted   : no injection (GT reference reactor = the survival CEILING).
    v17state   : v17 state-conditioned diffusion brain (old best), in-process
                 (mjlab-venv torch) -- reuses vla_deploy_v17.Brain/Vision. This
                 row isolates the HARDENED-vs-old-cerebellum contribution
                 (v17 recorded 0% for this brain on the OLD v16 cerebellum).
    smolvla    : SmolVLA v18-B (pure vision), served from .venv_lerobot over a
                 Unix socket (two-venv bridge; brain_server_v18.py). K candidates
                 in ONE batched sample_actions; optional risk_head_v17 ranking.

Actor = GT scripted (dataset motion). Reactor = brain-driven. Injection machinery
(inject_chunk / ori6->quat) is v17's, adapted to the MultiMotionCommand's 2D
[clip_idx, time_step] frame accessors.

  MUJOCO_GL=egl uv run python vla_deploy_v18.py smoke --clip 6387 --brain smolvla
  MUJOCO_GL=egl uv run python vla_deploy_v18.py deploy --seeds 0 1
  MUJOCO_GL=egl uv run python vla_deploy_v18.py reactivity
  MUJOCO_GL=egl uv run python vla_deploy_v18.py film
"""

from __future__ import annotations

import json
import os
import pickle
import socket
import struct
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.config.h1_dual import MULTI_CLIP_NAMES
from mjlab.tasks.tracking.mdp.multi_commands import (
  MultiMotionCommand,
  MultiMotionCommandCfg,
)
from mjlab.utils.lab_api.math import combine_frame_transforms
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

REPO_ROOT = Path(__file__).resolve().parent
MUJOCO_ROOT = REPO_ROOT.parent
if str(MUJOCO_ROOT) not in sys.path:
  sys.path.insert(0, str(MUJOCO_ROOT))

# Reuse v17's proven helpers (same mjlab venv): injection math, rankers, labels,
# the v17 state brain + its SmolVLM2 vision tower, history padding, probe-diff.
import vla_deploy_v17 as v17  # noqa: E402
from vla_collect import (  # noqa: E402
  BRAIN_SUBSAMPLE,
  CHUNK_LEN,
  IMG_SIZE,
  _make_spec_fn,
  _proprio,
)
from robot_project.vla.dataset_v17 import HIST, WIN, _ANCHOR_POS  # noqa: E402

NOISE_CKPT = (
  REPO_ROOT / "logs" / "rsl_rl" / "h1_dual_tracking_noise"
  / "2026-07-29_15-37-33_v18a_noise" / "model_31999.pt"
)
TASK_ID = "Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi-Noise"
CAPTIONS = MUJOCO_ROOT / "mjlab_motions" / "vla_captions_real.json"
RESULTS_OUT = MUJOCO_ROOT / "robot_project" / "results" / "vla_deploy_v18.json"
VIDEO_DIR = MUJOCO_ROOT / "data" / "videos" / "vla_v18"
LEROBOT_PY = REPO_ROOT / ".venv_lerobot" / "bin" / "python"
FPS = 50
N_JOINTS = 19

# Same 14 clips v17 deployed on (head-to-head comparability with the 3-gen wall).
# CAVEAT: 13/14 are in v18's TRAIN split (v18 uses a last-30-sorted val split that
# differs from v17's by-clip split); reported honestly. This is a closed-loop
# SURVIVAL test, not an offline generalization claim.
DEPLOY_CLIPS = (
  "6387", "2663", "3950", "6874", "2876", "2016", "6971",
  "5907", "6589", "3317", "4700", "1025", "7441", "7103",
)
INTERVENTION_CLIPS = ("6387", "2663", "3950", "6874", "2876", "2016")
PUSH_VEL = 2.0

_CLIP2IDX = {n: i for i, n in enumerate(MULTI_CLIP_NAMES)}
_CAP_CACHE: dict | None = None


def _caption(clip_id: str) -> str:
  global _CAP_CACHE
  if _CAP_CACHE is None:
    _CAP_CACHE = json.loads(CAPTIONS.read_text()) if CAPTIONS.exists() else {}
  caps = _CAP_CACHE.get(clip_id)
  if not caps:
    return "two robots interact."
  return caps[0]  # index 0 = val convention (matches v18 training/eval).


# --------------------------------------------------------------------------
# SmolVLA brain client (talks to brain_server_v18.py in .venv_lerobot).
# --------------------------------------------------------------------------
class SmolVLAClient:
  def __init__(self, sock_path: str = "/tmp/vla_v18_deploy.sock",
               attach: bool = False) -> None:
    """attach=True: connect to an ALREADY-RUNNING server (per-row isolation
    orchestrator keeps one persistent server); else spawn our own."""
    self.sock_path = sock_path
    self.proc = None
    if not attach:
      if os.path.exists(sock_path):
        os.unlink(sock_path)
      env = dict(os.environ)
      env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
      env["TOKENIZERS_PARALLELISM"] = "false"
      # Keep the caching allocator for the server (steady-state inference); the
      # no-caching NVML workaround is only for the env-churning mjlab proc.
      env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
      self.proc = subprocess.Popen(
        [str(LEROBOT_PY), "-m", "robot_project.vla.brain_server_v18",
         "--socket", sock_path],
        cwd=str(MUJOCO_ROOT), env=env)
    for _ in range(240):
      if os.path.exists(sock_path):
        break
      time.sleep(1)
    else:
      raise RuntimeError("brain server socket never appeared")
    self.conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    for _ in range(120):
      try:
        self.conn.connect(sock_path)
        break
      except OSError:
        time.sleep(1)
    else:
      raise RuntimeError("could not connect to brain server")
    r = self._rpc({"cmd": "ping"})
    self.chunk_len = int(r["chunk_len"])
    print(f"[SmolVLAClient] connected; chunk_len={self.chunk_len}", flush=True)

  def _recv_all(self, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
      d = self.conn.recv(n - len(buf))
      if not d:
        raise ConnectionError("brain server closed")
      buf += d
    return buf

  def _rpc(self, obj) -> dict:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    self.conn.sendall(struct.pack(">Q", len(data)) + data)
    (n,) = struct.unpack(">Q", self._recv_all(8))
    return pickle.loads(self._recv_all(n))

  def sample(self, img_u8: np.ndarray, state: np.ndarray, caption: str,
             K: int = 1, seed: int | None = None) -> np.ndarray:
    r = self._rpc({"img": np.ascontiguousarray(img_u8), "state": state,
                   "caption": caption, "K": int(K), "seed": seed})
    return r["chunks"]  # (K,16,28) float32

  def close(self) -> None:
    # Attach mode (proc is None): leave the shared server running for other rows.
    if self.proc is not None:
      try:
        self._rpc({"cmd": "shutdown"})
      except Exception:  # noqa: BLE001
        pass
    try:
      self.conn.close()
    except Exception:  # noqa: BLE001
      pass
    if self.proc is not None:
      try:
        self.proc.wait(timeout=30)
      except Exception:  # noqa: BLE001
        self.proc.kill()


# --------------------------------------------------------------------------
# Injection into the MultiMotionCommand (v17 mechanism + [clip_idx, frame]).
# --------------------------------------------------------------------------
def inject_chunk_multi(cmd_b, chunk, clip_idx, clip_len, env_origin, device):
  cur = int(cmd_b.time_steps[0].item())
  ch = torch.from_numpy(chunk).to(device)
  joint_t = ch[:, :N_JOINTS]
  pos_b = ch[:, N_JOINTS:N_JOINTS + 3]
  ori6 = ch[:, N_JOINTS + 3:N_JOINTS + 9]
  quat_b = v17._ori6_to_quat(ori6)
  r_pos = cmd_b.robot_anchor_pos_w[0:1].expand(CHUNK_LEN, -1)
  r_quat = cmd_b.robot_anchor_quat_w[0:1].expand(CHUNK_LEN, -1)
  world_pos, world_quat = combine_frame_transforms(r_pos, r_quat, pos_b, quat_b)
  local_pos = world_pos - env_origin[None, :]
  anchor_col = cmd_b.motion_anchor_body_index
  for k in range(1, CHUNK_LEN + 1):
    f = cur + k
    if f >= clip_len:
      break
    cmd_b.motion.joint_pos[clip_idx, f] = joint_t[k - 1]
    cmd_b.motion.body_pos_w[clip_idx, f, anchor_col] = local_pos[k - 1]
    cmd_b.motion.body_quat_w[clip_idx, f, anchor_col] = world_quat[k - 1]
  return joint_t.detach().cpu().numpy()


# --------------------------------------------------------------------------
# Rollout.
# --------------------------------------------------------------------------
def deploy_rollout(
  clip_id: str, seed: int, brain_mode: str, device: str,
  smolvla: "SmolVLAClient | None" = None,
  v17brain: "v17.Brain | None" = None, v17vision: "v17.Vision | None" = None,
  ranker: "v17.RiskRankerV17 | None" = None, rank_k: int = 1,
  perturb: str = "none", perturb_frac: float = 0.4,
  record_video: bool = False, probe: bool = False, n_infer: int = 20,
  blind: bool = False, det_seed: bool = False,
  record_chunk_joints: bool = False, capture_qpos: bool = False,
) -> dict:
  """One reactor rollout on the noise-hardened cerebellum.

  brain_mode in {"scripted","v17state","smolvla"}. probe=True keeps the reactor
  SCRIPTED and only records brain chunks (full + vision-blinded) for the
  reactivity delta -- no injection (v14-C/v17 probe design).
  """
  clip_idx = _CLIP2IDX[clip_id]
  drive = brain_mode != "scripted" and not probe
  use_brain = brain_mode != "scripted"

  env_cfg = load_env_cfg(TASK_ID, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)
  for name in ("motion", "motion_b"):
    cmd = env_cfg.commands[name]
    assert isinstance(cmd, MultiMotionCommandCfg)
    cmd.ref_noise_enabled = False
    # Clean deterministic frame-0 GT start: the play cfg clears pose/vel DR but
    # leaves a +-0.1 rad joint perturbation that (seeded) makes even the scripted
    # GT ceiling topple early on marginal clips. Zero it so scripted is a true
    # ceiling and seeds vary only the brain -- a fair, reproducible deploy eval.
    cmd.joint_position_range = (0.0, 0.0)
  if use_brain:
    env_cfg.scene.spec_fn = _make_spec_fn()

  torch.manual_seed(seed)
  np.random.seed(seed)

  agent_cfg = load_rl_cfg(TASK_ID)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(str(NOISE_CKPT), map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_a = cast(MultiMotionCommand, env.command_manager.get_term("motion"))
  cmd_b = cast(MultiMotionCommand, env.command_manager.get_term("motion_b"))
  # Pin BOTH agents to the target clip (leader writes shared, follower reads).
  assign = torch.full((env.num_envs,), clip_idx, dtype=torch.long, device=device)
  for c in (cmd_a, cmd_b):
    c.pin_clip = True
    c.clip_idx[:] = assign
  env._multi_clip_ids = assign.clone()

  obs, _ = wrapped.env.reset()
  obs = wrapped.get_observations()
  clip_len = int(cmd_b.motion.lengths[clip_idx].item())
  env_origin = env.scene.env_origins[0]
  gt_joint_b = cmd_b.motion.joint_pos[clip_idx].clone()

  caption = _caption(clip_id)
  t_p = int(round(perturb_frac * clip_len)) if perturb != "none" else -1
  actor = env.scene["robot"]

  ego_renderer = None
  if use_brain:
    ego_renderer = OffscreenRenderer(
      model=env.sim.mj_model, cfg=ViewerConfig(height=IMG_SIZE, width=IMG_SIZE),
      scene=env.scene, sim_model=env.sim.model)
    ego_renderer.initialize()

  world_renderer = None
  frames: list[np.ndarray] = []
  if record_video:
    mid_a = cmd_a.motion.body_pos_w[clip_idx, :clip_len, 0].mean(0)
    mid_b = cmd_b.motion.body_pos_w[clip_idx, :clip_len, 0].mean(0)
    sep = float(torch.norm(mid_a[:2] - mid_b[:2]).item())
    midpoint = ((mid_a + mid_b) / 2.0 + env_origin).cpu().numpy()
    world_renderer = OffscreenRenderer(
      model=env.sim.mj_model,
      cfg=ViewerConfig(
        height=480, width=640, origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(float(midpoint[0]), float(midpoint[1]), 0.9),
        distance=max(4.0, 2.2 + sep), elevation=-12.0, azimuth=90),
      scene=env.scene, sim_model=env.sim.model)
    world_renderer.initialize()

  # v17-state brain conditioning buffers.
  img_feat_buf: list[np.ndarray] = []
  actor_buf: list[np.ndarray] = []
  txt_feat = (v17._caption_feat(clip_id, device)[None]
              if brain_mode == "v17state" else None)

  jerr_b: list[float] = []
  pelvis_b: list[float] = []
  inter_dist: list[float] = []
  qpos_log: list[np.ndarray] = []
  chunk_ticks: list[dict] = []
  probe_ticks: list[dict] = []
  frozen_frame = None

  def _sample_v17(dv=False, da=False, step=0) -> np.ndarray:
    if det_seed:
      torch.manual_seed(10_000 + step)
    ego_t = torch.from_numpy(prop_b.astype(np.float32))[None].to(device)
    img_hist = v17._hist_pad(img_feat_buf, HIST)
    aw = v17._hist_pad(actor_buf, WIN).astype(np.float32).copy()
    aw[:, _ANCHOR_POS] = aw[:, _ANCHOR_POS] - prop_b[_ANCHOR_POS][None, :]
    img_t = torch.from_numpy(img_hist.astype(np.float32))[None].to(device)
    aw_t = torch.from_numpy(aw)[None].to(device)
    return v17brain.sample(ego_t, img_t, txt_feat, aw_t,
                           drop_vision=dv, drop_actor=da, n_infer=n_infer)

  survived = 0
  for step in range(clip_len):
    if use_brain and step % BRAIN_SUBSAMPLE == 0:
      assert ego_renderer is not None
      ego_renderer.update(env.sim.data, camera="ego_b")
      img_b = ego_renderer.render()          # (224,224,3) uint8
      prop_b = _proprio(cmd_b)
      prop_a = _proprio(cmd_a)
      cur = int(cmd_b.time_steps[0].item())
      post = bool(t_p >= 0 and step >= t_p)

      if brain_mode == "v17state":
        img_feat_buf.append(v17vision.feat(img_b))
        actor_buf.append(prop_a)

      rank_info = None
      if probe:
        if brain_mode == "smolvla":
          full = smolvla.sample(img_b, prop_b, caption, 1)[0]
          blind = smolvla.sample(np.zeros_like(img_b), prop_b, caption, 1)[0]
        else:  # v17state
          full = _sample_v17()
          blind = _sample_v17(dv=True)
        probe_ticks.append({
          "step": step, "cur_ts": cur, "post_perturb": post,
          "chunk_full": full[:, :N_JOINTS].tolist(),
          "chunk_visblind": blind[:, :N_JOINTS].tolist()})
      elif drive:
        if brain_mode == "smolvla":
          img_in = np.zeros_like(img_b) if blind else img_b
          seed_arg = (10_000 + step) if det_seed else None
          cands = smolvla.sample(img_in, prop_b, caption, rank_k, seed=seed_arg)
          cands = [cands[i] for i in range(cands.shape[0])]
        else:
          cands = [_sample_v17(dv=blind, step=step) for _ in range(rank_k)]
        if ranker is not None and rank_k > 1:
          best, rank_info = ranker.rank(cmd_a, cmd_b, prop_a, prop_b, cands)
          chunk = cands[best]
        else:
          chunk = cands[0]
        inject_chunk_multi(cmd_b, chunk, clip_idx, clip_len, env_origin, device)
        entry = {"step": step, "cur_ts": cur, "post_perturb": post}
        if rank_info is not None:
          entry["rank"] = rank_info
        if record_chunk_joints:
          entry["chunk_joints"] = chunk[:, :N_JOINTS].tolist()
        chunk_ticks.append(entry)

    with torch.no_grad():
      actions = policy(obs)

    cur_ts = int(cmd_b.time_steps[0].item())
    jerr_b.append(float((cmd_b.robot_joint_pos[0] - gt_joint_b[cur_ts]).abs().mean()))
    pelvis_b.append(float(cmd_b.robot_anchor_pos_w[0, 2].item()))
    inter_dist.append(float(torch.norm(
      cmd_a.robot_anchor_pos_w[0, :2] - cmd_b.robot_anchor_pos_w[0, :2]).item()))
    if record_video and world_renderer is not None:
      world_renderer.update(env.sim.data)
      frames.append(world_renderer.render())
    if capture_qpos:
      qpos_log.append(env.sim.data.qpos[0].detach().cpu().numpy().copy())

    obs, _, dones, _ = wrapped.step(actions)
    survived = step + 1

    if perturb == "push" and step == t_p:
      vel = actor.data.root_link_vel_w[0:1].clone()
      vel[0, 1] += PUSH_VEL
      actor.write_root_link_velocity_to_sim(
        vel, env_ids=torch.tensor([0], device=device))
    elif perturb == "freeze" and step >= t_p:
      if frozen_frame is None:
        frozen_frame = int(cmd_a.time_steps[0].item())
      cmd_a.time_steps[0] = frozen_frame

    if bool(dones[0].item()):
      break

  if ego_renderer is not None:
    ego_renderer.close()
  if world_renderer is not None:
    world_renderer.close()
  env.close()
  del env, wrapped, runner, policy
  torch.cuda.empty_cache()

  ja = np.degrees(np.asarray(jerr_b))
  return {
    "clip": clip_id, "seed": seed, "clip_steps": clip_len, "survived": survived,
    "full_survive": survived >= clip_len - 1,
    "reactor_fell": bool(min(pelvis_b) < 0.5) if pelvis_b else True,
    "t_perturb": t_p,
    "jerr_b_mean_deg": round(float(ja.mean()), 3) if len(ja) else None,
    "chunk_ticks": chunk_ticks, "probe_ticks": probe_ticks,
    "frames": frames if record_video else None,
    "qpos": qpos_log if capture_qpos else None,
  }


# --------------------------------------------------------------------------
def _write_results(section: str, payload: dict) -> None:
  RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
  out = json.loads(RESULTS_OUT.read_text()) if RESULTS_OUT.exists() else {}
  out[section] = v17._slim(payload)
  RESULTS_OUT.write_text(json.dumps(out, indent=2))
  print(f"wrote {section} -> {RESULTS_OUT}", flush=True)


# --------------------------------------------------------------------------
def smoke(clip: str = "6387", seed: int = 0, brain: str = "smolvla",
          device: str | None = None) -> None:
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  sv = v17b = vv = None
  if brain == "smolvla":
    sv = SmolVLAClient()
  elif brain == "v17state":
    v17b = v17.Brain("state", device)
    vv = v17.Vision(device)
  try:
    out = deploy_rollout(clip, seed, brain, device, smolvla=sv,
                         v17brain=v17b, v17vision=vv)
  finally:
    if sv is not None:
      sv.close()
  print(json.dumps({
    "clip": clip, "brain": brain, "n_ticks": len(out["chunk_ticks"]),
    "survived": out["survived"], "clip_steps": out["clip_steps"],
    "full_survive": out["full_survive"], "jerr_b_mean_deg": out["jerr_b_mean_deg"],
  }, indent=2))
  assert len(out["chunk_ticks"]) > 0
  print("SMOKE OK")


# --------------------------------------------------------------------------
def deploy_one(clip: str, seed: int, out: str,
               socket_path: str = "/tmp/vla_v18_deploy.sock",
               device: str | None = None, n_infer: int = 20, k: int = 6) -> None:
  """Run ONE (clip, seed) 4-arm row in an ISOLATED process (fresh VRAM, clean
  exit) connecting to a PERSISTENT brain server. Writes the row JSON to `out`.
  This is the unit the per-row orchestrator retries against the flaky driver."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  v17state = v17.Brain("state", device)
  v17vision = v17.Vision(device)
  ranker = v17.RiskRankerV17(device)
  sv = SmolVLAClient(sock_path=socket_path, attach=True)
  try:
    r_scr = deploy_rollout(clip, seed, "scripted", device)
    r_v17 = deploy_rollout(clip, seed, "v17state", device, v17brain=v17state,
                           v17vision=v17vision, n_infer=n_infer)
    r_sv = deploy_rollout(clip, seed, "smolvla", device, smolvla=sv)
    r_svr = deploy_rollout(clip, seed, "smolvla", device, smolvla=sv,
                           ranker=ranker, rank_k=k)
  finally:
    sv.close()
  row = {
    "clip": clip, "seed": seed, "clip_steps": r_scr["clip_steps"],
    "scripted_survived": r_scr["survived"], "scripted_full": r_scr["full_survive"],
    "scripted_jerr_deg": r_scr["jerr_b_mean_deg"],
    "v17state_survived": r_v17["survived"], "v17state_full": r_v17["full_survive"],
    "v17state_jerr_deg": r_v17["jerr_b_mean_deg"],
    "smolvla_survived": r_sv["survived"], "smolvla_full": r_sv["full_survive"],
    "smolvla_jerr_deg": r_sv["jerr_b_mean_deg"],
    "smolvla_ranked_survived": r_svr["survived"],
    "smolvla_ranked_full": r_svr["full_survive"],
    "smolvla_ranked_jerr_deg": r_svr["jerr_b_mean_deg"],
  }
  Path(out).write_text(json.dumps(row))
  print("ROW_OK " + json.dumps(row), flush=True)


# --------------------------------------------------------------------------
def deploy(seeds: tuple[int, ...] = (0, 1),
           clips: tuple[str, ...] = DEPLOY_CLIPS,
           device: str | None = None, n_infer: int = 20, k: int = 6) -> None:
  """The 4-arm eval matrix (all arms on the noise-hardened cerebellum)."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  v17state = v17.Brain("state", device)
  v17vision = v17.Vision(device)
  ranker = v17.RiskRankerV17(device)
  sv = SmolVLAClient()

  # Resume-safety (retry against the intermittent driver-mismatch NVML assert):
  # reload rows already saved and skip those (clip, seed) pairs.
  rows = []
  done = set()
  if RESULTS_OUT.exists():
    prev = json.loads(RESULTS_OUT.read_text()).get("deploy", {}).get("rows", [])
    for r in prev:
      done.add((r["clip"], r["seed"]))
      rows.append(r)
    if rows:
      print(f"[resume] {len(rows)} rows already done; skipping them", flush=True)

  try:
    for cid in clips:
      for seed in seeds:
        if (cid, seed) in done:
          continue
        r_scr = deploy_rollout(cid, seed, "scripted", device)
        r_v17 = deploy_rollout(cid, seed, "v17state", device,
                               v17brain=v17state, v17vision=v17vision,
                               n_infer=n_infer)
        r_sv = deploy_rollout(cid, seed, "smolvla", device, smolvla=sv)
        r_svr = deploy_rollout(cid, seed, "smolvla", device, smolvla=sv,
                               ranker=ranker, rank_k=k)
        row = {
          "clip": cid, "seed": seed, "clip_steps": r_scr["clip_steps"],
          "scripted_survived": r_scr["survived"],
          "scripted_full": r_scr["full_survive"],
          "scripted_jerr_deg": r_scr["jerr_b_mean_deg"],
          "v17state_survived": r_v17["survived"],
          "v17state_full": r_v17["full_survive"],
          "v17state_jerr_deg": r_v17["jerr_b_mean_deg"],
          "smolvla_survived": r_sv["survived"],
          "smolvla_full": r_sv["full_survive"],
          "smolvla_jerr_deg": r_sv["jerr_b_mean_deg"],
          "smolvla_ranked_survived": r_svr["survived"],
          "smolvla_ranked_full": r_svr["full_survive"],
          "smolvla_ranked_jerr_deg": r_svr["jerr_b_mean_deg"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        _write_results("deploy", {"rows": rows, "clips": list(clips),
                                  "seeds": list(seeds), "K": k,
                                  "cerebellum": str(NOISE_CKPT.parent.name),
                                  "note": "partial (incremental)"})
  finally:
    sv.close()

  def _rate(key):
    return round(float(np.mean([r[key] for r in rows])), 3)

  def _mean(key):
    xs = [r[key] for r in rows if r[key] is not None]
    return round(float(np.mean(xs)), 2) if xs else None

  def _median(key):
    xs = [r[key] for r in rows if r[key] is not None]
    return round(float(np.median(xs)), 1) if xs else None

  arms = {}
  for arm in ("scripted", "v17state", "smolvla", "smolvla_ranked"):
    arms[arm] = {
      "full_rate": _rate(f"{arm}_full"),
      "survived_mean": _mean(f"{arm}_survived"),
      "survived_median": _median(f"{arm}_survived"),
      "jerr_deg_mean": _mean(f"{arm}_jerr_deg"),
    }
  summary = {
    "n_rollouts": len(rows), "K": k, "n_infer": n_infer,
    "clips": list(clips), "seeds": list(seeds),
    "cerebellum": str(NOISE_CKPT.parent.name),
    "caveat": "13/14 deploy clips are in v18's train split (survival test, "
              "not offline-generalization); same 14 clips as v17 for head-to-head",
    "arms": arms, "rows": rows,
  }
  print("\n=== V18-C 4-ARM DEPLOY SUMMARY ===")
  print(json.dumps(arms, indent=2))
  _write_results("deploy", summary)


# --------------------------------------------------------------------------
def _chunk_div_by_step(pert: dict, ctrl: dict, post: bool) -> float | None:
  """Mean |injected-chunk(pert) - injected-chunk(ctrl)| over matched steps."""
  cby = {t["step"]: np.asarray(t["chunk_joints"])
         for t in ctrl["chunk_ticks"] if "chunk_joints" in t}
  diffs = []
  for t in pert["chunk_ticks"]:
    if t["post_perturb"] != post or "chunk_joints" not in t:
      continue
    c = cby.get(t["step"])
    if c is None:
      continue
    diffs.append(float(np.abs(np.asarray(t["chunk_joints"]) - c).mean()))
  return round(float(np.mean(diffs)), 5) if diffs else None


def reactivity_driven(clips: tuple[str, ...] = (), seed: int = 0,
                      device: str | None = None, n_infer: int = 20) -> None:
  """BRAIN-DRIVEN reactivity (the genuinely-reactive closed-loop measurement).

  Reactor is brain-DRIVEN (injection ON), actor perturbed (freeze/push) @40%.
  Per (clip, perturb) run 4 rollouts with DETERMINISTIC per-tick brain noise:
    full_ctrl / full_pert   (brain sees the actor via ego vision)
    blind_ctrl / blind_pert (ego image zeroed -> brain cannot see the actor)
  react_full  = mean post-perturb |chunk(full_pert)  - chunk(full_ctrl)|
  react_blind = mean post-perturb |chunk(blind_pert) - chunk(blind_ctrl)|
  reactivity_delta = react_full - react_blind isolates the VISION-transmitted
  reaction to the actor's perturbation. pre_perturb divergence is a determinism
  sanity (must be ~0: same noise + identical pre-perturb sim => identical chunks).
  """
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  # Default: confirmed unranked-FULL survivors >=3 s (>=150 steps) from deploy.
  if not clips:
    clips = ("2663", "2016", "6874", "6971")
  sv = SmolVLAClient()
  out = {"seed": seed, "perturb_frac": 0.4, "push_vel_mps": PUSH_VEL,
         "design": "BRAIN-DRIVEN reactor, actor perturbed, deterministic noise; "
                   "delta = react_full - react_blind (vision-transmitted)",
         "refs": {"v14_push": 0.187, "v15_push": 0.056, "v17_push_vision": 0.018},
         "per_clip": []}
  agg = {p: [] for p in ("freeze", "push")}
  presan = {p: [] for p in ("freeze", "push")}
  # Resume-safety (retry against driver-mismatch crashes): reload done clips.
  done_clips = set()
  if RESULTS_OUT.exists():
    prev = json.loads(RESULTS_OUT.read_text()).get("reactivity_driven", {})
    for r in prev.get("per_clip", []):
      out["per_clip"].append(r)
      done_clips.add(r["clip"])
      for p in ("freeze", "push"):
        if r.get(p, {}).get("reactivity_delta") is not None:
          agg[p].append(r[p]["reactivity_delta"])
        if r.get(p, {}).get("pre_perturb_sanity") is not None:
          presan[p].append(r[p]["pre_perturb_sanity"])
  try:
    for cid in clips:
      if cid in done_clips:
        continue
      def _roll(perturb, bl):
        return deploy_rollout(cid, seed, "smolvla", device, smolvla=sv,
                              perturb=perturb, blind=bl, det_seed=True,
                              record_chunk_joints=True)
      row = {"clip": cid}
      for ptype in ("freeze", "push"):
        fc, fp = _roll("none", False), _roll(ptype, False)
        bc, bp = _roll("none", True), _roll(ptype, True)
        rf = _chunk_div_by_step(fp, fc, post=True)
        rb = _chunk_div_by_step(bp, bc, post=True)
        pre = _chunk_div_by_step(fp, fc, post=False)
        delta = (round(rf - rb, 5) if rf is not None and rb is not None else None)
        row[ptype] = {"reactivity_delta": delta, "react_full": rf,
                      "react_blind": rb, "pre_perturb_sanity": pre,
                      "full_survived": fp["survived"], "clip_steps": fp["clip_steps"]}
        if delta is not None:
          agg[ptype].append(delta)
        if pre is not None:
          presan[ptype].append(pre)
      out["per_clip"].append(row)
      print(json.dumps(row), flush=True)
      _write_results("reactivity_driven", out)
  finally:
    sv.close()
  out["summary"] = {
    p: {"reactivity_delta_mean": round(float(np.mean(agg[p])), 5) if agg[p] else None,
        "pre_perturb_sanity_mean": round(float(np.mean(presan[p])), 5) if presan[p] else None,
        "n_clips": len(agg[p])}
    for p in ("freeze", "push")}
  print("\n=== BRAIN-DRIVEN REACTIVITY SUMMARY ===")
  print(json.dumps(out["summary"], indent=2))
  _write_results("reactivity_driven", out)


# --------------------------------------------------------------------------
def reactivity(clips: tuple[str, ...] = INTERVENTION_CLIPS, seed: int = 0,
               brains: tuple[str, ...] = ("smolvla",),
               device: str | None = None, n_infer: int = 20) -> None:
  """Scripted-reactor reactivity probe (freeze/push actor @40%): brain chunk
  change full-vs-vision-blinded over matched post-perturb ticks."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  sv = SmolVLAClient() if "smolvla" in brains else None
  v17b = v17.Brain("state", device) if "v17state" in brains else None
  vv = v17.Vision(device) if "v17state" in brains else None

  out = {"seed": seed, "perturb_frac": 0.4, "push_vel_mps": PUSH_VEL,
         "design": "scripted-reactor probe (mirrors v14-C/v17)",
         "v14_ref": {"freeze": 0.070, "push": 0.187},
         "v15_ref": {"freeze": 0.016, "push": 0.056},
         "v17_ref": {"freeze_vision": 0.001, "push_vision": 0.018},
         "per_brain": {}}
  try:
    for bk in brains:
      agg = {p: [] for p in ("freeze", "push")}
      pre = {p: [] for p in ("freeze", "push")}
      per_clip = []
      for cid in clips:
        ctrl = deploy_rollout(cid, seed, bk, device, smolvla=sv, v17brain=v17b,
                              v17vision=vv, probe=True, perturb="none",
                              n_infer=n_infer)
        row = {"clip": cid, "reactor_survived": ctrl["survived"]}
        for ptype in ("freeze", "push"):
          pert = deploy_rollout(cid, seed, bk, device, smolvla=sv, v17brain=v17b,
                                v17vision=vv, probe=True, perturb=ptype,
                                n_infer=n_infer)
          full_ch = v17._align_probe_change(pert, ctrl, "chunk_full", post=True)
          blind_ch = v17._align_probe_change(pert, ctrl, "chunk_visblind", post=True)
          presan = v17._align_probe_change(pert, ctrl, "chunk_full", post=False)
          delta = (round(full_ch - blind_ch, 5)
                   if full_ch is not None and blind_ch is not None else None)
          row[ptype] = {"vision_delta": delta, "chunk_change_full": full_ch,
                        "chunk_change_visblind": blind_ch, "pre_perturb": presan}
          if delta is not None:
            agg[ptype].append(delta)
          if presan is not None:
            pre[ptype].append(presan)
        per_clip.append(row)
        print(json.dumps(row), flush=True)
      summ = {p: {"vision_delta_mean": round(float(np.mean(agg[p])), 5) if agg[p] else None,
                  "pre_perturb_sanity": round(float(np.mean(pre[p])), 5) if pre[p] else None}
              for p in ("freeze", "push")}
      out["per_brain"][bk] = {"summary": summ, "per_clip": per_clip}
      print(f"\n=== REACTIVITY {bk} ===")
      print(json.dumps(summ, indent=2))
  finally:
    if sv is not None:
      sv.close()
  _write_results("reactivity", out)


# --------------------------------------------------------------------------
def film(clips: tuple[str, ...] = DEPLOY_CLIPS, seeds: tuple[int, ...] = (0,),
         device: str | None = None, k: int = 6) -> None:
  """Scripted | SmolVLA-driven side-by-side per clip (honest survival labels)."""
  import imageio_ffmpeg  # noqa: F401
  from PIL import Image  # noqa: F401
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)
  ranker = v17.RiskRankerV17(device)
  sv = SmolVLAClient()
  manifest = []
  man_path = VIDEO_DIR / "film_manifest.json"
  done_fs = set()
  if man_path.exists():
    manifest = json.loads(man_path.read_text())
    for m in manifest:
      if Path(m["path"]).exists():
        done_fs.add((m["clip"], m["seed"]))
  try:
    for cid in clips:
      for seed in seeds:
        if (cid, seed) in done_fs:
          continue
        scr = deploy_rollout(cid, seed, "scripted", device, record_video=True)
        # Showcase the HEADLINE arm: unranked SmolVLA (stronger than ranked here).
        brn = deploy_rollout(cid, seed, "smolvla", device, smolvla=sv,
                             record_video=True)
        path = _write_sidebyside(cid, seed, scr, brn)
        manifest.append({"clip": cid, "seed": seed,
                         "scripted_survived": scr["survived"],
                         "brain_survived": brn["survived"],
                         "brain_full": brn["full_survive"],
                         "clip_steps": scr["clip_steps"], "path": str(path)})
        print(json.dumps(manifest[-1]), flush=True)
        (VIDEO_DIR / "film_manifest.json").write_text(json.dumps(manifest, indent=2))
  finally:
    sv.close()
  print(f"\nfilm manifest -> {VIDEO_DIR/'film_manifest.json'}")


def _write_sidebyside(clip_id, seed, scr, brn) -> Path:
  import mediapy as media
  sf, bf = scr.get("frames") or [], brn.get("frames") or []
  n = max(len(sf), len(bf))
  surv_s = f"upright {len(sf)}/{scr['clip_steps']}"
  surv_b = ("FULL-STAND" if brn["full_survive"]
            else f"fell @ {brn['survived']}/{brn['clip_steps']}")
  sf = [v17._label(f, "actor=dataset | reactor=SCRIPTED", f"{clip_id} {surv_s}") for f in sf]
  bf = [v17._label(f, "actor=dataset | reactor=SmolVLA", f"{clip_id} {surv_b}") for f in bf]
  sf += [sf[-1]] * (n - len(sf)) if sf else []
  bf += [bf[-1]] * (n - len(bf)) if bf else []
  comb = [np.concatenate([a, b], axis=1) for a, b in zip(sf, bf, strict=False)]
  out = VIDEO_DIR / f"actionreaction_{clip_id}_s{seed}_smolvla.mp4"
  if comb:
    media.write_video(str(out), comb, fps=FPS)
  return out


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict({
    "smoke": smoke, "deploy": deploy, "deploy-one": deploy_one,
    "reactivity-driven": reactivity_driven,
    "reactivity": reactivity, "film": film,
  })
