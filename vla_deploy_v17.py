"""V17 deploy: actor=GT-scripted, reactor=brain-driven, for BOTH v17 brains.

Branch of ``vla_deploy_v15.py``. Keeps the injection mechanism (overwrite the
reactor's upcoming MotionCommand reference frames with the brain chunk), the
scripted-reactor reactivity probe design, and the CLI shape, so results are
directly comparable to v14-C / v15. What changes:

  * CEREBELLUM = the v16 dual tracker (model_31999.pt), matching the tracker the
    v17 expert data was collected under.
  * BRAIN = a v17 reaction brain (``robot_project/vla/model_v17.py``):
      A  brain_v17_state.pt  : actor proprio window (WIN=10 @10Hz) + ego proprio
                               + SmolVLM2 4-frame vision history + SigLIP caption.
      B  brain_v17_vision.pt : ego proprio + SmolVLM2 vision history + caption
                               (NO actor state -- the pure-vision VLA).
    Both predict a RESIDUAL over the proprio-HOLD baseline, DDIM-20, chunk (16,28).
  * Vision is encoded LIVE by one shared SmolVLM2 tower (matches the frozen
    feature cache the brains were trained on); the SigLIP caption feature is read
    from the training text cache (captions.npz, index 0 = the val convention).

The two condition channels the reactor can react through:
  * VISION: the ego camera sees the actor -> "vision-blinded" = drop_vision.
  * ACTOR STATE (state brain only): the actor proprio window -> "actor-blinded"
    = drop_actor.
So for the reactivity probe we report, per brain, the FULL-vs-vision-blinded
delta (comparable to v14/v15) and, for the state brain, additionally the
actor-blinded and both-blinded deltas.

Run:
  MUJOCO_GL=egl uv run python vla_deploy_v17.py smoke --clip 6971 --brain state
  MUJOCO_GL=egl uv run python vla_deploy_v17.py deploy --seeds 0 1
  MUJOCO_GL=egl uv run python vla_deploy_v17.py intervention
  MUJOCO_GL=egl uv run python vla_deploy_v17.py film
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import cast

import imageio_ffmpeg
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
from mjlab.utils.lab_api.math import combine_frame_transforms, quat_from_matrix
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

_d = tempfile.mkdtemp()
_link = os.path.join(_d, "ffmpeg")
if not os.path.exists(_link):
  os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), _link)
os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
import mediapy as media  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
MUJOCO_ROOT = REPO_ROOT.parent
if str(MUJOCO_ROOT) not in sys.path:
  sys.path.insert(0, str(MUJOCO_ROOT))

from robot_project.vla.dataset_v17 import (  # noqa: E402
  HIST,
  PROPRIO_DIM,
  WIN,
  _ANCHOR_POS,
)
from robot_project.vla.diffusion import Diffusion  # noqa: E402
from robot_project.vla.model_v17 import (  # noqa: E402
  ActorReactionBrain,
  VisionReactionBrain,
)
from robot_project.vla.residual import make_baseline  # noqa: E402
from robot_project.vla.smolvlm_vision import SmolVLMVision  # noqa: E402
from robot_project.dyadic.worldmodel.risk_head import (  # noqa: E402
  OFFSETS,
  RiskHead,
  build_feature,
)
from robot_project.dyadic.worldmodel.risk_head_v17 import (  # noqa: E402
  RiskHeadV17,
  build_feat_v17,
)
from vla_collect import (  # noqa: E402
  BRAIN_SUBSAMPLE,
  CHUNK_LEN,
  IMG_SIZE,
  _make_spec_fn,
  _proprio,
)

NPZ_DIR = MUJOCO_ROOT / "mjlab_motions" / "dual_npz"
BRAIN_CKPT = {
  "state": MUJOCO_ROOT / "models" / "vla" / "brain_v17_state.pt",
  "vision": MUJOCO_ROOT / "models" / "vla" / "brain_v17_vision.pt",
}
CEREBELLUM_CKPT = (
  REPO_ROOT / "logs" / "rsl_rl" / "h1_dual_tracking"
  / "2026-07-21_16-56-55" / "model_31999.pt"
)
CAPTION_CACHE = MUJOCO_ROOT / "mjlab_motions" / "vla_intent_cache_v16" / "captions.npz"
RESULTS_OUT = MUJOCO_ROOT / "robot_project" / "results" / "vla_deploy_v17.json"
VIDEO_DIR = MUJOCO_ROOT / "data" / "videos" / "vla_v17"
TASK_ID = "Mjlab-Tracking-Flat-Unitree-H1-Dual"
FPS = 50
N_JOINTS = 19

# 14 v16-val clips that FULL-STAND under scripted v16 tracking (montage_summary),
# ordered close-interaction first (smallest inter-agent separation).
DEPLOY_CLIPS = (
  "6387", "2663", "3950", "6874", "2876", "2016", "6971",
  "5907", "6589", "3317", "4700", "1025", "7441", "7103",
)
# 6 closest-interaction full-stand clips for the reactivity intervention.
INTERVENTION_CLIPS = ("6387", "2663", "3950", "6874", "2876", "2016")
PUSH_VEL = 2.0  # m/s lateral kick on the actor (matches v14/v15).


# --------------------------------------------------------------------------
def _font(size: int):
  for p in (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
  ):
    if os.path.exists(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


FONT = _font(22)


def _label(frame: np.ndarray, text: str, sub: str = "") -> np.ndarray:
  img = Image.fromarray(frame).convert("RGB")
  d = ImageDraw.Draw(img)
  d.rectangle([0, 0, img.width, 44], fill=(0, 0, 0))
  d.text((8, 4), text, fill=(255, 255, 0), font=FONT)
  if sub:
    d.text((8, 24), sub, fill=(180, 220, 255), font=_font(16))
  return np.asarray(img)


# --------------------------------------------------------------------------
# Shared vision tower + a single-brain head.
# --------------------------------------------------------------------------
class Vision:
  """One frozen SmolVLM2 tower shared by both brains (768-d per ego frame)."""

  def __init__(self, device: str) -> None:
    self.enc = SmolVLMVision(device=device)

  @torch.no_grad()
  def feat(self, img_u8_hwc: np.ndarray) -> np.ndarray:
    return self.enc.encode_image_frozen(img_u8_hwc)[0].numpy().astype(np.float32)


class Brain:
  """A v17 reaction brain head (state or vision) + its diffusion sampler."""

  def __init__(self, kind: str, device: str) -> None:
    ck = torch.load(BRAIN_CKPT[kind], map_location=device, weights_only=False)
    self.kind = ck.get("kind", kind)
    Cls = ActorReactionBrain if self.kind == "state" else VisionReactionBrain
    self.model = Cls().to(device)
    self.model.load_state_dict(ck["ema"])
    self.model.eval()
    self.diff = Diffusion(
      n_steps=int(ck.get("n_steps_ddpm", 100)), device=device,
      mean=ck["chunk_mean"].to(device), std=ck["chunk_std"].to(device),
    )
    self.baseline_mode = ck.get("baseline_mode", "hold")
    self.n_infer_default = int(ck.get("n_infer_default", 20))
    self.device = device

  @torch.no_grad()
  def sample(
    self, ego_prop: torch.Tensor, img_hist: torch.Tensor,
    txt_feat: torch.Tensor, actor_window: torch.Tensor,
    drop_vision: bool = False, drop_actor: bool = False,
    n_infer: int | None = None,
  ) -> np.ndarray:
    """-> chunk (16,28) numpy (denormalized: joints rad, anchor pos m + ori6)."""
    n_infer = n_infer or self.n_infer_default
    cond = self.model.encode(
      ego_prop, img_hist, txt_feat, actor_window=actor_window,
      drop_vision=drop_vision, drop_actor=drop_actor,
    )
    res = self.diff.ddim_sample(self.model, cond, (1, CHUNK_LEN, 28), n_infer=n_infer)
    base = make_baseline(ego_prop, mode=self.baseline_mode, chunk_len=CHUNK_LEN)
    return (res + base)[0].detach().cpu().numpy()


def _caption_feat(clip_id: str, device: str) -> torch.Tensor:
  """SigLIP caption feature (index 0 = val convention). Zeros if absent."""
  if CAPTION_CACHE.exists():
    z = np.load(CAPTION_CACHE)
    if clip_id in z.files:
      return torch.from_numpy(z[clip_id][0].astype(np.float32)).to(device)
  return torch.zeros(768, device=device)


def _hist_pad(buf: list[np.ndarray], k: int) -> np.ndarray:
  """Last k entries of buf, left-padded by repeating the earliest -> (k, D)."""
  sl = buf[-k:]
  while len(sl) < k:
    sl = [sl[0]] + sl
  return np.stack(sl)


# --------------------------------------------------------------------------
# W3c: WM K-candidate ranking (proposal 6.5 Stage A learned risk head).
# --------------------------------------------------------------------------
RISK_CKPT = MUJOCO_ROOT / "models" / "worldmodel" / "risk_head_v8.pt"


def _agent_arrays(cmd: MotionCommand) -> dict:
  """Per-agent risk-feature inputs from a (single-env) MotionCommand -- mirrors
  wm_collect_rollouts.agent_arrays exactly (body-0 = pelvis root)."""
  ts = cmd.time_steps
  total = int(cmd.motion.time_step_total)
  cur_anchor = cmd.motion.body_pos_w[ts, 0]  # (N,3), no env origin (delta only).
  win_jp, win_and = [], []
  for k in OFFSETS:
    fts = torch.clamp(ts + k, max=total - 1)
    win_jp.append(cmd.motion.joint_pos[fts])
    win_and.append(cmd.motion.body_pos_w[fts, 0] - cur_anchor)
  return {
    "root": cmd.robot_body_pos_w[:, 0], "quat": cmd.robot_body_quat_w[:, 0],
    "linvel": cmd.robot_body_lin_vel_w[:, 0], "angvel": cmd.robot_body_ang_vel_w[:, 0],
    "jpos": cmd.robot_joint_pos, "jvel": cmd.robot_joint_vel,
    "ref_jp": cmd.joint_pos, "ref_anchor": cmd.body_pos_w[:, 0],
    "win_jp": torch.stack(win_jp, dim=1), "win_and": torch.stack(win_and, dim=1),
  }


class RiskRanker:
  """Learned risk head: scores a candidate reactor chunk by P(reactor falls@25).

  A candidate only changes the reactor's future joint window at offsets that
  fall inside the 16-frame chunk (5/10/15); offsets 20/25 stay GT -- identical
  to what ``inject_chunk`` leaves in the pelvis-body-0 window, so scoring
  without mutating the env is faithful. Actor (agent A) features are constant."""

  def __init__(self, device: str) -> None:
    ck = torch.load(RISK_CKPT, map_location=device, weights_only=False)
    self.head = RiskHead(in_dim=int(ck["in_dim"])).to(device)
    self.head.load_state_dict(ck["state_dict"])
    self.head.eval()
    self.device = device

  def _feat(self, a: dict, b: dict) -> torch.Tensor:
    return build_feature(
      a["root"], a["quat"], a["linvel"], a["angvel"], a["jpos"], a["jvel"],
      a["ref_jp"], a["ref_anchor"], a["win_jp"], a["win_and"],
      b["root"], b["quat"], b["linvel"], b["angvel"], b["jpos"], b["jvel"],
      b["ref_jp"], b["ref_anchor"], b["win_jp"], b["win_and"])

  @torch.no_grad()
  def score_candidates(
    self, a: dict, b: dict, chunks: list[np.ndarray], err_w: float = 0.1
  ) -> dict:
    """Safety score per candidate (lower=safer). The v8 fall head SATURATES to 0
    on the v17 injected-reference failure mode (trained on the v7b tracker's
    GT-reference falls -> does not transfer), so the graded err_b_25 regressor
    (predicted next-25 tracking error, R2 0.89) is the usable signal. Combined
    score = P(fall@25) + err_w * err_b_25: prefers low fall prob, and in the
    common all-zero-fall case ranks by predicted trackability."""
    base_win = b["win_jp"]
    falls, errs = [], []
    for ch in chunks:
      wj = base_win.clone()
      jt = torch.from_numpy(ch[:, :N_JOINTS].astype(np.float32)).to(self.device)
      for i, k in enumerate(OFFSETS):
        if k <= CHUNK_LEN:
          wj[:, i] = jt[k - 1]
      fall, reg = self.head(self._feat(a, {**b, "win_jp": wj}))
      falls.append(float(torch.sigmoid(fall[0, 1])))     # fall_b_25
      errs.append(float(reg[0, 0]))                       # err_b_25
    falls, errs = np.asarray(falls), np.asarray(errs)
    return {"score": falls + err_w * errs, "fall": falls, "err": errs}

  def rank(self, cmd_a, cmd_b, prop_a, prop_b, cands) -> tuple[int, dict]:
    sc = self.score_candidates(_agent_arrays(cmd_a), _agent_arrays(cmd_b), cands)
    best = int(np.argmin(sc["score"]))
    return best, {"chosen": best, "score_best": round(float(sc["score"][best]), 4),
                  "fall_max": round(float(sc["fall"].max()), 4),
                  "disc_best": round(float(sc["err"][best]), 4),
                  "disc_spread": round(float(sc["err"].max() - sc["err"].min()), 4)}


V17_RISK_CKPT = MUJOCO_ROOT / "models" / "worldmodel" / "risk_head_v17.pt"


class RiskRankerV17:
  """v17-native risk head: ranks candidates by P(reactor falls@25), trained on
  the v16-tracker W1 shards (held-out AUROC 0.87). The full candidate chunk
  (16x19 joints) enters the feature, so it transfers to brain candidates."""

  def __init__(self, device: str, ckpt=V17_RISK_CKPT) -> None:
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    self.head = RiskHeadV17(in_dim=int(ck["in_dim"])).to(device)
    self.head.load_state_dict(ck["state_dict"])
    self.head.eval()
    self.device = device
    self.auroc = float(ck.get("val_auroc", 0.0))

  @torch.no_grad()
  def rank(self, cmd_a, cmd_b, prop_a, prop_b, cands) -> tuple[int, dict]:
    pe = torch.from_numpy(prop_b.astype(np.float32))[None].to(self.device)
    pa = torch.from_numpy(prop_a.astype(np.float32))[None].to(self.device)
    probs = []
    for ch in cands:
      cj = torch.from_numpy(ch[:, :N_JOINTS].astype(np.float32))[None].to(self.device)
      probs.append(float(self.head.fall_prob(build_feat_v17(pe, pa, cj))[0]))
    probs = np.asarray(probs)
    best = int(np.argmin(probs))
    return best, {"chosen": best, "score_best": round(float(probs[best]), 4),
                  "fall_max": round(float(probs.max()), 4),
                  "disc_best": round(float(probs[best]), 4),
                  "disc_spread": round(float(probs.max() - probs.min()), 4)}


def _ori6_to_quat(ori6: torch.Tensor) -> torch.Tensor:
  m = ori6.view(-1, 3, 2)
  c0, c1 = m[:, :, 0], m[:, :, 1]
  b0 = c0 / c0.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  c1 = c1 - (b0 * c1).sum(-1, keepdim=True) * b0
  b1 = c1 / c1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  b2 = torch.cross(b0, b1, dim=-1)
  return quat_from_matrix(torch.stack([b0, b1, b2], dim=-1))


def inject_chunk(cmd_b, chunk, env_origin, device) -> np.ndarray:
  """Overwrite the reactor's upcoming reference frames with the brain chunk
  (identical mechanism to v14/v15)."""
  cur = int(cmd_b.time_steps[0].item())
  total = int(cmd_b.motion.time_step_total)
  ch = torch.from_numpy(chunk).to(device)
  joint_t = ch[:, :N_JOINTS]
  pos_b = ch[:, N_JOINTS : N_JOINTS + 3]
  ori6 = ch[:, N_JOINTS + 3 : N_JOINTS + 9]
  quat_b = _ori6_to_quat(ori6)
  r_pos = cmd_b.robot_anchor_pos_w[0:1].expand(CHUNK_LEN, -1)
  r_quat = cmd_b.robot_anchor_quat_w[0:1].expand(CHUNK_LEN, -1)
  world_pos, world_quat = combine_frame_transforms(r_pos, r_quat, pos_b, quat_b)
  local_pos = world_pos - env_origin[None, :]
  anchor_col = cmd_b.motion_anchor_body_index
  for k in range(1, CHUNK_LEN + 1):
    f = cur + k
    if f >= total:
      break
    cmd_b.motion.joint_pos[f] = joint_t[k - 1]
    cmd_b.motion.body_pos_w[f, anchor_col] = local_pos[k - 1]
    cmd_b.motion.body_quat_w[f, anchor_col] = world_quat[k - 1]
  return joint_t.detach().cpu().numpy()


# --------------------------------------------------------------------------
# Rollout.
# --------------------------------------------------------------------------
def deploy_rollout(
  clip_id: str,
  seed: int,
  brain: Brain | None,
  vision: Vision | None,
  device: str,
  drive_brain: bool,
  blind: bool = False,
  perturb: str = "none",
  perturb_frac: float = 0.4,
  record_video: bool = False,
  n_infer: int | None = None,
  probe_brain: bool = False,
  ranker: "RiskRanker | None" = None,
  rank_k: int = 1,
) -> dict:
  """One reactor rollout. Reactor = motion_b (ego sees actor); actor = motion.

  ``drive_brain``: inject the brain chunk each 10Hz tick (closed-loop drive).
  ``probe_brain``: reactor stays SCRIPTED; brain probed every tick (full +
  vision-blinded [+ actor-blinded for the state brain]) WITHOUT injection --
  the v14-C reactivity-probe design.
  """
  env_cfg = load_env_cfg(TASK_ID, play=True)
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
  use_brain = drive_brain or probe_brain
  if use_brain:
    env_cfg.scene.spec_fn = _make_spec_fn()

  torch.manual_seed(seed)
  np.random.seed(seed)

  agent_cfg = load_rl_cfg(TASK_ID)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(str(CEREBELLUM_CKPT), map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_a = cast(MotionCommand, env.command_manager.get_term("motion"))
  cmd_b = cast(MotionCommand, env.command_manager.get_term("motion_b"))
  clip_steps = int(cmd_b.motion.time_step_total)
  env_origin = env.scene.env_origins[0]
  gt_joint_b = cmd_b.motion.joint_pos.clone()

  txt_feat = (_caption_feat(clip_id, device)[None] if use_brain else None)
  is_state = bool(brain is not None and brain.kind == "state")
  t_p = int(round(perturb_frac * clip_steps)) if perturb != "none" else -1
  actor = env.scene["robot"]

  ego_renderer = None
  if use_brain:
    ego_renderer = OffscreenRenderer(
      model=env.sim.mj_model,
      cfg=ViewerConfig(height=IMG_SIZE, width=IMG_SIZE),
      scene=env.scene, sim_model=env.sim.model,
    )
    ego_renderer.initialize()

  world_renderer = None
  frames: list[np.ndarray] = []
  if record_video:
    mid_a = cmd_a.motion.body_pos_w[:, 0].mean(0)
    mid_b = cmd_b.motion.body_pos_w[:, 0].mean(0)
    sep = float(torch.norm(mid_a[:2] - mid_b[:2]).item())
    midpoint = ((mid_a + mid_b) / 2.0).cpu().numpy()
    world_renderer = OffscreenRenderer(
      model=env.sim.mj_model,
      cfg=ViewerConfig(
        height=480, width=640, origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(float(midpoint[0]), float(midpoint[1]), 0.9),
        distance=max(4.0, 2.2 + sep), elevation=-12.0, azimuth=90,
      ),
      scene=env.scene, sim_model=env.sim.model,
    )
    world_renderer.initialize()

  img_buf: list[np.ndarray] = []
  actor_buf: list[np.ndarray] = []
  jerr_b: list[float] = []
  pelvis_b: list[float] = []
  pelvis_a: list[float] = []
  inter_dist: list[float] = []
  chunk_ticks: list[dict] = []
  probe_ticks: list[dict] = []
  frozen_frame = None

  obs = wrapped.get_observations()
  survived = 0
  for step in range(clip_steps):
    if use_brain and brain is not None and vision is not None \
        and step % BRAIN_SUBSAMPLE == 0:
      assert ego_renderer is not None
      ego_renderer.update(env.sim.data, camera="ego_b")
      img_b = ego_renderer.render()
      prop_b = _proprio(cmd_b)          # ego current (51,)
      prop_a = _proprio(cmd_a)          # actor current (51,)
      img_buf.append(vision.feat(img_b))
      actor_buf.append(prop_a)
      cur = int(cmd_b.time_steps[0].item())
      post = bool(t_p >= 0 and step >= t_p)

      img_hist = _hist_pad(img_buf, HIST)                       # (HIST,768)
      aw = _hist_pad(actor_buf, WIN).astype(np.float32).copy()  # (WIN,51)
      aw[:, _ANCHOR_POS] = aw[:, _ANCHOR_POS] - prop_b[_ANCHOR_POS][None, :]
      ego_t = torch.from_numpy(prop_b.astype(np.float32))[None].to(device)
      img_t = torch.from_numpy(img_hist.astype(np.float32))[None].to(device)
      aw_t = torch.from_numpy(aw)[None].to(device)

      hi = min(cur + CHUNK_LEN, clip_steps)
      gt_block = gt_joint_b[cur + 1 : hi + 1].cpu().numpy()
      ng = gt_block.shape[0]

      def _s(dv=False, da=False):
        return brain.sample(ego_t, img_t, txt_feat, aw_t,
                            drop_vision=dv, drop_actor=da, n_infer=n_infer)

      if probe_brain:
        # SAME call order in control & perturbed runs -> pre-perturb RNG aligns.
        ch_full = _s()
        ch_visblind = _s(dv=True)
        entry = {
          "step": step, "cur_ts": cur, "post_perturb": post,
          "chunk_full": ch_full[:, :N_JOINTS].tolist(),
          "chunk_visblind": ch_visblind[:, :N_JOINTS].tolist(),
        }
        if is_state:
          ch_actorblind = _s(da=True)
          ch_bothblind = _s(dv=True, da=True)
          entry["chunk_actorblind"] = ch_actorblind[:, :N_JOINTS].tolist()
          entry["chunk_bothblind"] = ch_bothblind[:, :N_JOINTS].tolist()
        probe_ticks.append(entry)

      if drive_brain:
        rank_info = None
        if ranker is not None and rank_k > 1:
          cands = [_s(dv=blind) for _ in range(rank_k)]
          best, rank_info = ranker.rank(cmd_a, cmd_b, prop_a, prop_b, cands)
          chunk = cands[best]
        else:
          chunk = _s(dv=blind)
        joint_block = inject_chunk(cmd_b, chunk, env_origin, device)
        div = float(np.abs(joint_block[:ng] - gt_block).mean()) if ng > 0 else 0.0
        entry = {"step": step, "cur_ts": cur, "post_perturb": post,
                 "div_from_scripted_rad": div}
        if rank_info is not None:
          entry["rank"] = rank_info
        chunk_ticks.append(entry)

    with torch.no_grad():
      actions = policy(obs)

    cur_ts = int(cmd_b.time_steps[0].item())
    jerr_b.append(
      float((cmd_b.robot_joint_pos[0] - gt_joint_b[cur_ts]).abs().mean().item()))
    pelvis_b.append(float(cmd_b.robot_anchor_pos_w[0, 2].item()))
    pelvis_a.append(float(cmd_a.robot_anchor_pos_w[0, 2].item()))
    inter_dist.append(float(torch.norm(
      cmd_a.robot_anchor_pos_w[0, :2] - cmd_b.robot_anchor_pos_w[0, :2]).item()))
    if record_video and world_renderer is not None:
      world_renderer.update(env.sim.data)
      frames.append(world_renderer.render())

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
    "clip": clip_id, "seed": seed, "clip_steps": clip_steps,
    "survived": survived, "full_survive": survived >= clip_steps - 1,
    "reactor_fell": bool(min(pelvis_b) < 0.5) if pelvis_b else True,
    "t_perturb": t_p,
    "jerr_b_mean_deg": round(float(ja.mean()), 3) if len(ja) else None,
    "chunk_ticks": chunk_ticks, "probe_ticks": probe_ticks,
    "frames": frames if record_video else None,
  }


# --------------------------------------------------------------------------
def _align_probe_change(pert, ctrl, key, post=True) -> float | None:
  """Mean |chunk(perturbed) - chunk(control)| over matched ticks (by cur_ts)."""
  ctrl_by_ts = {t["cur_ts"]: np.asarray(t[key]) for t in ctrl["probe_ticks"] if key in t}
  diffs = []
  for t in pert["probe_ticks"]:
    if t["post_perturb"] != post or key not in t:
      continue
    c = ctrl_by_ts.get(t["cur_ts"])
    if c is None:
      continue
    diffs.append(float(np.abs(np.asarray(t[key]) - c).mean()))
  return round(float(np.mean(diffs)), 5) if diffs else None


# --------------------------------------------------------------------------
def smoke(clip: str = "6971", seed: int = 0, brain: str = "state",
          device: str | None = None) -> None:
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  vis = Vision(device)
  br = Brain(brain, device)
  out = deploy_rollout(clip, seed, br, vis, device, drive_brain=True, n_infer=20)
  ok = all(np.isfinite(np.asarray(t["div_from_scripted_rad"])).all()
           for t in out["chunk_ticks"])
  print(json.dumps({
    "clip": clip, "brain": brain, "n_brain_ticks": len(out["chunk_ticks"]),
    "survived": out["survived"], "clip_steps": out["clip_steps"],
    "full_survive": out["full_survive"], "finite": ok,
    "jerr_b_mean_deg": out["jerr_b_mean_deg"],
  }, indent=2))
  assert ok and len(out["chunk_ticks"]) > 0
  print("SMOKE OK")


# --------------------------------------------------------------------------
def deploy(seeds: tuple[int, ...] = (0, 1),
           clips: tuple[str, ...] = DEPLOY_CLIPS,
           device: str | None = None, n_infer: int = 20) -> None:
  """3-way deploy table: scripted reactor vs state-brain vs vision-brain."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  vis = Vision(device)
  brains = {"state": Brain("state", device), "vision": Brain("vision", device)}

  rows = []
  for cid in clips:
    for seed in seeds:
      scr = deploy_rollout(cid, seed, None, None, device, drive_brain=False)
      row = {"clip": cid, "seed": seed, "clip_steps": scr["clip_steps"],
             "scripted_survived": scr["survived"],
             "scripted_full": scr["full_survive"],
             "scripted_jerr_deg": scr["jerr_b_mean_deg"]}
      for k, br in brains.items():
        r = deploy_rollout(cid, seed, br, vis, device, drive_brain=True,
                           n_infer=n_infer)
        row[f"{k}_survived"] = r["survived"]
        row[f"{k}_full"] = r["full_survive"]
        row[f"{k}_jerr_deg"] = r["jerr_b_mean_deg"]
      rows.append(row)
      print(json.dumps(row), flush=True)

  def _rate(k):
    return round(float(np.mean([r[k] for r in rows])), 3)

  def _mean(k):
    xs = [r[k] for r in rows if r[k] is not None]
    return round(float(np.mean(xs)), 2) if xs else None

  summary = {
    "n_rollouts": len(rows), "n_infer": n_infer, "clips": list(clips),
    "seeds": list(seeds), "cerebellum": str(CEREBELLUM_CKPT.name),
    "arms": {
      "scripted": {"full_rate": _rate("scripted_full"),
                   "survived_mean": _mean("scripted_survived"),
                   "jerr_deg_mean": _mean("scripted_jerr_deg")},
      "state": {"full_rate": _rate("state_full"),
                "survived_mean": _mean("state_survived"),
                "jerr_deg_mean": _mean("state_jerr_deg")},
      "vision": {"full_rate": _rate("vision_full"),
                 "survived_mean": _mean("vision_survived"),
                 "jerr_deg_mean": _mean("vision_jerr_deg")},
    },
    "rows": rows,
  }
  print("\n=== DEPLOY 3-WAY SUMMARY (v17) ===")
  print(json.dumps(summary["arms"], indent=2))
  _write_results("deploy", summary)


# --------------------------------------------------------------------------
def deploy_ranked(seeds: tuple[int, ...] = (0, 1),
                  clips: tuple[str, ...] = DEPLOY_CLIPS,
                  device: str | None = None, n_infer: int = 20, k: int = 6,
                  head: str = "v17") -> None:
  """W3c: STATE brain, no-ranking vs ranked-of-K (WM risk head), same clips.

  head: 'v17' (native, trained on v16-tracker shards, ranks by P(fall@25)) or
  'v8' (the P5 head; fall saturates -> ranks by its err_b_25 regressor)."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  vis = Vision(device)
  brain = Brain("state", device)
  ranker = RiskRankerV17(device) if head == "v17" else RiskRanker(device)

  rows = []
  for cid in clips:
    for seed in seeds:
      un = deploy_rollout(cid, seed, brain, vis, device, drive_brain=True,
                          n_infer=n_infer)
      rk = deploy_rollout(cid, seed, brain, vis, device, drive_brain=True,
                          n_infer=n_infer, ranker=ranker, rank_k=k)
      rinfo = [t["rank"] for t in rk["chunk_ticks"] if "rank" in t]
      espr = [t["disc_spread"] for t in rinfo]
      fmax = [t["fall_max"] for t in rinfo]
      row = {"clip": cid, "seed": seed, "clip_steps": un["clip_steps"],
             "unranked_survived": un["survived"], "unranked_full": un["full_survive"],
             "ranked_survived": rk["survived"], "ranked_full": rk["full_survive"],
             "delta_steps": rk["survived"] - un["survived"],
             "ranked_jerr_deg": rk["jerr_b_mean_deg"],
             "mean_disc_spread": round(float(np.mean(espr)), 4) if espr else None,
             "max_fall_prob": round(float(np.max(fmax)), 4) if fmax else None}
      rows.append(row)
      print(json.dumps(row), flush=True)

  def _rate(k_):
    return round(float(np.mean([r[k_] for r in rows])), 3)

  def _mean(k_):
    xs = [r[k_] for r in rows if r[k_] is not None]
    return round(float(np.mean(xs)), 2) if xs else None

  wins = sum(1 for r in rows if r["ranked_survived"] > r["unranked_survived"])
  losses = sum(1 for r in rows if r["ranked_survived"] < r["unranked_survived"])
  deltas = [r["delta_steps"] for r in rows]
  summary = {
    "n_rollouts": len(rows), "K": k, "n_infer": n_infer, "head": head,
    "risk_head": (str(V17_RISK_CKPT.name) if head == "v17" else str(RISK_CKPT.name)),
    "clips": list(clips), "seeds": list(seeds),
    "unranked": {"full_rate": _rate("unranked_full"),
                 "survived_mean": _mean("unranked_survived")},
    "ranked": {"full_rate": _rate("ranked_full"),
               "survived_mean": _mean("ranked_survived")},
    "ranked_minus_unranked_steps_mean": round(float(np.mean(deltas)), 2),
    "ranked_minus_unranked_steps_median": round(float(np.median(deltas)), 1),
    "ranked_wins": wins, "ranked_losses": losses, "ties": len(rows) - wins - losses,
    "mean_disc_spread": _mean("mean_disc_spread"),
    "max_fall_prob": _mean("max_fall_prob"), "rows": rows,
  }
  print("\n=== DEPLOY RANKED (W3c) SUMMARY ===")
  print(json.dumps({k_: v for k_, v in summary.items() if k_ != "rows"}, indent=2))
  _write_results(f"deploy_ranked_{head}", summary)


# --------------------------------------------------------------------------
def intervention(clips: tuple[str, ...] = INTERVENTION_CLIPS, seed: int = 0,
                 device: str | None = None, n_infer: int = 20,
                 video_clips: tuple[str, ...] = ("6387", "2663", "3950")) -> None:
  """Perturb actor at 40%; scripted-reactor probe of BOTH brains.

  reactivity_delta = chunk_change(full) - chunk_change(blinded) over matched
  post-perturb ticks. Vision delta (both brains) is comparable to v14/v15;
  actor & both deltas (state brain) isolate its extra reaction channel."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)
  vis = Vision(device)
  brains = {"state": Brain("state", device), "vision": Brain("vision", device)}

  out = {"seed": seed, "perturb_frac": 0.4, "push_vel_mps": PUSH_VEL,
         "design": "scripted-reactor probe (mirrors v14-C)", "per_brain": {}}
  for bk, br in brains.items():
    keys = ["chunk_full", "chunk_visblind"]
    if bk == "state":
      keys += ["chunk_actorblind", "chunk_bothblind"]
    per_clip = []
    agg: dict = {p: {kk: [] for kk in keys} for p in ("freeze", "push")}
    pre_sanity: dict = {p: [] for p in ("freeze", "push")}
    for cid in clips:
      rec = cid in video_clips
      ctrl = deploy_rollout(cid, seed, br, vis, device, drive_brain=False,
                            probe_brain=True, perturb="none", n_infer=n_infer,
                            record_video=rec)
      clip_row = {"clip": cid, "clip_steps": ctrl["clip_steps"],
                  "reactor_survived": ctrl["survived"]}
      for ptype in ("freeze", "push"):
        pert = deploy_rollout(cid, seed, br, vis, device, drive_brain=False,
                              probe_brain=True, perturb=ptype, n_infer=n_infer,
                              record_video=(rec and ptype == "freeze"))
        changes = {kk: _align_probe_change(pert, ctrl, kk) for kk in keys}
        pre = _align_probe_change(pert, ctrl, "chunk_full", post=False)
        row = {"chunk_change": changes,
               "vision_delta": _delta(changes, "chunk_full", "chunk_visblind"),
               "pre_perturb_full": pre,
               "n_post": sum(1 for t in pert["probe_ticks"] if t["post_perturb"])}
        if bk == "state":
          row["actor_delta"] = _delta(changes, "chunk_full", "chunk_actorblind")
          row["both_delta"] = _delta(changes, "chunk_full", "chunk_bothblind")
        clip_row[ptype] = row
        for kk in keys:
          if changes[kk] is not None:
            agg[ptype][kk].append(changes[kk])
        if pre is not None:
          pre_sanity[ptype].append(pre)
        if rec and ptype == "freeze":
          _write_sidebyside(cid, f"{bk}_freeze", ctrl, pert, bk)
      per_clip.append(clip_row)
      print(json.dumps(clip_row), flush=True)

    def _m(v):
      return round(float(np.mean(v)), 5) if v else None

    summ = {}
    for ptype in ("freeze", "push"):
      means = {kk: _m(agg[ptype][kk]) for kk in keys}
      entry = {"chunk_change_mean": means,
               "vision_delta": _delta(means, "chunk_full", "chunk_visblind"),
               "pre_perturb_sanity": _m(pre_sanity[ptype])}
      if bk == "state":
        entry["actor_delta"] = _delta(means, "chunk_full", "chunk_actorblind")
        entry["both_delta"] = _delta(means, "chunk_full", "chunk_bothblind")
      summ[ptype] = entry
    out["per_brain"][bk] = {"summary": summ, "per_clip": per_clip}
    print(f"\n=== INTERVENTION {bk} ===")
    print(json.dumps(summ, indent=2))

  # head-to-head vision-delta table.
  out["head_to_head_vision_delta"] = {
    p: {b: out["per_brain"][b]["summary"][p]["vision_delta"]
        for b in ("state", "vision")} for p in ("freeze", "push")}
  out["v14_ref"] = {"freeze": 0.070, "push": 0.187}
  out["v15_ref"] = {"freeze": 0.016, "push": 0.056}
  print("\n=== HEAD-TO-HEAD VISION DELTA vs v14/v15 ===")
  print(json.dumps({"h2h": out["head_to_head_vision_delta"],
                    "v14": out["v14_ref"], "v15": out["v15_ref"]}, indent=2))
  _write_results("intervention", out)


def _delta(d, a, b):
  if d.get(a) is not None and d.get(b) is not None:
    return round(d[a] - d[b], 5)
  return None


# --------------------------------------------------------------------------
def film(clips: tuple[str, ...] = DEPLOY_CLIPS, seeds: tuple[int, ...] = (0,),
         device: str | None = None, n_infer: int = 20,
         brains_arg: tuple[str, ...] = ("state", "vision")) -> None:
  """Render 'scripted reference | brain-driven reactor' side-by-side per clip."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)
  vis = Vision(device)
  brains = {k: Brain(k, device) for k in brains_arg}

  manifest = []
  for cid in clips:
    for seed in seeds:
      scr = deploy_rollout(cid, seed, None, None, device, drive_brain=False,
                           record_video=True)
      for bk, br in brains.items():
        r = deploy_rollout(cid, seed, br, vis, device, drive_brain=True,
                           n_infer=n_infer, record_video=True)
        path = _write_sidebyside_film(cid, seed, bk, scr, r)
        manifest.append({"clip": cid, "seed": seed, "brain": bk,
                         "scripted_survived": scr["survived"],
                         "brain_survived": r["survived"],
                         "brain_full": r["full_survive"],
                         "clip_steps": scr["clip_steps"], "path": str(path)})
        print(json.dumps(manifest[-1]), flush=True)
  (VIDEO_DIR / "film_manifest.json").write_text(json.dumps(manifest, indent=2))
  print(f"\nfilm manifest -> {VIDEO_DIR/'film_manifest.json'}")


def _write_sidebyside(clip_id, tag, control, perturbed, brain_kind) -> None:
  cf, pf = control.get("frames"), perturbed.get("frames")
  if not cf or not pf:
    return
  n = max(len(cf), len(pf))
  bl = "STATE-brain" if brain_kind == "state" else "VISION-brain"
  cf = [_label(f, f"CONTROL {clip_id}", bl) for f in cf]
  pf = [_label(f, f"PERTURBED {clip_id}", bl) for f in pf]
  cf += [cf[-1]] * (n - len(cf))
  pf += [pf[-1]] * (n - len(pf))
  comb = [np.concatenate([a, b], axis=1) for a, b in zip(cf, pf, strict=False)]
  out = VIDEO_DIR / f"intervention_{clip_id}_{tag}_ctrl_vs_perturbed.mp4"
  media.write_video(str(out), comb, fps=FPS)
  print(f"  video -> {out}")


def _write_sidebyside_film(clip_id, seed, brain_kind, scr, brn) -> Path:
  sf, bf = scr.get("frames") or [], brn.get("frames") or []
  n = max(len(sf), len(bf))
  bl = "STATE-brain" if brain_kind == "state" else "VISION-brain"
  sf = [_label(f, "actor=dataset | reactor=SCRIPTED", clip_id) for f in sf]
  bf = [_label(f, f"actor=dataset | reactor={bl}", clip_id) for f in bf]
  sf += [sf[-1]] * (n - len(sf)) if sf else []
  bf += [bf[-1]] * (n - len(bf)) if bf else []
  comb = [np.concatenate([a, b], axis=1) for a, b in zip(sf, bf, strict=False)]
  out = VIDEO_DIR / f"actionreaction_{clip_id}_s{seed}_{brain_kind}.mp4"
  if comb:
    media.write_video(str(out), comb, fps=FPS)
  return out


def _write_results(section: str, payload: dict) -> None:
  RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
  out = json.loads(RESULTS_OUT.read_text()) if RESULTS_OUT.exists() else {}
  out[section] = _slim(payload)
  RESULTS_OUT.write_text(json.dumps(out, indent=2))
  print(f"wrote {section} -> {RESULTS_OUT}")


def _slim(obj):
  if isinstance(obj, dict):
    return {k: _slim(v) for k, v in obj.items()
            if k not in ("frames", "chunk_ticks", "probe_ticks",
                         "pelvis_a", "pelvis_b", "inter_dist")}
  if isinstance(obj, list):
    return [_slim(v) for v in obj]
  return obj


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict({
    "smoke": smoke, "deploy": deploy, "deploy-ranked": deploy_ranked,
    "intervention": intervention, "film": film,
  })
