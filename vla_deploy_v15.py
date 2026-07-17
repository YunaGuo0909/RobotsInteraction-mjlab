"""V15 deploy: hierarchical VLA deploy with the intent-conditioned RESIDUAL brain.

Branch of ``vla_deploy.py`` (v14). Keeps the CEREBELLUM (v13 dual-tracking PPO),
the injection mechanism, the reactivity-intervention design, and the CLI shape
byte-identical, so results are directly comparable. The only thing that changes
is the BRAIN:

  * v14 Brain: from-scratch ResNet18 vision + hash-BoW language -> cond -> UNet1D
    eps-prediction over the ABSOLUTE (16,28) chunk.
  * v15 Brain: frozen google/siglip-base-patch16-224 image+text towers -> P1
    ``IntentPerceiver.project`` (256-d intent) fused with ego-proprio -> the
    SAME UNet1D architecture, but trained to predict a RESIDUAL against a
    proprio-HOLD baseline (``robot_project/vla/residual.py``). Reconstruction:
    ``chunk = residual + make_baseline(proprio, mode="hold")``.

"Vision-blinded" for v15 = ``model.encode(..., drop_vision=True)``, i.e. the
SigLIP image-feature slot is zeroed before the fusion head (analogous to v14
zeroing its ResNet input) -- caption + proprio still flow through.

Run:
  MUJOCO_GL=egl uv run python vla_deploy_v15.py smoke --clip 104 --seed 0
  MUJOCO_GL=egl uv run python vla_deploy_v15.py baseline --seeds 0 1
  MUJOCO_GL=egl uv run python vla_deploy_v15.py intervention
  MUJOCO_GL=egl uv run python vla_deploy_v15.py intervention-driven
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

# Reuse the collector's ego-camera + proprio definitions (byte-identical to v14
# deploy / P1-P2 training data).
from robot_project.vla.intent import IntentPerceiver  # noqa: E402
from robot_project.vla.diffusion import Diffusion  # noqa: E402
from robot_project.vla.model_v15 import IntentBrain  # noqa: E402
from robot_project.vla.residual import make_baseline  # noqa: E402
from vla_collect import (  # noqa: E402
  BRAIN_SUBSAMPLE,
  CHUNK_LEN,
  IMG_SIZE,
  _make_spec_fn,
  _proprio,
)

NPZ_DIR = MUJOCO_ROOT / "mjlab_motions" / "dual_npz"
BRAIN_CKPT = MUJOCO_ROOT / "models" / "vla" / "brain_v15.pt"
CEREBELLUM_CKPT = (
  REPO_ROOT
  / "logs"
  / "rsl_rl"
  / "h1_dual_tracking"
  / "2026-07-16_11-57-29"
  / "model_23999.pt"
)
CAPTIONS_REAL = MUJOCO_ROOT / "mjlab_motions" / "vla_captions_real.json"
CAPTIONS_PSEUDO = MUJOCO_ROOT / "mjlab_motions" / "vla_captions.json"
RESULTS_OUT = MUJOCO_ROOT / "robot_project" / "results" / "vla_deploy_v15.json"
VIDEO_DIR = MUJOCO_ROOT / "data" / "videos" / "vla_v15"
TASK_ID = "Mjlab-Tracking-Flat-Unitree-H1-Dual"
FPS = 50
N_JOINTS = 19

# SAME 8 held-out val clips as vla_deploy.py (v14-C) BASELINE_CLIPS, for a
# directly-comparable head-to-head.
BASELINE_CLIPS = ("104", "2018", "2663", "2990", "3587", "4244", "4786", "5907")
INTERVENTION_CLIPS = ("6971", "7576", "6376", "6428", "6880", "3390")
PUSH_VEL = 2.0  # m/s lateral (world +y) instantaneous kick on the actor.


def _font(size: int):
  for p in (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
  ):
    if os.path.exists(p):
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


FONT = _font(26)


def _label(frame: np.ndarray, text: str) -> np.ndarray:
  img = Image.fromarray(frame).convert("RGB")
  d = ImageDraw.Draw(img)
  d.rectangle([0, 0, 360, 38], fill=(0, 0, 0))
  d.text((8, 5), text, fill=(255, 255, 0), font=FONT)
  return np.asarray(img)


def _caption_for(clip_id: str) -> str:
  if CAPTIONS_REAL.exists():
    real = json.loads(CAPTIONS_REAL.read_text())
    if clip_id in real:
      v = real[clip_id]
      return v[0] if isinstance(v, list) else v
  if CAPTIONS_PSEUDO.exists():
    ps = json.loads(CAPTIONS_PSEUDO.read_text())
    if clip_id in ps:
      return ps[clip_id]
  return "interact with your partner"


# --------------------------------------------------------------------------
# Brain wrapper (v15: SigLIP intent perceiver + residual UNet1D chunk head).
# --------------------------------------------------------------------------
class Brain:
  """Loads brain_v15 (EMA) + a live SigLIP tower for image/text feats.

  ``model`` holds the trained IntentBrain (head-only perceiver, no backbone --
  matches how it was trained on cached frozen feats). A SEPARATE
  ``IntentPerceiver`` with ``load_backbone=True`` supplies the live
  ``encode_image_frozen`` / ``encode_text_frozen`` calls at deploy time, using
  the exact SAME frozen SigLIP weights + preprocessing as the P1 cache the
  model was trained against.
  """

  def __init__(self, device: str) -> None:
    ck = torch.load(BRAIN_CKPT, map_location=device, weights_only=False)
    self.model = IntentBrain(
      cond_source=ck.get("cond_source", "intent"),
      use_lora=ck.get("use_lora", False),
      intent_dim=ck.get("intent_dim", 256),
      cond_dim=ck.get("cond_dim", 512),
      siglip_device=device,
    ).to(device)
    self.model.load_state_dict(ck["ema"])
    self.model.eval()
    self.diff = Diffusion(
      n_steps=int(ck.get("n_steps_ddpm", 100)),
      device=device,
      mean=ck["chunk_mean"].to(device),
      std=ck["chunk_std"].to(device),
    )
    self.baseline_mode = ck.get("baseline_mode", "hold")
    self.n_infer_default = int(ck.get("n_infer_default", 20))
    self.device = device
    self.perceiver = IntentPerceiver(
      intent_dim=ck.get("intent_dim", 256), device=device, load_backbone=True
    )
    self.perceiver.eval()
    self._txt_cache: dict[str, torch.Tensor] = {}

  def _txt_feat(self, caption: str) -> torch.Tensor:
    if caption not in self._txt_cache:
      self._txt_cache[caption] = self.perceiver.encode_text_frozen(caption).to(
        self.device
      )
    return self._txt_cache[caption]

  @torch.no_grad()
  def sample(
    self,
    img_u8_hwc: np.ndarray,
    proprio: np.ndarray,
    caption: str,
    drop_vision: bool = False,
    n_infer: int | None = None,
  ) -> np.ndarray:
    """-> chunk (16,28) numpy (denormalized: joints rad, anchor pos m + ori6)."""
    n_infer = n_infer or self.n_infer_default
    img_feat = self.perceiver.encode_image_frozen(img_u8_hwc).to(self.device)
    txt_feat = self._txt_feat(caption)
    prop = torch.from_numpy(proprio.astype(np.float32))[None].to(self.device)
    cond = self.model.encode(
      img_feat=img_feat, txt_feat=txt_feat, proprio=prop, drop_vision=drop_vision
    )
    res = self.diff.ddim_sample(self.model, cond, (1, CHUNK_LEN, 28), n_infer=n_infer)
    base = make_baseline(prop, mode=self.baseline_mode, chunk_len=CHUNK_LEN)
    chunk = res + base
    return chunk[0].detach().cpu().numpy()


def _ori6_to_quat(ori6: torch.Tensor) -> torch.Tensor:
  """(N,6) first-two-rotmat-columns (row-major) -> (N,4) wxyz quat."""
  m = ori6.view(-1, 3, 2)
  c0 = m[:, :, 0]
  c1 = m[:, :, 1]
  b0 = c0 / c0.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  c1 = c1 - (b0 * c1).sum(-1, keepdim=True) * b0
  b1 = c1 / c1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  b2 = torch.cross(b0, b1, dim=-1)
  mat = torch.stack([b0, b1, b2], dim=-1)  # columns
  return quat_from_matrix(mat)


def inject_chunk(
  cmd_b: MotionCommand,
  chunk: np.ndarray,
  env_origin: torch.Tensor,
  device: str,
) -> np.ndarray:
  """Overwrite the reactor's upcoming reference frames with the brain chunk.

  Identical mechanism to v14 (see vla_deploy.py docstring): OVERWRITE
  motion.joint_pos / body_pos_w / body_quat_w at the anchor for frames
  cur_ts+1..+16, ego->world via combine_frame_transforms at the reactor's
  CURRENT anchor pose.
  """
  cur = int(cmd_b.time_steps[0].item())
  total = int(cmd_b.motion.time_step_total)
  ch = torch.from_numpy(chunk).to(device)
  joint_t = ch[:, :N_JOINTS]  # (16,19)
  pos_b = ch[:, N_JOINTS : N_JOINTS + 3]  # (16,3) in ego frame
  ori6 = ch[:, N_JOINTS + 3 : N_JOINTS + 9]  # (16,6)
  quat_b = _ori6_to_quat(ori6)  # (16,4)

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
  device: str,
  drive_brain: bool,
  blind: bool = False,
  perturb: str = "none",  # none | freeze | push
  perturb_frac: float = 0.4,
  record_video: bool = False,
  n_infer: int | None = None,
  probe_brain: bool = False,
  log_both_when_driven: bool = False,
) -> dict:
  """One reactor rollout. Reactor = motion_b (ego sees actor); actor = motion.

  ``drive_brain``: inject the brain chunk (closed-loop brain drive).
  ``probe_brain``: reactor stays on its SCRIPTED reference (survives), brain
  run every tick as a PROBE (full + vision-blinded), chunk logged WITHOUT
  injection -- the v14-C reactivity-probe design (reused verbatim here).
  ``log_both_when_driven``: when driving AND not blind, additionally log the
  vision-blinded chunk alongside the injected (full) chunk per tick, in the
  SAME ``chunk_full``/``chunk_blind`` schema as ``probe_ticks`` -- lets the
  BONUS brain-driven reactivity probe reuse ``_align_probe_change``.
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

  caption = _caption_for(clip_id)
  t_p = int(round(perturb_frac * clip_steps)) if perturb != "none" else -1
  actor = env.scene["robot"]

  ego_renderer = None
  if use_brain:
    ego_renderer = OffscreenRenderer(
      model=env.sim.mj_model,
      cfg=ViewerConfig(height=IMG_SIZE, width=IMG_SIZE),
      scene=env.scene,
      sim_model=env.sim.model,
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
        height=480,
        width=640,
        origin_type=ViewerConfig.OriginType.WORLD,
        lookat=(float(midpoint[0]), float(midpoint[1]), 0.9),
        distance=max(4.0, 2.2 + sep),
        elevation=-12.0,
        azimuth=90,
      ),
      scene=env.scene,
      sim_model=env.sim.model,
    )
    world_renderer.initialize()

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
    if use_brain and brain is not None and step % BRAIN_SUBSAMPLE == 0:
      assert ego_renderer is not None
      ego_renderer.update(env.sim.data, camera="ego_b")
      img_b = ego_renderer.render()
      prop_b = _proprio(cmd_b)
      cur = int(cmd_b.time_steps[0].item())
      post = bool(t_p >= 0 and step >= t_p)
      hi = min(cur + CHUNK_LEN, clip_steps)
      gt_block = gt_joint_b[cur + 1 : hi + 1].cpu().numpy()
      ng = gt_block.shape[0]

      if probe_brain:
        ch_full = brain.sample(img_b, prop_b, caption, drop_vision=False, n_infer=n_infer)
        ch_blind = brain.sample(img_b, prop_b, caption, drop_vision=True, n_infer=n_infer)
        vis_contrib = float(
          np.abs(ch_full[:, :N_JOINTS] - ch_blind[:, :N_JOINTS]).mean()
        )
        probe_ticks.append(
          {
            "step": step,
            "cur_ts": cur,
            "post_perturb": post,
            "chunk_full": ch_full[:, :N_JOINTS].tolist(),
            "chunk_blind": ch_blind[:, :N_JOINTS].tolist(),
            "vis_contrib_rad": vis_contrib,
          }
        )

      if drive_brain:
        chunk = brain.sample(img_b, prop_b, caption, drop_vision=blind, n_infer=n_infer)
        joint_block = inject_chunk(cmd_b, chunk, env_origin, device)
        div = float(np.abs(joint_block[:ng] - gt_block).mean()) if ng > 0 else 0.0
        vis_contrib = None
        entry = {
          "step": step,
          "cur_ts": cur,
          "post_perturb": post,
          "joint_chunk": joint_block.tolist(),
          "div_from_scripted_rad": div,
        }
        if not blind:
          chunk_nov = brain.sample(
            img_b, prop_b, caption, drop_vision=True, n_infer=n_infer
          )
          vis_contrib = float(
            np.abs(chunk[:, :N_JOINTS] - chunk_nov[:, :N_JOINTS]).mean()
          )
          if log_both_when_driven:
            entry["chunk_full"] = chunk[:, :N_JOINTS].tolist()
            entry["chunk_blind"] = chunk_nov[:, :N_JOINTS].tolist()
        entry["vis_contrib_rad"] = vis_contrib
        chunk_ticks.append(entry)

    with torch.no_grad():
      actions = policy(obs)

    cur_ts = int(cmd_b.time_steps[0].item())
    jerr_b.append(
      float((cmd_b.robot_joint_pos[0] - gt_joint_b[cur_ts]).abs().mean().item())
    )
    pelvis_b.append(float(cmd_b.robot_anchor_pos_w[0, 2].item()))
    pelvis_a.append(float(cmd_a.robot_anchor_pos_w[0, 2].item()))
    inter_dist.append(
      float(
        torch.norm(
          cmd_a.robot_anchor_pos_w[0, :2] - cmd_b.robot_anchor_pos_w[0, :2]
        ).item()
      )
    )
    if record_video and world_renderer is not None:
      world_renderer.update(env.sim.data)
      frames.append(world_renderer.render())

    obs, _, dones, _ = wrapped.step(actions)
    survived = step + 1

    if perturb == "push" and step == t_p:
      vel = actor.data.root_link_vel_w[0:1].clone()
      vel[0, 1] += PUSH_VEL
      actor.write_root_link_velocity_to_sim(
        vel, env_ids=torch.tensor([0], device=device)
      )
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
  post = [t for t in chunk_ticks if t["post_perturb"]]
  return {
    "clip": clip_id,
    "seed": seed,
    "clip_steps": clip_steps,
    "survived": survived,
    "full_survive": survived >= clip_steps - 1,
    "reactor_fell": bool(min(pelvis_b) < 0.5) if pelvis_b else True,
    "t_perturb": t_p,
    "jerr_b_mean_deg": round(float(ja.mean()), 3) if len(ja) else None,
    "jerr_b_p95_deg": round(float(np.percentile(ja, 95)), 3) if len(ja) else None,
    "div_post_perturb_rad": (
      round(float(np.mean([t["div_from_scripted_rad"] for t in post])), 4)
      if post
      else None
    ),
    "vis_contrib_pre_rad": _mean_probe(chunk_ticks, post=False),
    "vis_contrib_post_rad": _mean_probe(chunk_ticks, post=True),
    "probe_vis_contrib_pre_rad": _mean_probe(probe_ticks, post=False),
    "probe_vis_contrib_post_rad": _mean_probe(probe_ticks, post=True),
    "chunk_ticks": chunk_ticks,
    "probe_ticks": probe_ticks,
    "pelvis_b": pelvis_b,
    "pelvis_a": pelvis_a,
    "inter_dist": inter_dist,
    "frames": frames if record_video else None,
  }


def _mean_probe(ticks: list[dict], post: bool) -> float | None:
  vals = [
    t["vis_contrib_rad"]
    for t in ticks
    if t["post_perturb"] == post and t["vis_contrib_rad"] is not None
  ]
  return round(float(np.mean(vals)), 5) if vals else None


# --------------------------------------------------------------------------
# Sub-command: smoke test.
# --------------------------------------------------------------------------
def smoke(clip: str = "104", seed: int = 0, device: str | None = None) -> None:
  """1-clip sanity: injection runs, chunk finite, loop steps without NaN."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  brain = Brain(device)
  out = deploy_rollout(clip, seed, brain, device, drive_brain=True, n_infer=20)
  ok_finite = all(
    np.isfinite(np.asarray(t["joint_chunk"])).all() for t in out["chunk_ticks"]
  )
  print(
    json.dumps(
      {
        "clip": clip,
        "seed": seed,
        "n_brain_ticks": len(out["chunk_ticks"]),
        "survived": out["survived"],
        "clip_steps": out["clip_steps"],
        "chunk_finite": ok_finite,
        "jerr_b_mean_deg": out["jerr_b_mean_deg"],
      },
      indent=2,
    )
  )
  assert ok_finite, "NaN/inf in injected chunk"
  assert len(out["chunk_ticks"]) > 0, "brain never ticked"
  print("SMOKE OK")


# --------------------------------------------------------------------------
# Sub-command: baseline deploy eval.
# --------------------------------------------------------------------------
def baseline(
  seeds: tuple[int, ...] = (0, 1),
  clips: tuple[str, ...] = BASELINE_CLIPS,
  device: str | None = None,
  n_infer: int = 20,
) -> None:
  """Brain-driven vs scripted-reference reactor: survival + tracking gap."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  brain = Brain(device)

  rows = []
  for cid in clips:
    for seed in seeds:
      scr = deploy_rollout(cid, seed, None, device, drive_brain=False)
      brn = deploy_rollout(cid, seed, brain, device, drive_brain=True, n_infer=n_infer)
      row = {
        "clip": cid,
        "seed": seed,
        "clip_steps": scr["clip_steps"],
        "scripted_survived": scr["survived"],
        "scripted_full": scr["full_survive"],
        "scripted_jerr_deg": scr["jerr_b_mean_deg"],
        "brain_survived": brn["survived"],
        "brain_full": brn["full_survive"],
        "brain_jerr_deg": brn["jerr_b_mean_deg"],
        "survival_gap_steps": brn["survived"] - scr["survived"],
        "jerr_gap_deg": round(brn["jerr_b_mean_deg"] - scr["jerr_b_mean_deg"], 3),
      }
      rows.append(row)
      print(json.dumps(row))

  def _mean(key):
    xs = [r[key] for r in rows if r[key] is not None]
    return round(float(np.mean(xs)), 3) if xs else None

  summary = {
    "n_rollouts": len(rows),
    "n_infer": n_infer,
    "scripted_full_rate": round(np.mean([r["scripted_full"] for r in rows]), 3),
    "brain_full_rate": round(np.mean([r["brain_full"] for r in rows]), 3),
    "scripted_survived_mean": _mean("scripted_survived"),
    "brain_survived_mean": _mean("brain_survived"),
    "scripted_jerr_deg_mean": _mean("scripted_jerr_deg"),
    "brain_jerr_deg_mean": _mean("brain_jerr_deg"),
    "survival_gap_steps_mean": _mean("survival_gap_steps"),
    "jerr_gap_deg_mean": _mean("jerr_gap_deg"),
    "rows": rows,
  }
  print("\n=== BASELINE DEPLOY SUMMARY (v15) ===")
  print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
  _write_results("baseline", summary)


# --------------------------------------------------------------------------
# Sub-command: the reactivity intervention test (scripted-reactor probe,
# mirrors v14-C exactly).
# --------------------------------------------------------------------------
def _align_probe_change(
  pert: dict,
  ctrl: dict,
  key: str,
  ticks_field: str = "probe_ticks",
  post: bool = True,
) -> float | None:
  """Mean |chunk(perturbed) - chunk(control)| over matched ticks (aligned by
  cur_ts). ``key`` = 'chunk_full' | 'chunk_blind'. ``post=False`` -> PRE-
  perturbation ticks (should be ~0: sanity check that the perturbed and
  control rollouts are RNG/proprio-aligned before the perturbation fires)."""
  ctrl_by_ts = {
    t["cur_ts"]: np.asarray(t[key]) for t in ctrl[ticks_field] if key in t
  }
  diffs = []
  for t in pert[ticks_field]:
    if t["post_perturb"] != post or key not in t:
      continue
    c = ctrl_by_ts.get(t["cur_ts"])
    if c is None:
      continue
    diffs.append(float(np.abs(np.asarray(t[key]) - c).mean()))
  return round(float(np.mean(diffs)), 5) if diffs else None


def intervention(
  clips: tuple[str, ...] = INTERVENTION_CLIPS,
  seed: int = 0,
  device: str | None = None,
  n_infer: int = 20,
  video_clips: tuple[str, ...] = ("6971", "6376", "3390"),
) -> None:
  """Perturb the actor at 40%; test whether vision carries reactive info.

  DESIGN (identical to v14-C): the reactor is kept on its SCRIPTED reference
  so it survives the full clip and its ego camera keeps watching the actor;
  the brain is PROBED (full + vision-blinded) every tick. reactivity_delta =
  chunk_change_full - chunk_change_blind. A brain-DRIVEN control run per clip
  is also recorded to quantify the closed-loop survival gap.
  """
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  brain = Brain(device)
  VIDEO_DIR.mkdir(parents=True, exist_ok=True)

  per_clip = []
  agg = {"freeze": {"full": [], "blind": []}, "push": {"full": [], "blind": []}}
  visc = {"freeze": {"pre": [], "post": []}, "push": {"pre": [], "post": []}}
  pre_sanity = {"freeze": [], "push": []}
  drive_surv = []

  for cid in clips:
    rec = cid in video_clips
    probe_ctrl = deploy_rollout(
      cid, seed, brain, device, drive_brain=False, probe_brain=True,
      perturb="none", n_infer=n_infer, record_video=rec,
    )
    probe = {}
    for ptype in ("freeze", "push"):
      probe[ptype] = deploy_rollout(
        cid, seed, brain, device, drive_brain=False, probe_brain=True,
        perturb=ptype, n_infer=n_infer, record_video=(rec and ptype == "freeze"),
      )
    drive_ctrl = deploy_rollout(
      cid, seed, brain, device, drive_brain=True, perturb="none", n_infer=n_infer,
    )
    drive_surv.append(drive_ctrl["survived"])

    clip_row = {
      "clip": cid,
      "clip_steps": probe_ctrl["clip_steps"],
      "probe_reactor_survived": probe_ctrl["survived"],
      "brain_drive_survived": drive_ctrl["survived"],
    }
    for ptype in ("freeze", "push"):
      cc_full = _align_probe_change(probe[ptype], probe_ctrl, "chunk_full")
      cc_blind = _align_probe_change(probe[ptype], probe_ctrl, "chunk_blind")
      rd = (
        round(cc_full - cc_blind, 5)
        if (cc_full is not None and cc_blind is not None)
        else None
      )
      # Sanity: PRE-perturbation, perturbed and control rollouts should be
      # near-identical (same seed/scripted actor before the perturbation
      # fires) -- confirms RNG/proprio alignment (mirrors v14-C ~0.006).
      pre_full = _align_probe_change(probe[ptype], probe_ctrl, "chunk_full", post=False)
      pre_blind = _align_probe_change(
        probe[ptype], probe_ctrl, "chunk_blind", post=False
      )
      clip_row[ptype] = {
        "chunk_change_full_rad": cc_full,
        "chunk_change_blind_rad": cc_blind,
        "reactivity_delta_rad": rd,
        "pre_perturb_change_full_rad": pre_full,
        "pre_perturb_change_blind_rad": pre_blind,
        "vis_contrib_pre_rad": probe[ptype]["probe_vis_contrib_pre_rad"],
        "vis_contrib_post_rad": probe[ptype]["probe_vis_contrib_post_rad"],
        "n_post_ticks": sum(
          1 for t in probe[ptype]["probe_ticks"] if t["post_perturb"]
        ),
      }
      if cc_full is not None:
        agg[ptype]["full"].append(cc_full)
      if cc_blind is not None:
        agg[ptype]["blind"].append(cc_blind)
      if pre_full is not None:
        pre_sanity[ptype].append(pre_full)
      if probe[ptype]["probe_vis_contrib_pre_rad"] is not None:
        visc[ptype]["pre"].append(probe[ptype]["probe_vis_contrib_pre_rad"])
      if probe[ptype]["probe_vis_contrib_post_rad"] is not None:
        visc[ptype]["post"].append(probe[ptype]["probe_vis_contrib_post_rad"])
    per_clip.append(clip_row)
    print(json.dumps(clip_row, indent=2))

    if rec:
      _write_sidebyside(cid, "freeze", probe_ctrl, probe["freeze"])

  def _mm(d):
    return {
      k: {
        "full": round(float(np.mean(v["full"])), 5) if v["full"] else None,
        "blind": round(float(np.mean(v["blind"])), 5) if v["blind"] else None,
        "delta": (
          round(float(np.mean(v["full"])) - float(np.mean(v["blind"])), 5)
          if v["full"] and v["blind"]
          else None
        ),
      }
      for k, v in d.items()
    }

  summary = {
    "seed": seed,
    "perturb_frac": 0.4,
    "push_vel_mps": PUSH_VEL,
    "design": "scripted-reactor probe (mirrors v14-C exactly)",
    "clips": list(clips),
    "chunk_change_mean_rad": _mm(agg),
    "pre_perturb_sanity_rad": {
      k: round(float(np.mean(v)), 5) if v else None for k, v in pre_sanity.items()
    },
    "vis_contrib_pre_post_rad": {
      k: {
        "pre": round(float(np.mean(v["pre"])), 5) if v["pre"] else None,
        "post": round(float(np.mean(v["post"])), 5) if v["post"] else None,
      }
      for k, v in visc.items()
    },
    "brain_drive_survived_mean": round(float(np.mean(drive_surv)), 1),
    "per_clip": per_clip,
  }
  print("\n=== INTERVENTION SUMMARY (v15, scripted-reactor probe) ===")
  print(
    json.dumps({k: v for k, v in summary.items() if k not in ("per_clip",)}, indent=2)
  )
  _write_results("intervention", summary)


# --------------------------------------------------------------------------
# BONUS sub-command: reactivity intervention with the reactor BRAIN-DRIVEN.
# Only meaningful if v15 survives long enough post-40%-perturb; a stronger
# test than v14-C could run (its brain-driven reactor died pre-perturb).
# --------------------------------------------------------------------------
def intervention_driven(
  clips: tuple[str, ...] = INTERVENTION_CLIPS,
  seed: int = 0,
  device: str | None = None,
  n_infer: int = 20,
) -> None:
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  brain = Brain(device)

  per_clip = []
  agg = {"freeze": {"full": [], "blind": []}, "push": {"full": [], "blind": []}}

  for cid in clips:
    ctrl = deploy_rollout(
      cid, seed, brain, device, drive_brain=True, perturb="none",
      n_infer=n_infer, log_both_when_driven=True,
    )
    row = {"clip": cid, "clip_steps": ctrl["clip_steps"], "ctrl_survived": ctrl["survived"]}
    for ptype in ("freeze", "push"):
      pert = deploy_rollout(
        cid, seed, brain, device, drive_brain=True, perturb=ptype,
        n_infer=n_infer, log_both_when_driven=True,
      )
      n_post_pre_fall = sum(
        1 for t in pert["chunk_ticks"]
        if t["post_perturb"] and "chunk_full" in t
      )
      cc_full = _align_probe_change(pert, ctrl, "chunk_full", ticks_field="chunk_ticks")
      cc_blind = _align_probe_change(pert, ctrl, "chunk_blind", ticks_field="chunk_ticks")
      rd = (
        round(cc_full - cc_blind, 5)
        if (cc_full is not None and cc_blind is not None)
        else None
      )
      row[ptype] = {
        "pert_survived": pert["survived"],
        "n_post_perturb_ticks_reached": n_post_pre_fall,
        "chunk_change_full_rad": cc_full,
        "chunk_change_blind_rad": cc_blind,
        "reactivity_delta_rad": rd,
      }
      if cc_full is not None:
        agg[ptype]["full"].append(cc_full)
      if cc_blind is not None:
        agg[ptype]["blind"].append(cc_blind)
    per_clip.append(row)
    print(json.dumps(row, indent=2))

  def _mm(d):
    return {
      k: {
        "full": round(float(np.mean(v["full"])), 5) if v["full"] else None,
        "blind": round(float(np.mean(v["blind"])), 5) if v["blind"] else None,
        "delta": (
          round(float(np.mean(v["full"])) - float(np.mean(v["blind"])), 5)
          if v["full"] and v["blind"]
          else None
        ),
        "n_clips_with_signal": len(v["full"]),
      }
      for k, v in d.items()
    }

  summary = {
    "seed": seed,
    "design": "BONUS: reactor BRAIN-DRIVEN (not scripted) -- v14-C could not run this",
    "chunk_change_mean_rad": _mm(agg),
    "per_clip": per_clip,
  }
  print("\n=== INTERVENTION SUMMARY (v15, BRAIN-DRIVEN reactor, BONUS) ===")
  print(json.dumps(summary, indent=2))
  _write_results("intervention_driven", summary)


def _write_sidebyside(clip_id: str, ptype: str, control: dict, perturbed: dict) -> None:
  cf, pf = control.get("frames"), perturbed.get("frames")
  if not cf or not pf:
    return
  n = max(len(cf), len(pf))
  cf = [_label(f, f"CONTROL {clip_id}") for f in cf]
  pf = [_label(f, f"{ptype.upper()} {clip_id}") for f in pf]
  cf += [cf[-1]] * (n - len(cf))
  pf += [pf[-1]] * (n - len(pf))
  combined = [np.concatenate([a, b], axis=1) for a, b in zip(cf, pf, strict=False)]
  out = VIDEO_DIR / f"intervention_{clip_id}_{ptype}_ctrl_vs_perturbed.mp4"
  media.write_video(str(out), combined, fps=FPS)
  print(f"  video -> {out}")


def _write_results(section: str, payload: dict) -> None:
  RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
  out = {}
  if RESULTS_OUT.exists():
    out = json.loads(RESULTS_OUT.read_text())
  payload = _slim(payload)
  out[section] = payload
  RESULTS_OUT.write_text(json.dumps(out, indent=2))
  print(f"wrote {section} -> {RESULTS_OUT}")


def _slim(obj):
  if isinstance(obj, dict):
    return {
      k: _slim(v)
      for k, v in obj.items()
      if k
      not in (
        "frames",
        "chunk_ticks",
        "probe_ticks",
        "pelvis_a",
        "pelvis_b",
        "inter_dist",
      )
    }
  if isinstance(obj, list):
    return [_slim(v) for v in obj]
  return obj


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict(
    {
      "smoke": smoke,
      "baseline": baseline,
      "intervention": intervention,
      "intervention-driven": intervention_driven,
    }
  )
