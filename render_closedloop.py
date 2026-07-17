"""Render-verify a closed-loop dyadic rollout on the mjlab dual-H1 tracker.

Runs ONE clip pair through the orchestrator for the given arms, rendering an
offscreen frame strip per arm (both agents in view) so we can eyeball that BOTH
H1s stand and that a closed-loop replan actually helps (survival past the point
the open-loop reactor falls). Saves strips + per-arm survival JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

import run_closedloop_ablation as R
from closedloop_dual.fk import H1FK, motion_npz_to_qpos
from closedloop_dual.generator import Generator


def render_arm(env, wrapped, policy, cmd_a, cmd_b, gen, fk, dev, arm,
               actor_qpos, reactor_plan, clip_len, seed, renderer,
               monitor_every, K, score_horizon):
  R.inject_full(fk, cmd_b, reactor_plan, dev)
  env.reset()
  obs = wrapped.get_observations()
  W = gen.W
  frames = []
  actor_hist, reactor_hist = [], []
  surv_a = surv_b = 0
  a_alive = b_alive = True
  n_replans = 0
  rng = np.random.default_rng(seed)
  for step in range(clip_len):
    za_ref = float(cmd_a.body_pos_w[0, 0, 2]); za_rob = float(cmd_a.robot_body_pos_w[0, 0, 2])
    zb_ref = float(cmd_b.body_pos_w[0, 0, 2]); zb_rob = float(cmd_b.robot_body_pos_w[0, 0, 2])
    if a_alive and za_rob >= R.FALL_Z and not (za_rob > za_ref + 0.4):
      surv_a = step + 1
    if b_alive and zb_rob >= R.FALL_Z and not (zb_rob > zb_ref + 0.4):
      surv_b = step + 1
    a_alive = a_alive and (R.FALL_Z <= za_rob <= za_ref + 0.4)
    b_alive = b_alive and (R.FALL_Z <= zb_rob <= zb_ref + 0.4)
    actor_hist.append(R.robot_qpos(cmd_a)); reactor_hist.append(R.robot_qpos(cmd_b))
    renderer.update(env.sim.data)
    frames.append(renderer.render())
    jt = float(torch.abs(cmd_b.joint_pos[0] - cmd_b.robot_joint_pos[0]).mean().item())
    if arm in ("random", "ranked") and b_alive and step >= W \
       and step % monitor_every == 0 and (step + 2) < clip_len:
      if (zb_rob < R.FALL_TRIGGER_Z) or (jt > 0.25):
        n_replans += 1
        cands = gen.sample_candidates(actor_hist, reactor_hist, K, base_seed=seed * 97 + step)
        if arm == "random":
          pick = cands[int(rng.integers(K))]
        else:
          pick = R._rank(env, wrapped, policy, cmd_b, gen, fk, dev, cands, step, score_horizon, zb_ref)
        R.splice(fk, cmd_b, cmd_b.time_steps[0].item(), pick, dev)
    with torch.no_grad():
      actions = policy(obs)
    obs, _, dones, _ = wrapped.step(actions)
    if bool(dones[0].item()):
      break
  return frames, {"arm": arm, "surv_a": surv_a, "surv_b": surv_b,
                  "clip_len": clip_len, "n_replans": n_replans}


def main(
  checkpoint_file: str,
  clip: str,
  out_dir: str,
  dual_npz_dir: str = "mjlab_motions/dual_npz",
  arms: str = "open,ranked",
  seed: int = 0,
  K: int = 6,
  score_horizon: int = 20,
  monitor_every: int = 8,
  n_strip: int = 8,
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
  gen = Generator(device=device)
  fk = H1FK(output_fps=50.0, device=device)
  agent_cfg = load_rl_cfg("Mjlab-Tracking-Flat-Unitree-H1-Dual")
  ma = f"{dual_npz_dir}/{clip}_a.npz"; mb = f"{dual_npz_dir}/{clip}_b.npz"
  actor_qpos = motion_npz_to_qpos(ma); reactor_seed = motion_npz_to_qpos(mb)
  clip_len = actor_qpos.shape[0]
  reactor_plan = gen.rolling_horizon(actor_qpos, reactor_seed, seed=0)
  env, wrapped, policy = R.build_env(load_env_cfg("Mjlab-Tracking-Flat-Unitree-H1-Dual", play=True),
                                     agent_cfg, checkpoint_file, ma, mb, device)
  cmd_a = env.command_manager.get_term("motion"); cmd_b = env.command_manager.get_term("motion_b")
  mid_a = cmd_a.motion.body_pos_w[:, 0].mean(0); mid_b = cmd_b.motion.body_pos_w[:, 0].mean(0)
  sep = float(torch.norm(mid_a[:2] - mid_b[:2]).item())
  midp = ((mid_a + mid_b) / 2.0).cpu().numpy()
  vcfg = ViewerConfig(height=480, width=640, origin_type=ViewerConfig.OriginType.WORLD,
                      lookat=(float(midp[0]), float(midp[1]), 0.9),
                      distance=max(4.0, 2.2 + sep), elevation=-12.0, azimuth=90)
  renderer = OffscreenRenderer(model=env.sim.mj_model, cfg=vcfg, scene=env.scene,
                               sim_model=env.sim.model)
  renderer.initialize()
  results = {}
  import mediapy as media
  for arm in arms.split(","):
    frames, stats = render_arm(env, wrapped, policy, cmd_a, cmd_b, gen, fk, device,
                               arm, actor_qpos, reactor_plan, clip_len, seed, renderer,
                               monitor_every, K, score_horizon)
    idxs = np.linspace(0, len(frames) - 1, min(n_strip, len(frames))).astype(int)
    strip = np.concatenate([frames[i] for i in idxs], axis=1)
    media.write_image(str(out / f"strip_{clip}_{arm}.png"), strip)
    media.write_video(str(out / f"rollout_{clip}_{arm}.mp4"), frames, fps=50)
    results[arm] = stats
    print(f"[{arm}] survA={stats['surv_a']}/{clip_len} survB={stats['surv_b']}/{clip_len} "
          f"replans={stats['n_replans']}  strip: strip_{clip}_{arm}.png")
  (out / f"render_result_{clip}.json").write_text(json.dumps(
    {"clip": clip, "seed": seed, "interagent_sep_m": sep, "arms": results}, indent=2))
  env.close()


if __name__ == "__main__":
  tyro.cli(main)
