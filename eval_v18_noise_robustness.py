"""v18-A noise-robustness eval: OLD v16 tracker vs NEW v18 noise-cerebellum.

Rolls each checkpoint over a fixed set of v16-library clips with SYNTHETIC
reference noise injected at play (0.0 / 0.3 / 0.5 / 0.7 rad, via the same
MultiMotionCommand ref-noise path the trainer uses) and reports per-noise-level
survival (fraction of clip passes completed WITHOUT a fall). Both checkpoints
share the identical obs layout, so both load into the same env.

Survival = a clip pass is counted a fall the first control-step a standing/
tracking termination band (NOT time-out / clip-wrap) fires; otherwise the env is
"survived" once it reaches its clip's final frame.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401  populate registry
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp.multi_commands import (
  MultiMotionCommand,
  MultiMotionCommandCfg,
)

TASK = "Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi-Noise"
DEV = "cuda:0"
NOISE_LEVELS = (0.0, 0.3, 0.5, 0.7)
REPEATS = 8  # noise realizations per clip
N_CLIPS = 10


def build_env(scale: float, num_envs: int) -> ManagerBasedRlEnv:
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = num_envs
  cfg.seed = 0
  # Turn ref-noise ON at play with a FIXED per-episode scale so resamples keep
  # it. scale maps to the joint amplitude cap ref_noise_joint_scale*scale... we
  # want scale to be the *rad amplitude* directly, so set joint scale = scale
  # (root pos/ori kept proportional to the 0.7 baseline).
  for name in ("motion", "motion_b"):
    cmd = cfg.commands[name]
    assert isinstance(cmd, MultiMotionCommandCfg)
    if scale > 0:
      cmd.ref_noise_enabled = True
      cmd.ref_noise_fixed_scale = 1.0
      cmd.ref_noise_joint_scale = scale  # amplitude == requested rad
      cmd.ref_noise_root_pos_scale = 0.05 * (scale / 0.7)
      cmd.ref_noise_root_ori_scale = 0.1 * (scale / 0.7)
    else:
      cmd.ref_noise_enabled = False
  return ManagerBasedRlEnv(cfg=cfg, device=DEV)


def load_policy(env, ckpt: str):
  agent_cfg = load_rl_cfg(TASK)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=DEV)
  runner.load(ckpt, map_location=DEV)
  return wrapped, runner.get_inference_policy(device=DEV)


def pick_clips(cmd: MultiMotionCommand) -> torch.Tensor:
  """10 MODERATE-length clips (~2-5 s) for a clean, completable survival pass.

  Deliberately avoids the longest (up to ~11.5 s) clips: those are hard to
  complete even with a clean reference, so their clean-baseline survival is low
  and would mask the noise-degradation signal. Moderate length matches the
  deploy reactor regime (short chunks) and v16's ~5.5 s median full-stand.
  """
  lengths = cmd.motion.lengths
  lo, hi = 100, 250  # frames @ 50 Hz -> 2-5 s
  band = torch.nonzero((lengths >= lo) & (lengths <= hi), as_tuple=True)[0]
  pool = band if len(band) >= N_CLIPS else torch.argsort(lengths, descending=True)
  # deterministic even spread across the band (sorted by length for variety)
  pool = pool[torch.argsort(lengths[pool])]
  idx = torch.linspace(0, len(pool) - 1, N_CLIPS).long()
  return pool[idx]


def roll(env, policy, scale: float, clip_ids: torch.Tensor) -> dict:
  cmd_a = env.unwrapped.command_manager.get_term("motion")
  cmd_b = env.unwrapped.command_manager.get_term("motion_b")
  num_envs = env.unwrapped.num_envs
  # Assign env i -> clip_ids[i % N_CLIPS] and PIN so no mid-roll clip change.
  assign = clip_ids[torch.arange(num_envs, device=DEV) % N_CLIPS]
  for c in (cmd_a, cmd_b):
    c.pin_clip = True
    c.clip_idx[:] = assign
  env.unwrapped._multi_clip_ids = assign.clone()

  obs, _ = env.reset()
  if scale > 0:
    cmd_a.set_fixed_noise(1.0)
    cmd_b.set_fixed_noise(1.0)
  clip_len = cmd_a.motion.lengths[assign]  # per-env true length
  H = int(clip_len.max().item())

  fell = torch.zeros(num_envs, dtype=torch.bool, device=DEV)
  done = torch.zeros(num_envs, dtype=torch.bool, device=DEV)
  tm = env.unwrapped.termination_manager
  for step in range(H):
    with torch.no_grad():
      act = policy(obs)
    obs, _, dones, _ = env.step(act)
    terminated = tm.terminated
    timeout = tm.time_outs
    fall = terminated & ~timeout
    newly = fall & ~done
    fell |= newly
    done |= newly
    # Completed a full pass upright (reach clip's last frame).
    done |= (step >= (clip_len - 2)) & ~done
    if done.all():
      break

  surv = (~fell).float()
  # Per-clip survival.
  per_clip = {}
  for k in range(N_CLIPS):
    m = (torch.arange(num_envs, device=DEV) % N_CLIPS) == k
    per_clip[int(clip_ids[k].item())] = float(surv[m].mean().item())
  return {"survival": float(surv.mean().item()), "per_clip": per_clip}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--old", required=True, help="old v16 checkpoint .pt")
  ap.add_argument("--new", default=None, help="new v18 checkpoint .pt")
  ap.add_argument("--out", default="v18a_noise_robustness.json")
  args = ap.parse_args()

  num_envs = N_CLIPS * REPEATS
  results = {"repeats": REPEATS, "n_clips": N_CLIPS, "levels": list(NOISE_LEVELS)}
  ckpts = {"old_v16": args.old}
  if args.new:
    ckpts["new_v18"] = args.new

  clip_ids = None
  for tag, ckpt in ckpts.items():
    results[tag] = {}
    for scale in NOISE_LEVELS:
      env = build_env(scale, num_envs)
      cmd_a = env.command_manager.get_term("motion")
      if clip_ids is None:
        clip_ids = pick_clips(cmd_a)
        results["clip_ids"] = [int(c) for c in clip_ids.tolist()]
      wrapped, policy = load_policy(env, ckpt)
      r = roll(wrapped, policy, scale, clip_ids)
      results[tag][f"{scale:.1f}"] = r
      print(f"[{tag}] noise={scale:.1f} rad -> survival={r['survival']:.3f}")
      wrapped.close()

  with open(args.out, "w") as f:
    json.dump(results, f, indent=2)
  print(f"\nsaved {args.out}")
  # Headline table.
  print("\nnoise(rad) | " + " | ".join(f"{s:.1f}" for s in NOISE_LEVELS))
  for tag in ckpts:
    row = " | ".join(
      f"{results[tag][f'{s:.1f}']['survival']:.2f}" for s in NOISE_LEVELS
    )
    print(f"{tag:9s} | {row}")


if __name__ == "__main__":
  main()
