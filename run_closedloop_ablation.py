"""A3c: VALID closed-loop dyadic ablation on the mjlab dual-H1 tracker.

3-arm ablation on the TRUE feasible set (scenario_set_mjlab_feasible.json), run
through the SAME driver on Mjlab-Tracking-Flat-Unitree-H1-Dual (multi-clip
model_2999). Agent A tracks the GT actor reference; agent B (the REACTOR) tracks
a reference produced by the CLEAN reactive generator.

Arms:
  open     : agent B ref = generator rolling_horizon plan (open-loop, up-front).
  random   : closed-loop; at each replan trigger sample K candidate reactor
             segments from the CURRENT sim state, splice a RANDOM one.
  ranked   : closed-loop; sample K candidates, score each by a short sim rollout
             (snapshot/restore), splice the SAFEST (survival + upright).

Valid dyadic metrics per episode: ISR (both survive full clip), dyadic fall
(>=1 agent falls), per-agent survival steps, reactor joint-tracking RMSE,
inter-agent min pelvis-xy distance (collision proxy).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg

from closedloop_dual.fk import H1FK, motion_npz_to_qpos
from closedloop_dual.generator import Generator

FALL_Z = 0.5          # collapse threshold (matches re-screen)
FALL_TRIGGER_Z = 0.60  # closed-loop replan trigger (pre-tip)
DT = 0.02              # 50 fps control


def tile_loader(ml, loops, dev):
  """Tile a MotionLoader's frames `loops` times so an episode plays it end-to-end
  without the wrap-around teleport (keeps agent A's GT reference continuous)."""
  if loops <= 1:
    return
  for k in ("joint_pos", "joint_vel", "_body_pos_w", "_body_quat_w",
            "_body_lin_vel_w", "_body_ang_vel_w"):
    v = getattr(ml, k)
    setattr(ml, k, v.repeat((loops,) + (1,) * (v.ndim - 1)))
  ml.body_pos_w = ml._body_pos_w[:, ml._body_indexes]
  ml.body_quat_w = ml._body_quat_w[:, ml._body_indexes]
  ml.body_lin_vel_w = ml._body_lin_vel_w[:, ml._body_indexes]
  ml.body_ang_vel_w = ml._body_ang_vel_w[:, ml._body_indexes]
  ml.time_step_total = ml.joint_pos.shape[0]


def robot_qpos(cmd):
  rp = cmd.robot_body_pos_w[0, 0].detach().cpu().numpy()
  rq = cmd.robot_body_quat_w[0, 0].detach().cpu().numpy()
  jp = cmd.robot_joint_pos[0].detach().cpu().numpy()
  return np.concatenate([rp, rq, jp]).astype(np.float32)


def inject_full(fk, cmd_b, reactor_qpos, dev):
  mot = fk.qpos_to_motion(reactor_qpos)
  ml = cmd_b.motion
  T = mot["joint_pos"].shape[0]
  ml.joint_pos = torch.tensor(mot["joint_pos"], device=dev)
  ml.joint_vel = torch.tensor(mot["joint_vel"], device=dev)
  ml._body_pos_w = torch.tensor(mot["body_pos_w"], device=dev)
  ml._body_quat_w = torch.tensor(mot["body_quat_w"], device=dev)
  ml._body_lin_vel_w = torch.tensor(mot["body_lin_vel_w"], device=dev)
  ml._body_ang_vel_w = torch.tensor(mot["body_ang_vel_w"], device=dev)
  ml.body_pos_w = ml._body_pos_w[:, ml._body_indexes]
  ml.body_quat_w = ml._body_quat_w[:, ml._body_indexes]
  ml.body_lin_vel_w = ml._body_lin_vel_w[:, ml._body_indexes]
  ml.body_ang_vel_w = ml._body_ang_vel_w[:, ml._body_indexes]
  ml.time_step_total = T
  return T


def splice(fk, cmd_b, start, seg_qpos, dev):
  mot = fk.qpos_to_motion(seg_qpos)
  ml = cmd_b.motion
  n = min(seg_qpos.shape[0], ml.time_step_total - start)
  if n <= 0:
    return
  e = start + n
  ml.joint_pos[start:e] = torch.tensor(mot["joint_pos"][:n], device=dev)
  ml.joint_vel[start:e] = torch.tensor(mot["joint_vel"][:n], device=dev)
  ml._body_pos_w[start:e] = torch.tensor(mot["body_pos_w"][:n], device=dev)
  ml._body_quat_w[start:e] = torch.tensor(mot["body_quat_w"][:n], device=dev)
  ml._body_lin_vel_w[start:e] = torch.tensor(mot["body_lin_vel_w"][:n], device=dev)
  ml._body_ang_vel_w[start:e] = torch.tensor(mot["body_ang_vel_w"][:n], device=dev)
  ml.body_pos_w = ml._body_pos_w[:, ml._body_indexes]
  ml.body_quat_w = ml._body_quat_w[:, ml._body_indexes]
  ml.body_lin_vel_w = ml._body_lin_vel_w[:, ml._body_indexes]
  ml.body_ang_vel_w = ml._body_ang_vel_w[:, ml._body_indexes]


def snapshot(env):
  d = env.sim.data
  return (d.qpos.clone(), d.qvel.clone())


def restore(env, snap):
  d = env.sim.data
  d.qpos[:] = snap[0]
  d.qvel[:] = snap[1]
  env.sim.forward()


def build_env(env_cfg, agent_cfg, ckpt, motion_a, motion_b, dev):
  for name, mf in (("motion", motion_a), ("motion_b", motion_b)):
    cmd = env_cfg.commands[name]
    assert isinstance(cmd, MotionCommandCfg)
    cmd.motion_file = mf
    cmd.sampling_mode = "start"
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
  env.sim.use_cuda_graph = False  # eager step so snapshot/restore is exact
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls("Mjlab-Tracking-Flat-Unitree-H1-Dual") or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=dev)
  runner.load(ckpt, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  return env, wrapped, policy


def run_episode(env, wrapped, policy, cmd_a, cmd_b, gen, fk, dev,
                arm, actor_qpos, reactor_plan, clip_len, seed,
                monitor_every=10, K=6, score_horizon=20):
  """One episode. Returns metrics dict. arm in {open, random, ranked}."""
  # inject the open-loop reactor plan as agent B's reference for ALL arms.
  inject_full(fk, cmd_b, reactor_plan, dev)
  # sampling_mode="start" makes env.reset() put both agents at frame 0 against
  # the CURRENT (injected) reference — mirror the verifier (no manual reset_to_frame).
  env.reset()
  obs = wrapped.get_observations()

  max_steps = clip_len
  W = gen.W
  actor_hist, reactor_hist = [], []
  surv_a = surv_b = 0
  a_alive = b_alive = True
  min_sep = 1e9
  track_err = []
  n_replans = 0
  rng = np.random.default_rng(seed)

  for step in range(max_steps):
    za_ref = float(cmd_a.body_pos_w[0, 0, 2]); za_rob = float(cmd_a.robot_body_pos_w[0, 0, 2])
    zb_ref = float(cmd_b.body_pos_w[0, 0, 2]); zb_rob = float(cmd_b.robot_body_pos_w[0, 0, 2])
    pa = cmd_a.robot_body_pos_w[0, 0, :2]; pb = cmd_b.robot_body_pos_w[0, 0, :2]
    min_sep = min(min_sep, float(torch.norm(pa - pb).item()))
    # reactor per-joint mean tracking error (rad) — interpretable as deg/joint
    jt = float(torch.abs(cmd_b.joint_pos[0] - cmd_b.robot_joint_pos[0]).mean().item())
    track_err.append(jt)

    qa = robot_qpos(cmd_a); qb = robot_qpos(cmd_b)
    actor_hist.append(qa); reactor_hist.append(qb)

    if a_alive and za_rob >= FALL_Z and not (za_rob > za_ref + 0.4):
      surv_a = step + 1
    if b_alive and zb_rob >= FALL_Z and not (zb_rob > zb_ref + 0.4):
      surv_b = step + 1
    if za_rob < FALL_Z or za_rob > za_ref + 0.4:
      a_alive = False
    if zb_rob < FALL_Z or zb_rob > zb_ref + 0.4:
      b_alive = False

    # ---- closed-loop monitor + replan (reactor only) ----
    if arm in ("random", "ranked") and b_alive and step >= W \
       and step % monitor_every == 0 and (step + 2) < max_steps:
      # trigger: reactor drifting (drop, low pelvis, or joint-track drift)
      trigger = (zb_rob < FALL_TRIGGER_Z) or (jt > 0.25)
      if trigger:
        n_replans += 1
        cands = gen.sample_candidates(actor_hist, reactor_hist, K,
                                      base_seed=seed * 97 + step)
        if arm == "random":
          pick = cands[int(rng.integers(K))]
        else:
          pick = _rank(env, wrapped, policy, cmd_b, gen, fk, dev, cands,
                       step, score_horizon, zb_ref)
        splice(fk, cmd_b, cmd_b.time_steps[0].item(), pick, dev)

    with torch.no_grad():
      actions = policy(obs)
    obs, _, dones, _ = wrapped.step(actions)
    if bool(dones[0].item()):
      break

  isr = bool(surv_a >= max_steps - 1 and surv_b >= max_steps - 1)
  fell_a = surv_a < max_steps - 1
  fell_b = surv_b < max_steps - 1
  return {
    "arm": arm, "seed": seed, "clip_len": max_steps,
    "surv_a": surv_a, "surv_b": surv_b,
    "isr": isr, "fell_a": fell_a, "fell_b": fell_b,
    "dyadic_fall": fell_a or fell_b,
    "reactor_track_rmse_deg": float(np.degrees(np.mean(track_err))),
    "min_interagent_sep_m": round(min_sep, 3),
    "n_replans": n_replans,
  }


def _rank(env, wrapped, policy, cmd_b, gen, fk, dev, cands, step, H, zb_ref):
  """Score each candidate by a short sim rollout from the CURRENT state; return best."""
  snap = snapshot(env)
  cur_frame = int(cmd_b.time_steps[0].item())
  ml = cmd_b.motion
  # save the reactor reference region we will overwrite
  e = min(cur_frame + max(len(c) for c in cands), ml.time_step_total)
  save = {k: getattr(ml, k)[cur_frame:e].clone() for k in
          ("joint_pos", "joint_vel", "_body_pos_w", "_body_quat_w",
           "_body_lin_vel_w", "_body_ang_vel_w")}
  base_ts = cmd_b.time_steps.clone()
  a_base = env.command_manager.get_term("motion").time_steps.clone()
  scores = []
  obs0 = wrapped.get_observations()
  for c in cands:
    splice(fk, cmd_b, cur_frame, c, dev)
    restore(env, snap)
    cmd_b.time_steps[:] = base_ts
    env.command_manager.get_term("motion").time_steps[:] = a_base
    obs = obs0
    surv = 0; fell = False; zsum = 0.0; nn = 0
    for h in range(H):
      zb = float(cmd_b.robot_body_pos_w[0, 0, 2])
      zsum += zb; nn += 1
      if zb < FALL_Z or zb > zb_ref + 0.4:
        fell = True; break
      surv += 1
      with torch.no_grad():
        act = policy(obs)
      obs, _, dones, _ = wrapped.step(act)
      if bool(dones[0].item()):
        break
    score = (surv / H) + 0.3 * (zsum / max(nn, 1)) - (2.0 if fell else 0.0)
    scores.append(score)
    # restore reference region before trying next candidate
    for k, v in save.items():
      getattr(ml, k)[cur_frame:e] = v
    ml.body_pos_w = ml._body_pos_w[:, ml._body_indexes]
    ml.body_quat_w = ml._body_quat_w[:, ml._body_indexes]
    ml.body_lin_vel_w = ml._body_lin_vel_w[:, ml._body_indexes]
    ml.body_ang_vel_w = ml._body_ang_vel_w[:, ml._body_indexes]
  restore(env, snap)
  cmd_b.time_steps[:] = base_ts
  env.command_manager.get_term("motion").time_steps[:] = a_base
  return cands[int(np.argmax(scores))]


def main(
  checkpoint_file: str,
  feasible_json: str = "../robot_project/dyadic/closedloop/scenario_set_mjlab_feasible.json",
  dual_npz_dir: str = "mjlab_motions/dual_npz",
  out_json: str = "../robot_project/results/mjlab_closedloop_ablation.json",
  arms: str = "open,random,ranked",
  seeds: int = 3,
  K: int = 6,
  score_horizon: int = 20,
  monitor_every: int = 10,
  clips: str = "",   # comma list to subset; empty = all feasible
  loops: int = 1,    # tile the clip N times so the generator gets real runway
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  arms_l = arms.split(",")
  feas = json.loads(Path(feasible_json).read_text())
  clip_list = clips.split(",") if clips else feas["scenarios"]

  gen = Generator(device=device)
  fk = H1FK(output_fps=50.0, device=device)
  agent_cfg = load_rl_cfg("Mjlab-Tracking-Flat-Unitree-H1-Dual")

  episodes = []
  t0 = time.time()
  for ci, clip in enumerate(clip_list):
    ma = f"{dual_npz_dir}/{clip}_a.npz"
    mb = f"{dual_npz_dir}/{clip}_b.npz"
    actor_qpos = motion_npz_to_qpos(ma)
    reactor_seed_qpos = motion_npz_to_qpos(mb)
    if loops > 1:
      actor_qpos = np.tile(actor_qpos, (loops, 1))
      reactor_seed_qpos = np.tile(reactor_seed_qpos, (loops, 1))
    clip_len = actor_qpos.shape[0]
    # open-loop reactor plan (same for all arms): generator conditioned on actor.
    reactor_plan = gen.rolling_horizon(actor_qpos, reactor_seed_qpos, seed=0)
    # rebuild env once per clip (motion files baked at build) and reuse across arms/seeds
    env, wrapped, policy = build_env(load_env_cfg("Mjlab-Tracking-Flat-Unitree-H1-Dual", play=True),
                                     agent_cfg, checkpoint_file, ma, mb, device)
    cmd_a = env.command_manager.get_term("motion")
    cmd_b = env.command_manager.get_term("motion_b")
    tile_loader(cmd_a.motion, loops, device)  # agent A GT plays end-to-end (no wrap)
    for arm in arms_l:
      for s in range(seeds):
        m = run_episode(env, wrapped, policy, cmd_a, cmd_b, gen, fk, device,
                        arm, actor_qpos, reactor_plan, clip_len, seed=s,
                        monitor_every=monitor_every, K=K, score_horizon=score_horizon)
        m["clip"] = clip
        episodes.append(m)
        print(f"[{ci+1}/{len(clip_list)}] {clip:>5} {arm:>7} s{s}: "
              f"ISR={int(m['isr'])} survA={m['surv_a']}/{clip_len} "
              f"survB={m['surv_b']}/{clip_len} fall={int(m['dyadic_fall'])} "
              f"trkB={m['reactor_track_rmse_deg']:.1f}deg replans={m['n_replans']}")
    env.close()

  agg = aggregate(episodes, arms_l, feas["scenarios"])
  out = {
    "checkpoint": checkpoint_file,
    "task_id": "Mjlab-Tracking-Flat-Unitree-H1-Dual",
    "generator": "models/generator/reactive_mdm_clean.pt",
    "n_clips": len(clip_list), "clips": clip_list, "seeds": seeds,
    "K": K, "score_horizon": score_horizon, "monitor_every": monitor_every,
    "arms": arms_l, "aggregate": agg, "episodes": episodes,
    "runtime_min": round((time.time() - t0) / 60, 1),
    "note": ("VALID closed-loop dyadic ablation on the render-verified STANDING "
             "mjlab dual-H1 tracker (multi-clip model_2999). Agent A tracks GT; "
             "agent B (reactor) tracks the CLEAN generator's reference. Supersedes "
             "all prior closed-loop numbers, which ran on the flying/broken tracker."),
  }
  Path(out_json).parent.mkdir(parents=True, exist_ok=True)
  Path(out_json).write_text(json.dumps(out, indent=2))
  print(f"\nwrote {out_json}  ({out['runtime_min']} min)")
  _print_agg(agg, arms_l)


def aggregate(episodes, arms, robust_clips):
  robust = set(["2130", "3370", "6634", "173", "2940", "6592", "5476",
                "6330", "1534", "5111", "5952"])
  out = {}
  for arm in arms:
    e = [x for x in episodes if x["arm"] == arm]
    if not e:
      continue
    def frac(key):
      return round(float(np.mean([x[key] for x in e])), 3)
    def meanv(key):
      return round(float(np.mean([x[key] for x in e])), 2)
    marg = [x for x in e if x["clip"] not in robust]
    out[arm] = {
      "n_episodes": len(e),
      "ISR": frac("isr"),
      "dyadic_fall_rate": frac("dyadic_fall"),
      "actor_fall_rate": frac("fell_a"),
      "reactor_fall_rate": frac("fell_b"),
      "mean_surv_a": meanv("surv_a"),
      "mean_surv_b": meanv("surv_b"),
      "reactor_surv_frac": round(float(np.mean(
        [x["surv_b"] / max(x["clip_len"], 1) for x in e])), 3),
      "reactor_track_rmse_deg": meanv("reactor_track_rmse_deg"),
      "min_interagent_sep_m": meanv("min_interagent_sep_m"),
      "mean_replans": meanv("n_replans"),
      "marginal_ISR": round(float(np.mean([x["isr"] for x in marg])), 3) if marg else None,
      "marginal_reactor_surv_frac": round(float(np.mean(
        [x["surv_b"] / max(x["clip_len"], 1) for x in marg])), 3) if marg else None,
    }
  return out


def _print_agg(agg, arms):
  print("\n" + "=" * 78)
  print("A3c VALID CLOSED-LOOP DYADIC ABLATION (mjlab dual-H1 tracker)")
  print("=" * 78)
  hdr = f"{'metric':<28}" + "".join(f"{a:>14}" for a in arms)
  print(hdr)
  keys = ["ISR", "dyadic_fall_rate", "reactor_fall_rate", "reactor_surv_frac",
          "mean_surv_b", "reactor_track_rmse_deg", "min_interagent_sep_m",
          "mean_replans", "marginal_ISR", "marginal_reactor_surv_frac"]
  for k in keys:
    row = f"{k:<28}"
    for a in arms:
      v = agg[a].get(k)
      row += f"{'' if v is None else v:>14}"
    print(row)


if __name__ == "__main__":
  tyro.cli(main)
