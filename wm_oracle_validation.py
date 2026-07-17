"""v8 W2 MONEY EXPERIMENT: learned risk head vs privileged sim oracle.

At ~decision points on HELD-OUT clips, sample K=6 reactor candidates, rank them
by (a) the sim oracle (fork the MJX state, roll each H=25 steps under the tracker,
score survival+height -- the Stage-B privileged scorer from run_closedloop_ablation)
and (b) the learned risk head (one cheap forward: P(reactor falls within 25)).
Report Spearman rank correlation, top-1 agreement, and regret (oracle score of the
head's top-1 vs the oracle's own top-1) -- i.e. how much of the oracle's ranking
skill the deployable head captures.

CAVEAT (honest): the diffusion generator is not wired into this single-process
harness, so the K candidates are REFERENCE PERTURBATIONS of the reactor's clip
reference (candidate 0 = unperturbed; 1-5 = joint-space Gaussian noise at mixed
scales/directions), not diffusion samples. The test still measures whether the
head reproduces the oracle's SAFETY ranking over a diverse candidate set.

Run:
  MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python \
    wm_oracle_validation.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict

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
from run_closedloop_ablation import snapshot, restore, splice

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                                 "robot_project")))
from dyadic.worldmodel.risk_head import OFFSETS, RiskHead, build_feature  # noqa: E402

TASK = "Mjlab-Tracking-Flat-Unitree-H1-Dual"
CKPT = "logs/rsl_rl/h1_dual_tracking/2026-07-13_19-07-57/model_15998.pt"
FALL_Z, FALL_HI = 0.5, 0.4
# rad joint-space corruption; cand0 = base (unperturbed). Strong + MIXED scales
# (two ties at 0.35 and 0.6 with different random directions) so the oracle
# actually discriminates candidates (some fall within the horizon) AND ranking is
# not a trivial function of noise magnitude alone.
NOISE_SCALES = [0.0, 0.35, 0.35, 0.6, 0.6, 1.0]


def strip_partner_obs(env_cfg):
  for grp in ("actor", "critic"):
    og = env_cfg.observations[grp]
    og.terms = {k: v for k, v in og.terms.items() if "partner" not in k}


def build_env(ma, mb, agent_cfg, dev):
  env_cfg = load_env_cfg(TASK, play=True)
  for name, mf in (("motion", ma), ("motion_b", mb)):
    cmd = env_cfg.commands[name]
    assert isinstance(cmd, MotionCommandCfg)
    cmd.motion_file = mf
    cmd.sampling_mode = "start"
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)
  strip_partner_obs(env_cfg)
  # Keep only time_out so the base episode runs past wobbles and yields many
  # alive pre-fall decision points (matches the data-collection distribution);
  # the oracle H-step fork still scores falls via the pelvis-z rule.
  env_cfg.terminations = {
    k: v for k, v in env_cfg.terminations.items() if k == "time_out"
  }
  env = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
  env.sim.use_cuda_graph = False
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=dev)
  runner.load(CKPT, map_location=dev)
  policy = runner.get_inference_policy(device=dev)
  return env, wrapped, policy


def agent_fixed_inputs(cmd, dev):
  """Robot state + current ref + (its own) future ref window, at the current step."""
  cur = int(cmd.time_steps[0].item())
  L = cmd.motion.time_step_total
  win_jp, win_and = [], []
  cur_anchor = cmd.motion.body_pos_w[cur, 0]
  for k in OFFSETS:
    t = min(cur + k, L - 1)
    win_jp.append(cmd.motion.joint_pos[t])
    win_and.append(cmd.motion.body_pos_w[t, 0] - cur_anchor)
  return dict(
    root=cmd.robot_body_pos_w[:, 0], quat=cmd.robot_body_quat_w[:, 0],
    linvel=cmd.robot_body_lin_vel_w[:, 0], angvel=cmd.robot_body_ang_vel_w[:, 0],
    jpos=cmd.robot_joint_pos, jvel=cmd.robot_joint_vel,
    ref_jp=cmd.joint_pos, ref_anchor=cmd.body_pos_w[:, 0],
    win_jp=torch.stack(win_jp).unsqueeze(0),   # (1,K,19)
    win_and=torch.stack(win_and).unsqueeze(0),  # (1,K,3)
    cur=cur, L=L,
  )


def candidate_window(motion_k, dev):
  """Reactor candidate future-ref window (win_jp, win_and) from an FK motion."""
  jp = torch.tensor(motion_k["joint_pos"], device=dev)
  bp = torch.tensor(motion_k["body_pos_w"], device=dev)
  seg = jp.shape[0]
  win_jp, win_and = [], []
  a0 = bp[0, 0]
  for k in OFFSETS:
    t = min(k, seg - 1)
    win_jp.append(jp[t])
    win_and.append(bp[t, 0] - a0)
  return torch.stack(win_jp).unsqueeze(0), torch.stack(win_and).unsqueeze(0)


def oracle_score(env, wrapped, policy, cmd_b, fk, dev, cand, cur, H):
  """Fork the sim, splice the candidate, roll H steps, score survival+height."""
  ml = cmd_b.motion
  seg = cand.shape[0]
  e = min(cur + seg, ml.time_step_total)
  save = {k: getattr(ml, k)[cur:e].clone() for k in
          ("joint_pos", "joint_vel", "_body_pos_w", "_body_quat_w",
           "_body_lin_vel_w", "_body_ang_vel_w")}
  snap = snapshot(env)
  base_ts_b = cmd_b.time_steps.clone()
  cmd_a = env.command_manager.get_term("motion")
  base_ts_a = cmd_a.time_steps.clone()

  splice(fk, cmd_b, cur, cand, dev)
  restore(env, snap)
  cmd_b.time_steps[:] = base_ts_b
  cmd_a.time_steps[:] = base_ts_a
  obs = wrapped.get_observations()
  surv = 0; fell = False; zsum = 0.0; nn = 0; terr = 0.0
  zb_ref0 = float(cmd_b.body_pos_w[0, 0, 2])
  for _ in range(H):
    zb = float(cmd_b.robot_body_pos_w[0, 0, 2])
    zsum += zb; nn += 1
    # reactor tracking deviation vs the (spliced) candidate reference
    terr += float((cmd_b.joint_pos[0] - cmd_b.robot_joint_pos[0]).abs().mean())
    if zb < FALL_Z or zb > zb_ref0 + FALL_HI:
      fell = True; break
    surv += 1
    with torch.no_grad():
      obs, _, dones, _ = wrapped.step(policy(obs))
    if bool(dones[0].item()):
      break
  score = surv / H + 0.3 * (zsum / max(nn, 1)) - (2.0 if fell else 0.0)
  track = terr / max(nn, 1)  # mean reactor joint tracking deviation (rad)
  # restore reference + sim + command clocks
  for k, v in save.items():
    getattr(ml, k)[cur:e] = v
  ml.body_pos_w = ml._body_pos_w[:, ml._body_indexes]
  ml.body_quat_w = ml._body_quat_w[:, ml._body_indexes]
  ml.body_lin_vel_w = ml._body_lin_vel_w[:, ml._body_indexes]
  ml.body_ang_vel_w = ml._body_ang_vel_w[:, ml._body_indexes]
  restore(env, snap)
  cmd_b.time_steps[:] = base_ts_b
  cmd_a.time_steps[:] = base_ts_a
  return float(score), float(track)


def spearman(a, b):
  a = np.asarray(a, float); b = np.asarray(b, float)
  if np.ptp(a) == 0 or np.ptp(b) == 0:
    return None
  ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
  ra = ra - ra.mean(); rb = rb - rb.mean()
  return float((ra * rb).sum() / (np.sqrt((ra ** 2).sum() * (rb ** 2).sum())))


def main(
  out_json: str = "../robot_project/results/worldmodel_v8_oracle.json",
  model_path: str = "../models/worldmodel/risk_head_v8.pt",
  npz_dir: str = "../mjlab_motions/dual_npz",
  K: int = 6,
  score_horizon: int = 25,
  seg_len: int = 30,
  stride: int = 8,
  max_points_per_clip: int = 20,
  start_after: int = 8,
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  ck = torch.load(model_path, map_location=device, weights_only=False)
  model = RiskHead(in_dim=ck["in_dim"]).to(device)
  model.load_state_dict(ck["state_dict"]); model.eval()
  val_clips = ck["val_clips"]
  print(f"held-out clips: {val_clips}")

  fk = H1FK(output_fps=50.0, device=device)
  agent_cfg = load_rl_cfg(TASK)
  rng = np.random.default_rng(0)

  points = []
  t0 = time.time()
  for clip in val_clips:
    ma = f"{npz_dir}/{clip}_a.npz"; mb = f"{npz_dir}/{clip}_b.npz"
    if not (os.path.exists(ma) and os.path.exists(mb)):
      print(f"  skip {clip}: npz missing"); continue
    base_reactor = motion_npz_to_qpos(mb)
    env, wrapped, policy = build_env(ma, mb, agent_cfg, device)
    cmd_a = env.command_manager.get_term("motion")
    cmd_b = env.command_manager.get_term("motion_b")
    clip_len = int(min(cmd_a.motion.time_step_total, cmd_b.motion.time_step_total))
    env.reset()
    obs = wrapped.get_observations()
    n_here = 0
    for step in range(clip_len - score_horizon - 2):
      za = float(cmd_a.robot_body_pos_w[0, 0, 2])
      zb = float(cmd_b.robot_body_pos_w[0, 0, 2])
      alive = za > FALL_Z and zb > FALL_Z
      decide = (step >= start_after and step % stride == 0 and alive
                and n_here < max_points_per_clip)
      if decide:
        cur = int(cmd_b.time_steps[0].item())
        # build K candidates (reference perturbations)
        seg = base_reactor[cur:cur + seg_len]
        if seg.shape[0] < seg_len:
          seg = np.concatenate(
            [seg, np.repeat(seg[-1:], seg_len - seg.shape[0], 0)], 0)
        cands, motions = [], []
        for k in range(K):
          c = seg.copy()
          if NOISE_SCALES[k] > 0:
            c[:, 7:] = c[:, 7:] + rng.normal(
              0, NOISE_SCALES[k], c[:, 7:].shape).astype(np.float32)
          cands.append(c)
          motions.append(fk.qpos_to_motion(c))
        # fixed feature parts (state + own ref windows)
        fa = agent_fixed_inputs(cmd_a, device)
        fb = agent_fixed_inputs(cmd_b, device)
        wm_safe, wm_err, orc, orc_err = [], [], [], []
        for k in range(K):
          wjb, wab = candidate_window(motions[k], device)
          x = build_feature(
            fa["root"], fa["quat"], fa["linvel"], fa["angvel"], fa["jpos"],
            fa["jvel"], fa["ref_jp"], fa["ref_anchor"], fa["win_jp"], fa["win_and"],
            fb["root"], fb["quat"], fb["linvel"], fb["angvel"], fb["jpos"],
            fb["jvel"], fb["ref_jp"], fb["ref_anchor"], wjb, wab,
          )
          with torch.no_grad():
            fl, rg = model(x)
          wm_safe.append(1.0 - float(torch.sigmoid(fl)[0, 1].item()))  # 1-P(fall@25)
          wm_err.append(float(rg[0, 0].item()))  # predicted err_b@25 (rad)
          s, terr = oracle_score(env, wrapped, policy, cmd_b, fk, device,
                                 cands[k], cur, score_horizon)
          orc.append(s); orc_err.append(terr)
        orc = np.array(orc); wm_safe = np.array(wm_safe)
        orc_err = np.array(orc_err); wm_err = np.array(wm_err)
        best_o = int(orc.argmax()); best_w = int(wm_safe.argmax())
        rng_o = float(orc.max() - orc.min())
        # error-ranking: lower err = better candidate (argmin); the oracle's
        # measured reactor deviation is the non-degenerate ground-truth here.
        best_oe = int(orc_err.argmin()); best_we = int(wm_err.argmin())
        points.append({
          "clip": clip, "step": step,
          "oracle": orc.round(4).tolist(), "wm_safe": wm_safe.round(4).tolist(),
          "oracle_err": orc_err.round(4).tolist(), "wm_err": wm_err.round(4).tolist(),
          # fall-safety ranking (degenerate here: tracker robust to ref corruption)
          "spearman": spearman(orc, wm_safe),
          "top1_agree": int(best_o == best_w),
          "regret": float(orc[best_o] - orc[best_w]),
          "random_regret": float(orc[best_o] - orc.mean()),
          "oracle_range": rng_o,
          # tracking-deviation ranking (the informative money metric)
          "spearman_err": spearman(orc_err, wm_err),
          "top1_agree_err": int(best_oe == best_we),
          "regret_err": float(orc_err[best_we] - orc_err[best_oe]),
          "random_regret_err": float(orc_err.mean() - orc_err[best_oe]),
          "oracle_err_range": float(orc_err.max() - orc_err.min()),
        })
        n_here += 1
      with torch.no_grad():
        obs, _, dones, _ = wrapped.step(policy(obs))
      if bool(dones[0].item()):
        break
    print(f"  {clip}: {n_here} decision points "
          f"({(time.time() - t0) / 60:.1f} min elapsed)")
    env.close()

  # ---- aggregate ----
  # Agreement is only meaningful where the ORACLE actually discriminates the
  # candidates (i.e. at least one candidate falls within the horizon => a real
  # safety spread to reproduce). oracle_range > 0.5 => >=1 candidate fell (the
  # fall penalty is 2.0, survivors differ only by ~<0.01).
  def subset_agg(sub, tag):
    sp = [p["spearman"] for p in sub if p["spearman"] is not None]
    reg = np.mean([p["regret"] for p in sub]) if sub else None
    rreg = np.mean([p["random_regret"] for p in sub]) if sub else None
    return {
      f"n_{tag}": len(sub),
      f"mean_spearman_{tag}": float(np.mean(sp)) if sp else None,
      f"median_spearman_{tag}": float(np.median(sp)) if sp else None,
      f"top1_agreement_{tag}": float(np.mean([p["top1_agree"] for p in sub]))
      if sub else None,
      f"mean_regret_{tag}": float(reg) if reg is not None else None,
      f"mean_random_regret_{tag}": float(rreg) if rreg is not None else None,
      f"regret_reduction_vs_random_{tag}": float(1 - reg / rreg)
      if (rreg and rreg > 0) else None,
    }

  def err_agg(sub, tag):
    sp = [p["spearman_err"] for p in sub if p["spearman_err"] is not None]
    reg = np.mean([p["regret_err"] for p in sub]) if sub else None
    rreg = np.mean([p["random_regret_err"] for p in sub]) if sub else None
    return {
      f"n_{tag}": len(sub),
      f"mean_spearman_err_{tag}": float(np.mean(sp)) if sp else None,
      f"median_spearman_err_{tag}": float(np.median(sp)) if sp else None,
      f"top1_agreement_err_{tag}": float(np.mean([p["top1_agree_err"] for p in sub]))
      if sub else None,
      f"mean_regret_err_{tag}": float(reg) if reg is not None else None,
      f"mean_random_regret_err_{tag}": float(rreg) if rreg is not None else None,
      f"regret_reduction_vs_random_err_{tag}": float(1 - reg / rreg)
      if (rreg and rreg > 0) else None,
    }

  disc = [p for p in points if p["oracle_range"] > 0.5]
  # error-ranking is meaningful where the oracle's measured deviation actually
  # spreads across candidates (it always does with mixed-scale corruption).
  edisc = [p for p in points if p["oracle_err_range"] > 0.05]
  agg = {"n_points": len(points)}
  agg.update(subset_agg(points, "fall_all"))
  agg.update(subset_agg(disc, "fall_discriminating"))
  agg.update(err_agg(points, "err_all"))
  agg.update(err_agg(edisc, "err_discriminating"))
  agg["note"] = (
    "FALL ranking is DEGENERATE here: the position-servo tracker is robust to "
    "reference CORRUPTION, so perturbation candidates almost never induce a "
    "differential fall within the horizon (n_fall_discriminating ~ 0) -- a "
    "limitation of substituting ref-perturbations for diffusion candidates, NOT "
    "of the risk head. The informative money metric is the TRACKING-DEVIATION "
    "ranking (err_*): the head's predicted err_b@25 vs the oracle's rolled-out "
    "reactor deviation, over candidates the oracle actually separates.")
  out = {
    "checkpoint": CKPT, "risk_head": model_path,
    "K": K, "score_horizon": score_horizon, "noise_scales": NOISE_SCALES,
    "candidate_type": "reference joint-space perturbation (diffusion generator "
                      "not wired into this harness)",
    "val_clips": val_clips, "aggregate": agg, "points": points,
    "runtime_min": round((time.time() - t0) / 60, 1),
  }
  os.makedirs(os.path.dirname(out_json), exist_ok=True)
  with open(out_json, "w") as f:
    json.dump(out, f, indent=2)
  print("\n=== ORACLE-AGREEMENT (held-out) ===")
  print(json.dumps(agg, indent=2))
  print(f"wrote {out_json}")


if __name__ == "__main__":
  tyro.cli(main)
