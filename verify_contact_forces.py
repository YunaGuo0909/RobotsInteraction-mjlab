"""Y1 (v10 prep): verify the arm-span-mismatch hypothesis via contact forces.

Hypothesis (user-supplied, PROCESS_RECORD.md "v10 prep"): GMR-retargeted
close-range interaction clips are geometrically too tight for the H1's shorter
arm span than the human source, so MuJoCo's contact solver produces
cross-robot contact-FORCE SPIKES that knock the robots over. This script rolls
the v8 checkpoint (partner-aware, self-collision-enabled dual-H1 tracker) on a
curated clip set (FELL interaction clips + 2 low-interaction SURVIVING
controls) and checks: does a cross-robot normal-force spike precede the
standing-band violation / termination by ~0.1-0.3s?

Rollout mechanics copied from render_dyadic_montage_v7.py::rollout_pair (same
env/runner/policy plumbing), but WITHOUT the OffscreenRenderer -- we don't need
video, and mujoco_warp's Contact struct (env.sim.data.contact, a WarpBridge
over mjwarp.Contact) does not expose a ready per-contact FORCE field (only
dist/pos/frame/efc_address; force lives in the constraint (efc_force) solve
and would need island/efc-address bookkeeping to recover on the warp side).
Instead we take the fallback the task calls out: each step, after the warp
sim advances, sync qpos/qvel for env 0 into an owned CPU mujoco.MjData (same
sync pattern OffscreenRenderer.update uses for rendering) and call
mujoco.mj_forward to recompute host-side contacts + constraint forces, then
read mjData.contact + mujoco.mj_contactForce per contact. This is CPU-only
diagnostic recompute (no video, no viewer), fine for the ~14 short clips here.

Cross-robot geom pairs are found by name prefix: the two H1 entities compile
to "robot/<part>_collision" and "robot_b/<part>_collision" (verified via a
throwaway env inspection: ngeom=105, geoms 0=terrain, 2-53=robot/*,
54-104=robot_b/*). A contact counts as cross-robot iff one geom name starts
with "robot/" and the other with "robot_b/" (self-collision contacts, already
penalized/terminated by the tracker's own self_collisions reward, are
excluded).

Run: MUJOCO_GL=egl uv run python verify_contact_forces.py \
    --checkpoint-file logs/rsl_rl/h1_dual_tracking/2026-07-14_02-07-37/model_15999.pt
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import cast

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
from mjlab.utils.torch import configure_torch_backends

NPZ_DIR = "../mjlab_motions/dual_npz"
FPS = 50

# Fell-in-v8-screen interaction clips (rejected_fell in dyadic_montage_v8's
# montage_summary.json) intersected with the 22 human-gate-APPROVED clips of
# train_set_v7.json -- the geometrically-tight, high-interaction clips the
# hypothesis is about. Computed, not hand-picked (see PROCESS_RECORD.md Y1).
FELL_INTERACTION_CLIPS = [
  "1904", "2012", "2645", "2879", "2990", "3391",
  "4461", "4876", "5003", "5908", "6499", "7260",
]
# Low-interaction clips that SURVIVED the v8 screen (v6_core_trackable,
# dyn_score 0.0, not approved as interactions) -- controls for "does this
# tracker/data combo spike + fall even without close-range contact".
CONTROL_CLIPS = ["1411", "1422"]


def _geom_robot_sets(mj_model: mujoco.MjModel) -> tuple[set[int], set[int]]:
  names = [
    mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
    for i in range(mj_model.ngeom)
  ]
  geoms_a = {i for i, n in enumerate(names) if n.startswith("robot/")}
  geoms_b = {i for i, n in enumerate(names) if n.startswith("robot_b/")}
  return geoms_a, geoms_b


def rollout_and_verify(
  clip_id: str,
  checkpoint_file: str,
  task_id: str,
  device: str,
  extra_steps: int = 2,
  force_thresh_n: float = 100.0,
  spike_ratio: float = 5.0,
  window_s: float = 0.3,
) -> dict:
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  for cmd_name, mf in (
    ("motion", f"{NPZ_DIR}/{clip_id}_a.npz"),
    ("motion_b", f"{NPZ_DIR}/{clip_id}_b.npz"),
  ):
    cmd = env_cfg.commands[cmd_name]
    assert isinstance(cmd, MotionCommandCfg)
    cmd.motion_file = mf
    cmd.sampling_mode = "start"
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
  runner.load(checkpoint_file, map_location=device)
  policy = runner.get_inference_policy(device=device)

  cmd_a = cast(MotionCommand, env.command_manager.get_term("motion"))
  cmd_b = cast(MotionCommand, env.command_manager.get_term("motion_b"))
  clip_steps = int(cmd_a.motion.time_step_total)
  max_steps = clip_steps + extra_steps

  mj_model = env.sim.mj_model
  mj_data = mujoco.MjData(mj_model)
  geoms_a, geoms_b = _geom_robot_sets(mj_model)

  ref_za, rob_za, ref_zb, rob_zb = [], [], [], []
  cross_force: list[float] = []
  cross_pairs: list[list[tuple[str, str, float]]] = []
  geom_name = lambda i: mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, i)  # noqa: E731

  obs = wrapped.get_observations()
  survived = 0
  term_early = False
  result = np.zeros((6, 1))
  for step in range(max_steps):
    with torch.no_grad():
      actions = policy(obs)
    ref_za.append(float(cmd_a.body_pos_w[0, 0, 2].item()))
    rob_za.append(float(cmd_a.robot_body_pos_w[0, 0, 2].item()))
    ref_zb.append(float(cmd_b.body_pos_w[0, 0, 2].item()))
    rob_zb.append(float(cmd_b.robot_body_pos_w[0, 0, 2].item()))

    # Sync warp-side env-0 state -> owned CPU MjData, recompute contacts.
    mj_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
    mj_data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
    mujoco.mj_forward(mj_model, mj_data)

    step_force = 0.0
    step_pairs = []
    for ci in range(mj_data.ncon):
      con = mj_data.contact[ci]
      g1, g2 = int(con.geom[0]), int(con.geom[1])
      cross = (g1 in geoms_a and g2 in geoms_b) or (g1 in geoms_b and g2 in geoms_a)
      if not cross:
        continue
      mujoco.mj_contactForce(mj_model, mj_data, ci, result)
      normal_n = abs(float(result[0, 0]))
      step_force += normal_n
      step_pairs.append((geom_name(g1), geom_name(g2), round(normal_n, 1)))
    cross_force.append(step_force)
    cross_pairs.append(step_pairs)

    obs, _, dones, _ = wrapped.step(actions)
    survived = step + 1
    if bool(dones[0].item()):
      terminated = bool(env.termination_manager.terminated[0].item())
      timeout = bool(env.termination_manager.time_outs[0].item())
      term_early = terminated and not timeout
      break

  z = {
    k: np.asarray(v)
    for k, v in (
      ("ref_a", ref_za), ("rob_a", rob_za), ("ref_b", ref_zb), ("rob_b", rob_zb)
    )
  }
  ok = (
    (z["rob_a"] >= 0.5) & (z["rob_a"] <= z["ref_a"] + 0.4)
    & (z["rob_b"] >= 0.5) & (z["rob_b"] <= z["ref_b"] + 0.4)
  )
  bad = np.nonzero(~ok)[0]
  first_bad = int(bad[0]) if len(bad) else len(ok)
  if term_early:
    first_bad = min(first_bad, survived - 1)
  full_stand = (first_bad >= len(ok)) and not (
    term_early and survived < clip_steps - 1
  )
  fail_step = first_bad if (term_early or not full_stand) else None

  cf = np.asarray(cross_force)
  nonzero = cf[cf > 1e-6]
  median_f = float(np.median(nonzero)) if len(nonzero) else 0.0
  spike_thresh = max(force_thresh_n, spike_ratio * median_f) if median_f > 0 else force_thresh_n
  spike_steps = np.nonzero(cf > spike_thresh)[0]

  spike_before_fail = None
  if fail_step is not None and len(spike_steps):
    win_lo = fail_step - int(window_s * FPS)
    window = spike_steps[(spike_steps <= fail_step) & (spike_steps >= win_lo)]
    if len(window):
      last = int(window[-1])
      spike_before_fail = {
        "step": last,
        "dt_before_fail_s": round((fail_step - last) / FPS, 3),
        "force_n": round(float(cf[last]), 1),
        "pairs": cross_pairs[last],
      }

  peak_step = int(np.argmax(cf)) if len(cf) else None
  verdict = (
    "SPIKE_PRECEDES_FALL" if spike_before_fail else
    "FELL_NO_SPIKE_IN_WINDOW" if fail_step is not None else
    "SPIKE_NO_FALL" if len(spike_steps) else
    "NO_SPIKE_NO_FALL"
  )

  info = {
    "clip": clip_id,
    "clip_steps": clip_steps,
    "clip_s": round(clip_steps / FPS, 2),
    "survived": survived,
    "term_early": term_early,
    "full_stand": bool(full_stand),
    "first_bad_step": first_bad,
    "fail_step": fail_step,
    "fail_s": round(fail_step / FPS, 2) if fail_step is not None else None,
    "cross_force_max_n": round(float(cf.max()) if len(cf) else 0.0, 1),
    "cross_force_median_nonzero_n": round(median_f, 1),
    "cross_force_mean_n": round(float(cf.mean()) if len(cf) else 0.0, 1),
    "spike_thresh_n": round(float(spike_thresh), 1),
    "n_spike_steps": int(len(spike_steps)),
    "peak_step": peak_step,
    "peak_pairs": cross_pairs[peak_step] if peak_step is not None else [],
    "spike_before_fail": spike_before_fail,
    "verdict": verdict,
    "cross_force_timeseries_n": [round(float(x), 1) for x in cf],
  }
  env.close()
  del env, wrapped, runner, policy
  if device.startswith("cuda"):
    torch.cuda.empty_cache()
  return info


def _rollout_oom_resilient(clip_id, checkpoint_file, task_id, device, **kw):
  try:
    return rollout_and_verify(clip_id, checkpoint_file, task_id, device, **kw)
  except torch.cuda.OutOfMemoryError:
    print(f"  [OOM on {device}] retrying {clip_id} on cpu")
    torch.cuda.empty_cache()
    return rollout_and_verify(clip_id, checkpoint_file, task_id, "cpu", **kw)


def main(
  checkpoint_file: str = (
    "logs/rsl_rl/h1_dual_tracking/2026-07-14_02-07-37/model_15999.pt"
  ),
  task_id: str = "Mjlab-Tracking-Flat-Unitree-H1-Dual",
  out_json: str = "../robot_project/results/contact_force_verify.json",
  device: str | None = None,
  force_thresh_n: float = 100.0,
  spike_ratio: float = 5.0,
  window_s: float = 0.3,
):
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  clips = FELL_INTERACTION_CLIPS + CONTROL_CLIPS
  results = {}
  for cid in clips:
    print(f"\n===== verifying {cid} =====")
    info = _rollout_oom_resilient(
      cid, checkpoint_file, task_id, device,
      force_thresh_n=force_thresh_n, spike_ratio=spike_ratio, window_s=window_s,
    )
    ts = info.pop("cross_force_timeseries_n")
    print(json.dumps(info))
    info["cross_force_timeseries_n"] = ts
    results[cid] = info

  n_fell = sum(1 for c in FELL_INTERACTION_CLIPS if results[c]["fail_step"] is not None)
  n_spike_precedes = sum(
    1 for c in FELL_INTERACTION_CLIPS if results[c]["verdict"] == "SPIKE_PRECEDES_FALL"
  )
  summary = {
    "checkpoint": checkpoint_file,
    "task_id": task_id,
    "force_thresh_n": force_thresh_n,
    "spike_ratio": spike_ratio,
    "window_s": window_s,
    "fell_interaction_clips": FELL_INTERACTION_CLIPS,
    "control_clips": CONTROL_CLIPS,
    "n_fell_reproduced": n_fell,
    "n_fell_total": len(FELL_INTERACTION_CLIPS),
    "n_spike_precedes_fall": n_spike_precedes,
    "spike_to_fall_rate": round(n_spike_precedes / max(n_fell, 1), 3),
    "per_clip": results,
  }
  out = Path(out_json)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(summary, indent=1))
  print(f"\nWrote {out}")
  print(
    f"SUMMARY: {n_fell}/{len(FELL_INTERACTION_CLIPS)} fell reproduced; "
    f"{n_spike_precedes}/{n_fell} of those show a spike in the "
    f"{window_s}s window before fail."
  )
  for cid in clips:
    r = results[cid]
    tag = "[FELL-int]" if cid in FELL_INTERACTION_CLIPS else "[control] "
    print(
      f"  {tag} {cid}: verdict={r['verdict']} fail_s={r['fail_s']} "
      f"max_N={r['cross_force_max_n']} spike_before={r['spike_before_fail']}"
    )


if __name__ == "__main__":
  tyro.cli(main)
