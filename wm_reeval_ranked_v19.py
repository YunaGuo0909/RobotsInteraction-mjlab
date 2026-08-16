"""v19-C1 re-eval: does the SmolVLA-NATIVE risk head make K=6 ranking help?

3-way survival ablation on the 14 v18-C clips x 2 seeds, all arms sharing the
noise-hardened cerebellum + the SmolVLA brain server:
  unranked   : execute cands[0]                (v18-C baseline 50% / 72% feasible)
  ranked_v17 : K=6, rank by risk_head_v17      (v18-C net-negative 39% / 56%)
  ranked_v19 : K=6, rank by risk_head_v19      (this study; native head)

All three sample K candidates from ONE brain call per tick (seed=None), so the
only difference is which candidate gets injected. Reuses vla_deploy_v18's
deploy_rollout (identical injection + env). Incremental per-row write, skip
existing -> retry-safe against the flaky driver.

  MUJOCO_GL=egl PYTORCH_NO_CUDA_MEMORY_CACHING=1 uv run python \
      wm_reeval_ranked_v19.py --seeds 0 1
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro

import vla_deploy_v17 as v17
import vla_deploy_v18 as v18

V17_CKPT = v18.MUJOCO_ROOT / "models" / "worldmodel" / "risk_head_v17.pt"
V19_CKPT = v18.MUJOCO_ROOT / "models" / "worldmodel" / "risk_head_v19.pt"
OUT = v18.MUJOCO_ROOT / "robot_project" / "results" / "wm_reeval_ranked_v19.json"

FEASIBLE = ("6387", "2663", "3950", "6874", "2016", "6971", "4700")  # scripted>=80%


def _rollout_arm(clip, seed, device, sv, ranker, k):
  r = v18.deploy_rollout(clip, seed, "smolvla", device, smolvla=sv,
                         ranker=ranker, rank_k=k)
  return {"survived": r["survived"], "full": r["full_survive"],
          "steps": r["clip_steps"], "jerr": r["jerr_b_mean_deg"]}


def main(seeds: tuple[int, ...] = (0, 1),
         clips: tuple[str, ...] = v18.DEPLOY_CLIPS,
         device: str | None = None, k: int = 6) -> None:
  from mjlab.utils.torch import configure_torch_backends
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  assert V19_CKPT.exists(), f"missing {V19_CKPT}; run wm_train_risk_v19 first"
  rk17 = v17.RiskRankerV17(device, ckpt=V17_CKPT)
  rk19 = v17.RiskRankerV17(device, ckpt=V19_CKPT)
  print(f"risk heads: v17 AUROC {rk17.auroc:.3f} | v19 AUROC {rk19.auroc:.3f}",
        flush=True)
  sv = v18.SmolVLAClient()

  rows = []
  done = set()
  if OUT.exists():
    rows = json.loads(OUT.read_text()).get("rows", [])
    done = {(r["clip"], r["seed"]) for r in rows}
    print(f"[resume] {len(rows)} rows done", flush=True)
  try:
    for cid in clips:
      for seed in seeds:
        if (cid, seed) in done:
          continue
        un = _rollout_arm(cid, seed, device, sv, None, 1)
        r17 = _rollout_arm(cid, seed, device, sv, rk17, k)
        r19 = _rollout_arm(cid, seed, device, sv, rk19, k)
        row = {"clip": cid, "seed": seed, "clip_steps": un["steps"],
               "unranked_survived": un["survived"], "unranked_full": un["full"],
               "ranked_v17_survived": r17["survived"], "ranked_v17_full": r17["full"],
               "ranked_v19_survived": r19["survived"], "ranked_v19_full": r19["full"]}
        rows.append(row)
        print("ROW " + json.dumps(row), flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"rows": rows}, indent=2))
  finally:
    sv.close()

  def summ(subset):
    rr = [r for r in rows if r["clip"] in subset]
    o = {}
    for arm in ("unranked", "ranked_v17", "ranked_v19"):
      full = [r[f"{arm}_full"] for r in rr]
      surv = [r[f"{arm}_survived"] for r in rr]
      o[arm] = {"full_rate": round(float(np.mean(full)), 3),
                "survived_mean": round(float(np.mean(surv)), 1),
                "survived_median": round(float(np.median(surv)), 1)}
    o["_n"] = len(rr)
    return o

  out = {"rows": rows, "K": k,
         "risk_auroc": {"v17": rk17.auroc, "v19": rk19.auroc},
         "all14": summ(set(clips)), "feasible": summ(set(FEASIBLE))}
  OUT.write_text(json.dumps(out, indent=2))
  print("\n=== v19-C1 3-WAY RANKING TABLE ===")
  print("ALL-14 :", json.dumps(out["all14"]))
  print("FEASIBLE:", json.dumps(out["feasible"]))


if __name__ == "__main__":
  tyro.cli(main)
