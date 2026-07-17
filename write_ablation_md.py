"""Render robot_project/results/mjlab_closedloop_ablation.md from the .json."""
from __future__ import annotations
import json, sys
from pathlib import Path

def main(json_path: str):
  d = json.loads(Path(json_path).read_text())
  agg = d["aggregate"]; arms = d["arms"]
  md = []
  md.append("# VALID Closed-Loop Dyadic Ablation — mjlab dual-H1 tracker (A3c)\n")
  md.append(d["note"] + "\n")
  md.append(f"- **Tracker**: `{d['task_id']}` @ `{d['checkpoint']}` "
            "(render-verified STANDING multi-clip dual-H1 policy).")
  md.append(f"- **Generator**: `{d['generator']}` (clean reactive-MDM, root-velocity repr).")
  md.append(f"- **Feasible set**: {d['n_clips']} pairs; seeds={d['seeds']}; "
            f"K={d['K']}; score_horizon={d['score_horizon']}; monitor_every={d['monitor_every']}.")
  md.append(f"- Runtime {d['runtime_min']} min.\n")
  md.append("## Aggregate (all feasible pairs)\n")
  keys = [("ISR", "ISR (both survive full clip)"),
          ("dyadic_fall_rate", "Dyadic fall rate (>=1 falls)"),
          ("actor_fall_rate", "Actor fall rate"),
          ("reactor_fall_rate", "Reactor fall rate"),
          ("reactor_surv_frac", "Reactor survival fraction"),
          ("mean_surv_b", "Reactor mean survival steps"),
          ("reactor_track_rmse_deg", "Reactor joint track (deg/joint, mean)"),
          ("min_interagent_sep_m", "Min inter-agent sep (m)"),
          ("mean_replans", "Mean replans / episode"),
          ("marginal_ISR", "ISR (marginal pairs only)"),
          ("marginal_reactor_surv_frac", "Reactor surv frac (marginal only)")]
  md.append("| metric | " + " | ".join(arms) + " |")
  md.append("|" + "---|" * (len(arms) + 1))
  for k, label in keys:
    row = f"| {label} |"
    for a in arms:
      v = agg[a].get(k)
      row += f" {'-' if v is None else v} |"
    md.append(row)
  md.append("")
  # gains
  if "open" in agg and "ranked" in agg:
    o, r = agg["open"], agg["ranked"]
    md.append("## Closed-loop gain (ranked vs open)\n")
    md.append(f"- Reactor survival frac: open {o['reactor_surv_frac']} -> ranked "
              f"{r['reactor_surv_frac']} (delta {round(r['reactor_surv_frac']-o['reactor_surv_frac'],3)}).")
    md.append(f"- Reactor mean survival steps: open {o['mean_surv_b']} -> ranked "
              f"{r['mean_surv_b']} (delta {round(r['mean_surv_b']-o['mean_surv_b'],2)}).")
    md.append(f"- ISR: open {o['ISR']} -> ranked {r['ISR']}.")
    md.append(f"- Dyadic fall rate: open {o['dyadic_fall_rate']} -> ranked {r['dyadic_fall_rate']}.")
  if "random" in agg and "ranked" in agg:
    rr, r = agg["random"], agg["ranked"]
    md.append(f"- Ranking gain@K (ranked vs random) reactor surv frac: "
              f"{round(r['reactor_surv_frac']-rr['reactor_surv_frac'],3)}; "
              f"mean steps {round(r['mean_surv_b']-rr['mean_surv_b'],2)}.")
  md.append("")
  Path(json_path).with_suffix(".md").write_text("\n".join(md))
  print(f"wrote {Path(json_path).with_suffix('.md')}")

if __name__ == "__main__":
  main(sys.argv[1] if len(sys.argv) > 1 else
       "../robot_project/results/mjlab_closedloop_ablation.json")
