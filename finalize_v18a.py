"""Autonomous v18-A finalizer.

Waits for the v18-A training run to reach model_31999.pt, then runs the
old-vs-new noise-robustness eval and appends a '## v18-A results' section to
PROCESS_RECORD.md. Designed to run detached so the phase self-completes.
"""

import json
import subprocess
import time
from pathlib import Path

REPO = Path("/home/gnotuyoug/Desktop/MUJOCO/mjlab")
MUJOCO = REPO.parent
RUN = REPO / "logs/rsl_rl/h1_dual_tracking_noise/2026-07-29_15-37-33_v18a_noise"
OLD = REPO / "logs/rsl_rl/h1_dual_tracking/2026-07-21_16-56-55/model_31999.pt"
NEW = RUN / "model_31999.pt"
OUT = REPO / "v18a_noise_robustness.json"
CURVE = Path(
    "/tmp/claude-1000/-home-gnotuyoug-Desktop-MUJOCO/"
    "b500b9e5-3c5f-4d31-8e18-561f05c0b8da/scratchpad/survival_curve.txt"
)
RECORD = MUJOCO / "PROCESS_RECORD.md"
STAMP = REPO / "v18a_finalize.log"


def log(msg: str) -> None:
    with open(STAMP, "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def main() -> None:
    log("finalizer started; waiting for model_31999.pt")
    while not NEW.exists():
        time.sleep(120)
    log("model_31999.pt present; running eval")
    # Run eval (old + new) on the same 10 clips / noise grid.
    subprocess.run(
        [
            "uv", "run", "python", "eval_v18_noise_robustness.py",
            "--old", str(OLD), "--new", str(NEW), "--out", str(OUT),
        ],
        cwd=str(REPO), check=True,
    )
    o = json.loads(OUT.read_text())
    levels = ["0.0", "0.3", "0.5", "0.7"]

    def row(tag: str) -> str:
        return " ".join(f"{o[tag][lv]['survival']:.2f}" for lv in levels)

    old_row, new_row = row("old_v16"), row("new_v18")
    # Honest, data-driven verdict from the mean delta at the high-noise levels.
    d = [o["new_v18"][lv]["survival"] - o["old_v16"][lv]["survival"] for lv in ["0.5", "0.7"]]
    hi = sum(d) / len(d)
    if hi > 0.10:
        verdict = (
            f"POSITIVE: new cerebellum holds survival markedly better at 0.5-0.7 rad "
            f"(mean +{hi:.2f} vs old) = the robustness deliverable. "
        )
    elif hi > 0.03:
        verdict = f"MODEST POSITIVE: new tracker +{hi:.2f} mean survival at 0.5-0.7 rad. "
    elif hi > -0.03:
        verdict = f"HONEST NEUTRAL: new tracker ~= old under noise (delta {hi:+.2f}). "
    else:
        verdict = f"HONEST NEGATIVE: new tracker WORSE under noise (delta {hi:+.2f}). "
    # Training-curve summary (last few survival lines).
    curve = ""
    if CURVE.exists():
        lines = [ln for ln in CURVE.read_text().splitlines() if "mean_ep_len" in ln]
        curve = " | ".join(
            ln.split("iter=")[1].split(" mean_reward")[0]
            + ":ep" + ln.split("mean_ep_len=")[1]
            for ln in lines[::4]
        )[:400]

    section = f"""

## v18-A results (noise-robust cerebellum, branch v18-noise-cerebellum)

FILES: src/mjlab/tasks/tracking/mdp/multi_commands.py (MultiMotionCommand
ref-noise injection + MultiMotionCommandCfg fields), config/h1_dual/{{env_cfgs,
__init__,rl_cfg}}.py (new task Mjlab-Tracking-Flat-Unitree-H1-Dual-Multi-Noise),
eval_v18_noise_robustness.py. Checkpoint: {NEW}.
DESIGN: retrain v16 dual tracker with training-only REFERENCE-NOISE matched to
the brain_v17 residual (~0.7 rad/joint, piecewise-constant per 5-step chunk +
light EMA; per-episode scale ~U[0,1] = clean->noisy curriculum). Joint noise
enters the policy CONDITIONING only (obs-only command/look-ahead); clean
joint_pos still feeds the tracking-quality termination + RSI reset, so the policy
is NEVER rewarded/forced to chase an infeasible joint target -> learns to stay
upright on the true motion despite noisy conditioning (the actual v17 fix). Small
root drift (~0.05m/0.1rad) also perturbs anchor obs+reward+standing terms. Play
clean. Trained 32000 iters, 3072 envs.
CURVE (mean_ep_len /700 max): {curve}
NOISE-ROBUSTNESS (survival, 10 moderate-len v16 clips x8, synthetic play noise):
  noise(rad)   0.0  0.3  0.5  0.7
  OLD v16    {old_row}
  NEW v18    {new_row}
VERDICT: {verdict}Unblocks v18-C (SmolVLA brain deploys onto this cerebellum).
"""
    with open(RECORD, "a") as f:
        f.write(section)
    log("appended v18-A results to PROCESS_RECORD.md")
    print("OLD:", old_row)
    print("NEW:", new_row)


if __name__ == "__main__":
    main()
