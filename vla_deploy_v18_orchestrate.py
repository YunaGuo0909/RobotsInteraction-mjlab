"""V18-C deploy ORCHESTRATOR: robust runner for the flaky (driver-mismatched) GPU.

Each (clip, seed) 4-arm ROW runs in its OWN fresh subprocess so VRAM is fully
released between rows (no fragmentation -> no OOM -> no silent MuJoCo-warp physics
corruption). ONE persistent SmolVLA brain server (its own .venv_lerobot process)
is shared by all rows. The scripted arm is the corruption TELL: a curated full-
stand clip whose GT-scripted reactor "falls" in <20 steps means the GPU produced
garbage physics for that row -> discard and re-run. Results are merged into
vla_deploy_v18.json with the 4-arm summary.

  MUJOCO_GL=egl python vla_deploy_v18_orchestrate.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
MUJOCO_ROOT = REPO.parent
LEROBOT_PY = REPO / ".venv_lerobot" / "bin" / "python"
MJLAB_PY = REPO / ".venv" / "bin" / "python"
RESULTS = MUJOCO_ROOT / "robot_project" / "results" / "vla_deploy_v18.json"
SOCK = "/tmp/vla_v18_orch.sock"
SCRATCH = Path("/tmp/claude-1000/-home-gnotuyoug-Desktop-MUJOCO/"
               "b500b9e5-3c5f-4d31-8e18-561f05c0b8da/scratchpad/rows")
CLIPS = ("6387", "2663", "3950", "6874", "2876", "2016", "6971",
         "5907", "6589", "3317", "4700", "1025", "7441", "7103")
SEEDS = (0, 1)
K = 6
ROW_TIMEOUT = 900
MAX_RETRY = 5
CORRUPT_SCRIPTED = 20  # scripted survived < this => GPU garbage-physics row


def server_ping() -> bool:
  """True if the brain server answers a ping."""
  import pickle
  import socket as _s
  import struct
  try:
    c = _s.socket(_s.AF_UNIX, _s.SOCK_STREAM)
    c.settimeout(15)
    c.connect(SOCK)
    d = pickle.dumps({"cmd": "ping"})
    c.sendall(struct.pack(">Q", len(d)) + d)
    n = struct.unpack(">Q", c.recv(8))[0]
    _ = c.recv(n)
    c.close()
    return True
  except Exception:  # noqa: BLE001
    return False


def start_server():
  if os.path.exists(SOCK):
    os.unlink(SOCK)
  env = dict(os.environ)
  env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
  env["TOKENIZERS_PARALLELISM"] = "false"
  env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
  proc = subprocess.Popen(
    [str(LEROBOT_PY), "-m", "robot_project.vla.brain_server_v18", "--socket", SOCK],
    cwd=str(MUJOCO_ROOT), env=env)
  for _ in range(300):
    if os.path.exists(SOCK):
      time.sleep(4)  # let it finish accept()-readiness
      return proc
    time.sleep(1)
  raise RuntimeError("server socket never appeared")


def ensure_server(server):
  """Restart the brain server if it died (driver-mismatch crashes happen)."""
  if server is not None and server.poll() is None and server_ping():
    return server
  print("[orch] (re)starting brain server", flush=True)
  if server is not None:
    try:
      server.kill()
    except Exception:  # noqa: BLE001
      pass
  return start_server()


def run_row(clip: str, seed: int) -> dict | None:
  SCRATCH.mkdir(parents=True, exist_ok=True)
  out = SCRATCH / f"row_{clip}_{seed}.json"
  if out.exists():
    out.unlink()
  env = dict(os.environ)
  env["MUJOCO_GL"] = "egl"
  # Per-row isolation keeps VRAM low; keep the caching allocator (avoids the
  # no-caching fragmentation-OOM) -- pressure stays well under the NVML-assert
  # threshold within a single row.
  env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
  cmd = [str(MJLAB_PY), "vla_deploy_v18.py", "deploy-one", "--clip", clip,
         "--seed", str(seed), "--out", str(out), "--socket-path", SOCK,
         "--k", str(K)]
  try:
    subprocess.run(cmd, cwd=str(REPO), env=env, timeout=ROW_TIMEOUT,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  except subprocess.TimeoutExpired:
    return None
  if out.exists():
    try:
      return json.loads(out.read_text())
    except Exception:  # noqa: BLE001
      return None
  return None


def summarize(rows: list[dict]) -> dict:
  def rate(k):
    return round(float(np.mean([r[k] for r in rows])), 3)

  def mean(k):
    xs = [r[k] for r in rows if r[k] is not None]
    return round(float(np.mean(xs)), 2) if xs else None

  def median(k):
    xs = [r[k] for r in rows if r[k] is not None]
    return round(float(np.median(xs)), 1) if xs else None

  arms = {}
  for arm in ("scripted", "v17state", "smolvla", "smolvla_ranked"):
    arms[arm] = {"full_rate": rate(f"{arm}_full"),
                 "survived_mean": mean(f"{arm}_survived"),
                 "survived_median": median(f"{arm}_survived"),
                 "jerr_deg_mean": mean(f"{arm}_jerr_deg")}
  return arms


def resolve_row(clip: str, seed: int, server) -> tuple[dict | None, list]:
  """Run a row; retry on CRASH only. Rows are deterministic under clean-start, so
  a produced row is real data. Suspicious rows (scripted<20) are CONFIRMED by one
  reproduction: corruption is NOT reproducible (take the healthy run) but a real
  clip-infeasibility IS (accept it). Returns (row, [server])."""
  srv = [server]

  def _run():
    srv[0] = ensure_server(srv[0])
    return run_row(clip, seed)

  r = None
  for attempt in range(1, MAX_RETRY + 1):
    r = _run()
    if r is not None:
      break
    print(f"[orch] {clip} s{seed} crash/timeout; retry {attempt}/{MAX_RETRY}",
          flush=True)
    time.sleep(5)
  if r is None:
    return None, srv
  if r["scripted_survived"] >= CORRUPT_SCRIPTED:
    return r, srv
  # Suspicious: reproduce once to tell real-infeasibility from GPU corruption.
  r2 = _run()
  if r2 is not None and r2["scripted_survived"] >= CORRUPT_SCRIPTED:
    print(f"[orch] {clip} s{seed}: 1st run corrupt (scr={r['scripted_survived']}), "
          f"2nd healthy (scr={r2['scripted_survived']}) -> using 2nd", flush=True)
    return r2, srv
  print(f"[orch] {clip} s{seed}: scripted low & REPRODUCIBLE "
        f"({r['scripted_survived']}) -> real clip-infeasibility, recorded", flush=True)
  return r, srv


def main():
  rows_by = {}
  server = start_server()
  try:
    for clip in CLIPS:
      for seed in SEEDS:
        if (clip, seed) in rows_by:
          continue
        r, srv = resolve_row(clip, seed, server)
        server = srv[0]
        if r is not None:
          rows_by[(clip, seed)] = r
          print(f"[orch] {clip} s{seed} OK: scr={r['scripted_survived']} "
                f"sv={r['smolvla_survived']} svr={r['smolvla_ranked_survived']} "
                f"v17={r['v17state_survived']} /{r['clip_steps']}", flush=True)
        else:
          print(f"[orch] {clip} s{seed} FAILED after {MAX_RETRY} attempts", flush=True)
        # persist after every row
        rows = [rows_by[k] for k in sorted(rows_by, key=lambda x: (CLIPS.index(x[0]), x[1]))]
        out = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        out["deploy"] = {"n_rollouts": len(rows), "K": K, "clips": list(CLIPS),
                         "seeds": list(SEEDS), "cerebellum": "v18a_noise",
                         "caveat": "13/14 clips in v18 train split; same 14 as v17; "
                                   "per-row isolated on driver-mismatched GPU with "
                                   "scripted-arm corruption validation",
                         "arms": summarize(rows), "rows": rows}
        RESULTS.write_text(json.dumps(out, indent=2))
  finally:
    try:
      import socket as _s
      c = _s.socket(_s.AF_UNIX, _s.SOCK_STREAM)
      c.connect(SOCK)
      import pickle
      import struct
      d = pickle.dumps({"cmd": "shutdown"})
      c.sendall(struct.pack(">Q", len(d)) + d)
      c.close()
    except Exception:  # noqa: BLE001
      server.terminate()
    try:
      server.wait(timeout=20)
    except Exception:  # noqa: BLE001
      server.kill()

  rows = [rows_by[k] for k in sorted(rows_by, key=lambda x: (CLIPS.index(x[0]), x[1]))]
  print("\n=== V18-C 4-ARM DEPLOY SUMMARY (orchestrated) ===", flush=True)
  print(json.dumps(summarize(rows), indent=2), flush=True)
  print(f"[orch] {len(rows)}/{len(CLIPS)*len(SEEDS)} rows complete", flush=True)


if __name__ == "__main__":
  sys.exit(main())
