"""Convert the v21-B refined dyadic refs (arm-refined + balance + ground-aligned,
data/retargeted_h1_balanced_v2/) into mjlab tracking motion NPZs (dual_npz_v21c/).

Same machinery as convert_extra_pairs.py, but: (1) source = the refined v2 dir,
(2) per-clip input_fps read from each npz (InterHuman 29.97, Inter-X 30.0),
(3) clip list = the 1174 v16+interx_feasible union, (4) per-clip try/except so
one bad clip doesn't abort the batch.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

import mjlab  # noqa: F401
from qpos_to_motion_npz import _build_h1_sim, _load_qpos, _replay_to_npz


def main():
    clip_json = sys.argv[1] if len(sys.argv) > 1 else "/tmp/full1174.json"
    src_dir = Path("../data/retargeted_h1_balanced_v2")
    out = Path("mjlab_motions/dual_npz_v21c")
    out.mkdir(parents=True, exist_ok=True)
    clips = [str(c) for c in json.load(open(clip_json))]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    scene, sim, robot, joint_idx = _build_h1_sim(device, 50.0)

    ok = 0
    fail = []
    for i, c in enumerate(clips):
        srcf = src_dir / f"{c}.npz"
        if not srcf.exists():
            fail.append((c, "missing src"))
            continue
        try:
            fps = float(np.load(srcf)["fps"])
            qa = _load_qpos(str(srcf), "qpos_p1")
            qb = _load_qpos(str(srcf), "qpos_p2")
            _replay_to_npz(qa, str(out / f"{c}_a.npz"), robot, scene, sim, joint_idx,
                           fps, 50.0, check_velocity=False)
            _replay_to_npz(qb, str(out / f"{c}_b.npz"), robot, scene, sim, joint_idx,
                           fps, 50.0, check_velocity=False)
            ok += 1
        except Exception as e:
            fail.append((c, f"{type(e).__name__}: {e}"))
        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(clips)}] ok={ok} fail={len(fail)}", flush=True)

    print(f"\nDONE: {ok}/{len(clips)} converted -> {out}   failures={len(fail)}")
    for c, e in fail[:20]:
        print(f"  FAIL {c}: {e}")


if __name__ == "__main__":
    main()
