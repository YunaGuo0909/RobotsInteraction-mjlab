"""Eval one clip under one checkpoint: rollout_pair, print metrics json."""
import json, sys
import mjlab, mjlab.tasks  # noqa
from render_dyadic_montage_v10 import rollout_pair
ckpt, clip = sys.argv[1], sys.argv[2]
frames, info = rollout_pair(clip, ckpt, "Mjlab-Tracking-Flat-Unitree-H1-Dual", "cuda:0")
print("PILOT_RESULT " + json.dumps(info))
