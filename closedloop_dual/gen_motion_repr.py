"""Motion representation for the reactive generator (proposal sec. 6.2).

==============================================================================
DESIGN
==============================================================================
The generator denoises the REACTOR's future motion conditioned on the ACTOR's
past+present motion. Both people live in a SHARED world frame (~0.9 m apart);
the interaction geometry (who faces whom, relative approach) lives in that
relative placement, so we must NOT independently root-normalize each person or
we destroy the very signal we want to model.

H1 qpos layout (per person, per frame):  (26,) =
    [ root_xyz(3), root_quat(4, wxyz), joints(19) ]

We convert each frame to a feature vector and back. The representation is:

  feat (per frame, per person) = (D=29):
      root_xyz            (3)   world position (shared frame, KEPT absolute*)
      root_rot6d          (6)   6D continuous rotation (Zhou et al. 2019) from quat
      joints              (19)  the 19 actuated H1 joint angles (rad)
      root_height_dup     (1)   z duplicated (lightweight foot-contact / height cue)
      -- actually we keep it tidy: 3 + 6 + 19 = 28, plus 1 = 29.

  *About "absolute" root_xyz: per-WINDOW we subtract a single shared origin =
   the ACTOR's root position at the present frame (t, the last conditioning
   frame). Both actor and reactor features use the SAME origin, so the relative
   actor<->reactor geometry is preserved exactly while removing the arbitrary
   world offset of each clip. The origin is stored and re-added at inversion,
   so the mapping back to absolute H1 qpos is exact.

Rotation: we use 6D rotation rather than raw quaternion because quaternions are
double-cover / non-Euclidean and diffusion in raw-quat space drifts off the unit
sphere. 6D is the standard MDM/HumanML3D choice; we re-orthonormalize on decode
and recover a unit quaternion.

Invertibility: feat -> qpos is exact up to float precision (verified in
roundtrip test in this module's __main__). The decoded qpos[7:26] are the joint
targets the tracker consumes, and qpos[0:7] is the root pose; the full (T,26)
can be written to an npz with keys qpos_p1/qpos_p2 and replayed.

Normalization: features are standardized with per-dim mean/std computed over the
train split (see compute_stats / DyadicWindowDataset). Stats are saved alongside
checkpoints so inference de-normalizes identically.
==============================================================================
"""
from __future__ import annotations

import numpy as np

# Feature dimension per person per frame.
FEAT_DIM = 28  # 3 (xyz) + 6 (rot6d) + 19 (joints)
N_JOINTS = 19


# --------------------------------------------------------------------------- #
# Quaternion (wxyz) <-> 6D rotation helpers (numpy, batched on leading dims).
# --------------------------------------------------------------------------- #
def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(...,4) wxyz unit quat -> (...,3,3) rotation matrix."""
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), dtype=q.dtype)
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """(...,3,3) rotation matrix -> (...,4) wxyz unit quat (numerically stable)."""
    m00, m11, m22 = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    trace = m00 + m11 + m22
    q = np.empty(m.shape[:-2] + (4,), dtype=m.dtype)

    # Branchless-ish: compute all four candidate forms, pick the largest denom.
    # Simpler robust approach: case selection via boolean masks.
    t0 = trace > 0
    s = np.sqrt(np.maximum(trace + 1.0, 1e-12)) * 2  # s = 4*w
    qw = 0.25 * s
    qx = (m[..., 2, 1] - m[..., 1, 2]) / s
    qy = (m[..., 0, 2] - m[..., 2, 0]) / s
    qz = (m[..., 1, 0] - m[..., 0, 1]) / s

    cond1 = (~t0) & (m00 > m11) & (m00 > m22)
    s1 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-12)) * 2
    qw1 = (m[..., 2, 1] - m[..., 1, 2]) / s1
    qx1 = 0.25 * s1
    qy1 = (m[..., 0, 1] + m[..., 1, 0]) / s1
    qz1 = (m[..., 0, 2] + m[..., 2, 0]) / s1

    cond2 = (~t0) & (~((m00 > m11) & (m00 > m22))) & (m11 > m22)
    s2 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 1e-12)) * 2
    qw2 = (m[..., 0, 2] - m[..., 2, 0]) / s2
    qx2 = (m[..., 0, 1] + m[..., 1, 0]) / s2
    qy2 = 0.25 * s2
    qz2 = (m[..., 1, 2] + m[..., 2, 1]) / s2

    cond3 = (~t0) & (~((m00 > m11) & (m00 > m22))) & (~(m11 > m22))
    s3 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 1e-12)) * 2
    qw3 = (m[..., 1, 0] - m[..., 0, 1]) / s3
    qx3 = (m[..., 0, 2] + m[..., 2, 0]) / s3
    qy3 = (m[..., 1, 2] + m[..., 2, 1]) / s3
    qz3 = 0.25 * s3

    for i, (a, b, c, d) in enumerate(
        [(qw, qx, qy, qz), (qw1, qx1, qy1, qz1),
         (qw2, qx2, qy2, qz2), (qw3, qx3, qy3, qz3)]
    ):
        mask = [t0, cond1, cond2, cond3][i]
        q[..., 0] = np.where(mask, a, q[..., 0]) if i else a
        q[..., 1] = np.where(mask, b, q[..., 1]) if i else b
        q[..., 2] = np.where(mask, c, q[..., 2]) if i else c
        q[..., 3] = np.where(mask, d, q[..., 3]) if i else d

    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
    # canonicalize sign (w >= 0) for stable targets
    q = q * np.sign(q[..., :1] + 1e-12)
    return q


def quat_to_6d(q: np.ndarray) -> np.ndarray:
    """(...,4) wxyz -> (...,6): first two columns of the rotation matrix."""
    m = _quat_to_matrix(q)
    # 6D = first two COLUMNS flattened (Zhou et al.)
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def sixd_to_quat(r6: np.ndarray) -> np.ndarray:
    """(...,6) -> (...,4) wxyz via Gram-Schmidt orthonormalization."""
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-12)
    a2 = a2 - (np.sum(b1 * a2, axis=-1, keepdims=True)) * b1
    b2 = a2 / (np.linalg.norm(a2, axis=-1, keepdims=True) + 1e-12)
    b3 = np.cross(b1, b2)
    m = np.stack([b1, b2, b3], axis=-1)  # columns
    return _matrix_to_quat(m)


# --------------------------------------------------------------------------- #
# qpos (26,) <-> feature (28,)
# --------------------------------------------------------------------------- #
# ROOT REPRESENTATION MODE (drift-fix lever, proposal sec. 6.2 notes)
# ---------------------------------------------------------------------------
# "abs"  (v1): feature dims 0:3 = absolute root xyz minus a single shared window
#              origin. Simple & invertible, but in ROLLING-HORIZON inference the
#              per-chunk absolute-position errors ACCUMULATE: the reactor's world
#              root wanders (inter-agent distance drifted to ~3 m vs GT ~0.9-1.7 m),
#              which inflated FID.
#
# "vel"  (v2): feature dims 0:3 = per-frame root DISPLACEMENT (world-frame
#              velocity) = qpos[k]-qpos[k-1], with the first frame's delta taken
#              against `origin` (the anchor = the root position of the frame
#              immediately preceding the sequence). Decode INTEGRATES:
#              xyz[k] = origin + cumsum(delta)[k]. This is exactly invertible
#              (cumsum inverts diff), and it fixes drift because at inference each
#              chunk is re-anchored to the reactor's ACTUAL current root, so a
#              per-chunk error is a bounded local offset, never a global
#              accumulating position error. The target is also zero-mean, which
#              standardizes better. Joints & rotation are unchanged (still the
#              tracker contract qpos[7:26], plus the 6D root rotation).
ROOT_MODE = "vel"  # "abs" for the legacy v1 representation


def qpos_to_feat(qpos: np.ndarray, origin: np.ndarray,
                 root_mode: str = None) -> np.ndarray:
    """(...,26) H1 qpos -> (...,28) feature.

    root_mode "abs": xyz feature = qpos xyz - origin.
    root_mode "vel": xyz feature = per-frame root displacement, first frame's
                     displacement taken against `origin` (the anchor). Requires
                     the SEQUENCE axis to be the second-to-last axis (T,26).
    """
    mode = root_mode or ROOT_MODE
    quat = qpos[..., 3:7]
    joints = qpos[..., 7:26]
    r6 = quat_to_6d(quat)
    if mode == "abs":
        xyz = qpos[..., 0:3] - origin
    else:
        pos = qpos[..., 0:3]
        prev = np.concatenate(
            [np.broadcast_to(np.asarray(origin, pos.dtype),
                             pos[..., :1, :].shape),
             pos[..., :-1, :]], axis=-2)
        xyz = pos - prev  # per-frame world-frame displacement (velocity)
    return np.concatenate([xyz, r6, joints], axis=-1).astype(np.float32)


def feat_to_qpos(feat: np.ndarray, origin: np.ndarray,
                 root_mode: str = None) -> np.ndarray:
    """(...,28) feature -> (...,26) H1 qpos.

    root_mode "abs": xyz = feature xyz + origin.
    root_mode "vel": xyz = origin + cumsum(feature xyz) along the sequence axis.
    """
    mode = root_mode or ROOT_MODE
    r6 = feat[..., 3:9]
    joints = feat[..., 9:28]
    quat = sixd_to_quat(r6)
    if mode == "abs":
        xyz = feat[..., 0:3] + origin
    else:
        xyz = np.asarray(origin, feat.dtype) + np.cumsum(feat[..., 0:3], axis=-2)
    return np.concatenate([xyz, quat, joints], axis=-1).astype(np.float32)


if __name__ == "__main__":
    # Roundtrip sanity check on a real clip.
    import os
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    d = np.load(os.path.join(root, "data", "retargeted_h1", "1.npz"))
    q = d["qpos_p1"].astype(np.float64)
    for mode in ("abs", "vel"):
        # anchor = the frame preceding the sequence (here q[0] itself -> zero
        # first delta in vel mode); any anchor is fine for a roundtrip.
        origin = q[0, :3].copy()
        feat = qpos_to_feat(q, origin, root_mode=mode)
        q2 = feat_to_qpos(feat, origin, root_mode=mode)
        print(f"[mode={mode}] feat shape", feat.shape,
              "| max abs err xyz", f"{np.abs(q[:, :3] - q2[:, :3]).max():.2e}",
              "| max abs err joints", f"{np.abs(q[:, 7:] - q2[:, 7:]).max():.2e}")
    origin = q[0, :3].copy()
    feat = qpos_to_feat(q, origin)
    q2 = feat_to_qpos(feat, origin)
    # quaternion may differ in sign; compare via rotation matrix
    m1 = _quat_to_matrix(q[:, 3:7])
    m2 = _quat_to_matrix(q2[:, 3:7])
    print("max abs err rotmat", np.abs(m1 - m2).max())
