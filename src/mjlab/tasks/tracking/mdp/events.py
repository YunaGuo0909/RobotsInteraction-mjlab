"""Tracking-task event terms (v9 X2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.events import resolve_env_ids

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.scene_entity_config import SceneEntityCfg


def annealed_root_assist_force(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  total_mass: float,
  assist_frac: float,
  anneal_iters: float,
  steps_per_iter: float,
  asset_cfg: SceneEntityCfg,
  gravity: float = 9.81,
  log_key: str = "assist/alpha",
) -> None:
  """Vertical "virtual root" anti-gravity assist with linear annealing (X2).

  Applies a purely vertical world-frame force to the entity's root body (pelvis)
  every environment step via ``xfrc_applied`` (persists across the decimation
  substeps until the next control step overwrites it). The magnitude is::

      F_z = alpha * total_mass * gravity * assist_frac

  so at ``alpha = 1`` the robot is helped upward by ``assist_frac`` of its own
  weight. ``alpha`` anneals linearly ``1.0 -> 0.0`` over the first
  ``anneal_iters`` PPO iterations (iteration proxy =
  ``common_step_counter / steps_per_iter``) and is clamped to ``0`` afterwards,
  so the converged policy is fully physical (zero assist).

  Use with ``mode="step"`` and TRAIN cfg only. The current ``alpha`` is logged to
  ``env.extras["log"]`` so the anneal curve shows up in tensorboard.
  """
  # mode="step" always fires on all envs (env_ids is None); resolve for safety.
  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene[asset_cfg.name]
  body_ids = asset_cfg.body_ids
  num_bodies = len(body_ids) if isinstance(body_ids, list) else asset.num_bodies

  iters = env.common_step_counter / float(steps_per_iter)
  alpha = 1.0 - iters / float(anneal_iters)
  if alpha < 0.0:
    alpha = 0.0
  force_z = alpha * total_mass * gravity * assist_frac

  forces = torch.zeros((env.num_envs, num_bodies, 3), device=env.device)
  forces[..., 2] = force_z
  torques = torch.zeros_like(forces)
  asset.write_external_wrench_to_sim(
    forces, torques, env_ids=None, body_ids=body_ids
  )

  extras = getattr(env, "extras", None)
  if isinstance(extras, dict):
    log = extras.get("log")
    if isinstance(log, dict):
      log[log_key] = torch.as_tensor(float(alpha), device=env.device)
