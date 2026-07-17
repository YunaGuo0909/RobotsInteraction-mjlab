"""RL configuration for the dual Unitree H1 tracking task.

Identical hyperparameters to the single-H1 tracker (same shared-weight actor/critic
MLP); only the experiment name differs so dual runs log to their own directory.
"""

from mjlab.tasks.tracking.config.h1.rl_cfg import (
  unitree_h1_tracking_ppo_runner_cfg,
)


def unitree_h1_dual_tracking_ppo_runner_cfg():
  """Create RL runner configuration for the dual-H1 tracking task."""
  cfg = unitree_h1_tracking_ppo_runner_cfg()
  cfg.experiment_name = "h1_dual_tracking"
  return cfg
