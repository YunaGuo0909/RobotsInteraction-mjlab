"""RL configuration for the dual Unitree H1 tracking task.

Identical hyperparameters to the single-H1 tracker (same shared-weight actor/critic
MLP); only the experiment name differs so dual runs log to their own directory.

Also defines the TWIST (Ze et al.) teacher-student distillation runner config used
by the ``...-Dual-Multi-Distill`` task: a privileged teacher (trained by PPO on the
``...-Dual-Multi-Teacher`` task) is behavior-cloned into a deployable student whose
observation set is the v10 368-dim actor obs.
"""

from dataclasses import dataclass, field

from mjlab.rl import RslRlBaseRunnerCfg, RslRlModelCfg
from mjlab.tasks.tracking.config.h1.rl_cfg import (
  unitree_h1_tracking_ppo_runner_cfg,
)


def unitree_h1_dual_tracking_ppo_runner_cfg():
  """Create RL runner configuration for the dual-H1 tracking task."""
  cfg = unitree_h1_tracking_ppo_runner_cfg()
  cfg.experiment_name = "h1_dual_tracking"
  return cfg


def unitree_h1_dual_noise_tracking_ppo_runner_cfg():
  """PPO runner config for the v18-A noise-robust cerebellum.

  Identical PPO hyperparameters / MLP to the plain dual tracker; only the
  experiment name differs so v18-A runs log to their own directory.
  """
  cfg = unitree_h1_dual_tracking_ppo_runner_cfg()
  cfg.experiment_name = "h1_dual_tracking_noise"
  return cfg


def unitree_h1_dual_teacher_ppo_runner_cfg():
  """PPO runner config for the privileged TWIST teacher.

  Same PPO hyperparameters / MLP as the student tracker (the teacher just gets a
  wider observation via the env); only the experiment name differs so teacher
  runs log to their own directory.
  """
  cfg = unitree_h1_dual_tracking_ppo_runner_cfg()
  cfg.experiment_name = "h1_dual_tracking_teacher"
  return cfg


# --- Distillation runner config dataclasses (rsl_rl 5.4.0 Distillation) ---
# rsl_rl's Distillation is selected via ``algorithm.class_name == "Distillation"``
# and expects ``student`` / ``teacher`` model configs plus an ``obs_groups`` map
# naming which env observation groups feed each. We mirror the PPO cfg shape used
# elsewhere so ``asdict(cfg.agent)`` produces the dict the runner consumes.


@dataclass
class RslRlDistillationAlgorithmCfg:
  """Config for rsl_rl's behavior-cloning Distillation algorithm."""

  class_name: str = "Distillation"
  num_learning_epochs: int = 1
  gradient_length: int = 15
  learning_rate: float = 1.0e-3
  max_grad_norm: float | None = 1.0
  loss_type: str = "mse"
  optimizer: str = "adam"
  # PPO-only extensions; Distillation.construct_algorithm rejects them unless None.
  rnd_cfg: dict | None = None
  symmetry_cfg: dict | None = None


@dataclass
class RslRlDistillationRunnerCfg(RslRlBaseRunnerCfg):
  """Runner config for teacher-student distillation.

  ``obs_groups`` maps the distillation roles to env observation groups: the
  student reads the deployable ``actor`` group (v10 368-dim, corrupted) and the
  teacher reads the privileged ``teacher`` group (clean, extended window).
  """

  class_name: str = "DistillationRunner"
  student: RslRlModelCfg = field(
    default_factory=lambda: RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    )
  )
  teacher: RslRlModelCfg = field(
    default_factory=lambda: RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      # Must match the teacher PPO actor's architecture so the checkpoint loads
      # under strict=True (the actor carries a GaussianDistribution std_param).
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    )
  )
  algorithm: RslRlDistillationAlgorithmCfg = field(
    default_factory=RslRlDistillationAlgorithmCfg
  )
  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {"student": ("actor",), "teacher": ("teacher",)},
  )


def unitree_h1_dual_distill_runner_cfg() -> RslRlDistillationRunnerCfg:
  """Create the distillation runner config for the dual-H1 tracker."""
  return RslRlDistillationRunnerCfg(
    experiment_name="h1_dual_tracking_distill",
    num_steps_per_env=24,
    save_interval=500,
    max_iterations=8_000,
  )
