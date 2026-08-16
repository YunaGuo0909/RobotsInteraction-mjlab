"""v21-B side-by-side render: v16 (hop-in-place) vs v21-B (stepping) on the same
travelling clip. Rolls each checkpoint on the single-clip dual task, wide fixed
camera sized to the reference-trajectory bbox so translation is visible, freezes
a panel after its robot falls so both panels stay frame-aligned. Writes an mp4 +
an 8-frame strip per clip, with per-panel text banners.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

TASK = "Mjlab-Tracking-Flat-Unitree-H1-Dual"


def _banner(frame, text, rgb):
  from PIL import Image, ImageDraw
  im = Image.fromarray(frame)
  d = ImageDraw.Draw(im)
  d.rectangle([0, 0, im.width, 22], fill=rgb)
  d.text((6, 4), text, fill=(255, 255, 255))
  return np.asarray(im)


def _rollout(checkpoint, mf_a, mf_b, device, viewer_cfg, max_steps):
  env_cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  for cmd_name, mf in (("motion", mf_a), ("motion_b", mf_b)):
    cmd = env_cfg.commands[cmd_name]
    assert isinstance(cmd, MotionCommandCfg)
    cmd.motion_file = mf
    cmd.sampling_mode = "start"
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("push_robot", None)
  env_cfg.events.pop("push_robot_b", None)
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(
    wrapped, asdict(agent_cfg), device=device
  )
  runner.load(checkpoint, map_location=device)
  policy = runner.get_inference_policy(device=device)
  cmd_a = cast(MotionCommand, env.command_manager.get_term("motion"))
  renderer = OffscreenRenderer(
    model=env.sim.mj_model, cfg=viewer_cfg, scene=env.scene, sim_model=env.sim.model
  )
  renderer.initialize()
  obs = wrapped.get_observations()
  frames, disp0, dispN, fell_at = [], None, None, None
  p0 = cmd_a.robot_body_pos_w[0, 0, :2].clone()
  done_flag = False
  for step in range(max_steps):
    with torch.no_grad():
      actions = policy(obs)
    renderer.update(env.sim.data)
    fr = renderer.render()
    if not done_flag:
      frames.append(fr)
      dispN = float(torch.norm(cmd_a.robot_body_pos_w[0, 0, :2] - p0))
    else:
      frames.append(frames[-1])  # freeze after fall
    obs, _, dones, _ = wrapped.step(actions)
    if bool(dones[0].item()) and not done_flag:
      term = bool(env.termination_manager.terminated[0].item())
      to = bool(env.termination_manager.time_outs[0].item())
      if term and not to:
        done_flag = True
        fell_at = step + 1
  env.close()
  return frames, dispN, fell_at


def main(
  checkpoint_new: str,
  checkpoint_v16: str,
  clips: tuple[str, ...],
  out_dir: str = "../data/videos/v21b",
  npz_dir: str = "../mjlab_motions/dual_npz",
  device: str | None = None,
):
  import mediapy as media
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  nd = Path(npz_dir)

  for clip in clips:
    mf_a, mf_b = str(nd / f"{clip}_a.npz"), str(nd / f"{clip}_b.npz")
    # camera sized to the reference trajectory bbox of both agents
    da = np.load(mf_a)["body_pos_w"][:, 0, :2]
    db = np.load(mf_b)["body_pos_w"][:, 0, :2]
    allp = np.concatenate([da, db], 0)
    ctr = allp.mean(0)
    span = float(np.linalg.norm(allp.max(0) - allp.min(0)))
    n = int(np.load(mf_a)["body_pos_w"].shape[0])
    vcfg = ViewerConfig(
      height=480, width=640, origin_type=ViewerConfig.OriginType.WORLD,
      lookat=(float(ctr[0]), float(ctr[1]), 0.8),
      distance=max(5.0, 2.5 + span), elevation=-14.0, azimuth=90,
    )
    print(f"[{clip}] frames={n} traj-span={span:.2f}m -> cam dist {vcfg.distance:.1f}")
    fr_v16, d_v16, fell_v16 = _rollout(checkpoint_v16, mf_a, mf_b, device, vcfg, n - 1)
    fr_new, d_new, fell_new = _rollout(checkpoint_new, mf_a, mf_b, device, vcfg, n - 1)
    L = max(len(fr_v16), len(fr_new))
    while len(fr_v16) < L: fr_v16.append(fr_v16[-1])
    while len(fr_new) < L: fr_new.append(fr_new[-1])
    v16lab = f"v16  travel {d_v16:.1f}m" + (f"  FELL@{fell_v16}" if fell_v16 else "  stood")
    newlab = f"v21-B travel {d_new:.1f}m" + (f"  FELL@{fell_new}" if fell_new else "  stood")
    comb = [np.concatenate([_banner(a, v16lab, (150, 40, 40)),
                            _banner(b, newlab, (40, 110, 60))], axis=1)
            for a, b in zip(fr_v16, fr_new)]
    media.write_video(str(out / f"sidebyside_{clip}.mp4"), comb, fps=50)
    idxs = np.linspace(0, L - 1, 8).astype(int)
    media.write_image(str(out / f"strip_{clip}.png"),
                      np.concatenate([comb[i] for i in idxs], axis=0))
    print(f"  wrote sidebyside_{clip}.mp4  v16 travel {d_v16:.2f}m | v21-B travel {d_new:.2f}m")


if __name__ == "__main__":
  tyro.cli(main)
