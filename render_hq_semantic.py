"""High-quality re-render of selected semantic clips under the v16 tracker.
960x720, closer camera, keep only clips that reproduce full-stand."""
import os,json,tempfile
from dataclasses import asdict
from pathlib import Path
from typing import cast
import numpy as np, torch, tyro
import mjlab, mjlab.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig
import imageio_ffmpeg
_d=tempfile.mkdtemp(); _l=os.path.join(_d,'ffmpeg')
if not os.path.exists(_l): os.symlink(imageio_ffmpeg.get_ffmpeg_exe(),_l)
os.environ['PATH']=_d+os.pathsep+os.environ['PATH']
import mediapy as media
NPZ="../mjlab_motions/dual_npz"; W,Ht=960,720

def rollout(clip,ckpt,task,dev):
  cfg=load_env_cfg(task,play=True); ac=load_rl_cfg(task)
  for nm,mf in (("motion",f"{NPZ}/{clip}_a.npz"),("motion_b",f"{NPZ}/{clip}_b.npz")):
    c=cfg.commands[nm]; assert isinstance(c,MotionCommandCfg); c.motion_file=mf; c.sampling_mode="start"
  cfg.scene.num_envs=1; cfg.events.pop("push_robot",None); cfg.events.pop("push_robot_b",None)
  env=ManagerBasedRlEnv(cfg=cfg,device=dev); wr=RslRlVecEnvWrapper(env,clip_actions=ac.clip_actions)
  rc=load_runner_cls(task) or MjlabOnPolicyRunner; rn=rc(wr,asdict(ac),device=dev); rn.load(ckpt,map_location=dev)
  pol=rn.get_inference_policy(device=dev)
  ca=cast(MotionCommand,env.command_manager.get_term("motion")); cb=cast(MotionCommand,env.command_manager.get_term("motion_b"))
  steps=int(ca.motion.time_step_total)
  ma=ca.motion.body_pos_w[:,0].mean(0); mb=cb.motion.body_pos_w[:,0].mean(0)
  sep=float(torch.norm(ma[:2]-mb[:2]).item()); mid=((ma+mb)/2).cpu().numpy()
  vc=ViewerConfig(height=Ht,width=W,origin_type=ViewerConfig.OriginType.WORLD,
    lookat=(float(mid[0]),float(mid[1]),0.85),distance=max(3.4,1.9+sep),elevation=-10.0,azimuth=90)
  rend=OffscreenRenderer(model=env.sim.mj_model,cfg=vc,scene=env.scene,sim_model=env.sim.model); rend.initialize()
  frames=[]; obs=wr.get_observations(); surv=0; te=False
  rza,roa,rzb,rob=[],[],[],[]
  for st in range(steps+2):
    with torch.no_grad(): a=pol(obs)
    rza.append(float(ca.body_pos_w[0,0,2])); roa.append(float(ca.robot_body_pos_w[0,0,2]))
    rzb.append(float(cb.body_pos_w[0,0,2])); rob.append(float(cb.robot_body_pos_w[0,0,2]))
    rend.update(env.sim.data); frames.append(rend.render())
    obs,_,d,_=wr.step(a); surv=st+1
    if bool(d[0].item()):
      te=bool(env.termination_manager.terminated[0].item()) and not bool(env.termination_manager.time_outs[0].item()); break
  def band(rf,rb): rf=np.asarray(rf);rb=np.asarray(rb); return (not (rb<0.5).any()) and (not (rb>rf+0.4).any())
  full=band(rza,roa) and band(rzb,rob) and not (te and surv<steps-1)
  env.close(); del env,wr,rn,pol; torch.cuda.empty_cache()
  return frames,full,surv,steps

def main(checkpoint_file:str, clips_json:str, out:str="../data/videos/best/_hq", task_id:str="Mjlab-Tracking-Flat-Unitree-H1-Dual"):
  configure_torch_backends(); dev="cuda:0" if torch.cuda.is_available() else "cpu"
  Path(out).mkdir(parents=True,exist_ok=True)
  clips=json.load(open(clips_json))
  res={}
  for cid in clips:
    p=Path(out)/f"clip_{cid}.mp4"
    if p.exists(): print(f"[cache] {cid}"); res[cid]="cached"; continue
    try:
      fr,full,surv,steps=rollout(cid,checkpoint_file,task_id,dev)
      if full:
        media.write_video(str(p),fr,fps=50); res[cid]="full"; print(f"OK {cid} full {surv}/{steps}")
      else:
        res[cid]=f"fell:{surv}/{steps}"; print(f"DROP {cid} fell {surv}/{steps}")
    except Exception as e:
      res[cid]=f"err:{e}"; print(f"ERR {cid}: {e}")
  json.dump(res,open(Path(out)/"render_status.json","w"),indent=1)
  print("KEPT:",[c for c,v in res.items() if v in("full","cached")])

if __name__=="__main__": tyro.cli(main,config=mjlab.TYRO_FLAGS)
