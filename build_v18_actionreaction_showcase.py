"""v18 action-reaction showcase: SmolVLA-driven reactor only (right panel of the
side-by-side), 7 both-seed full-stand clips, clean interaction-type labels."""
import os, tempfile, numpy as np
import imageio_ffmpeg
_d=tempfile.mkdtemp(); _l=os.path.join(_d,'ffmpeg')
if not os.path.exists(_l): os.symlink(imageio_ffmpeg.get_ffmpeg_exe(),_l)
os.environ['PATH']=_d+os.pathsep+os.environ['PATH']
import mediapy as media
from PIL import Image, ImageDraw, ImageFont

VDIR='../data/videos/vla_v18'
FPS=50; W,H=640,480
def font(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p,s)
    return ImageFont.load_default()
Fbig=font(38); Fmid=font(26); Fsm=font(19)

# clip -> (short EN label, short CN label, raw caption snippet)
CLIPS=[
 ('4700','Approach & Hug','走近·拥抱','walks 4 steps forward and hugs the upper body of the other'),
 ('6971','Jog Over, Grab Shoulders','从背后搭肩','the other jogs over and places both hands on their shoulders'),
 ('2663','Turn & Join Hands','转身·牵手','one turns towards the other and connects hands with them'),
 ('2016','Shoulder Dance','晃肩共舞','both are moving their shoulders and dancing with one another'),
 ('3950','Step Back & Forward','退步·进步','steps three back with a smile, then one step forward'),
 ('6874','Turn & Arm Swing','转身·摆臂','raises left hand, puts down right, rotates body 45 degrees'),
 ('6387','Step Out & Turn','迈步·转身','steps left foot out, rotates the body 90 degrees clockwise'),
]

def card(t1,t2,sub,n):
    img=Image.new('RGB',(W,H),(10,10,12)); dr=ImageDraw.Draw(img)
    dr.text((36,150),t1,fill=(255,220,60),font=Fbig)
    dr.text((36,215),t2,fill=(210,210,210),font=Fmid)
    if sub: dr.text((36,275),sub,fill=(150,150,150),font=Fsm)
    return [np.asarray(img)]*n

def banner(frame,en,cn):
    img=Image.fromarray(frame).convert('RGB'); dr=ImageDraw.Draw(img)
    dr.rectangle([0,0,W,52],fill=(0,0,0))
    dr.text((8,3),f"{en}",fill=(255,220,60),font=Fmid)
    dr.text((8,30),f"actor=dataset  reactor=SmolVLA (vision only)  |  {cn}",fill=(180,180,180),font=Fsm)
    return np.asarray(img)

frames=[]
frames+=card("Vision-Driven Action -> Reaction","视觉驱动 动作-反应  (v18: SmolVLA + 硬化小脑)",
             "reactor reacts from its CAMERA only - no access to partner state; 7 full-survival interactions",int(2.0*FPS))
for cid,en,cn,cap in CLIPS:
    frames+=card(f"{en}",f"{cn}",f'"{cap}"',int(1.1*FPS))
    v=media.read_video(f'{VDIR}/actionreaction_{cid}_s0_smolvla.mp4')
    for f in v:
        right=np.asarray(f)[:, W:2*W]   # SmolVLA panel
        frames.append(banner(right,en,cn))
    frames+=[frames[-1]]*int(0.4*FPS)
out=f'{VDIR}/v18_action_reaction_showcase.mp4'
media.write_video(out,frames,fps=FPS)
print(f"SHOWCASE {out}  {len(frames)/FPS:.0f}s  {len(CLIPS)} interactions")
