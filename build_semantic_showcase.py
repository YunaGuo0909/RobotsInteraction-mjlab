"""Semantic dyadic-interaction showcase: scripted-tracked full-stand clips with
clear InterHuman semantics, clean interaction-type labels (EN+CN)."""
import os,tempfile,numpy as np,json
import imageio_ffmpeg
_d=tempfile.mkdtemp(); _l=os.path.join(_d,'ffmpeg')
if not os.path.exists(_l): os.symlink(imageio_ffmpeg.get_ffmpeg_exe(),_l)
os.environ['PATH']=_d+os.pathsep+os.environ['PATH']
import mediapy as media
from PIL import Image,ImageDraw,ImageFont
VD='mjlab_motions/dyadic_montage_v16'; OUT='../data/videos/best'
W,H,FPS=640,480,50
def F(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p,s)
    return ImageFont.load_default()
Fb,Fm,Fs=F(40),F(27),F(20)
# curated: (clip, EN label, CN label) — quality+variety, ordered for viewing
SEL=[
 ('7038','Walk Together & Embrace','相向而行·紧紧相拥'),
 ('7138','Greet then Hug','打招呼·拥抱'),
 ('4364','Greet by Hugging','见面·拥抱'),
 ('169','Warm Hug, Open Arms','张臂·温暖拥抱'),
 ('4699','Step Forward & Hug Tenderly','上前·温柔拥抱'),
 ('4205','Rush In & Tight Hug','冲上·紧抱'),
 ('7104','Embrace from Behind','从背后环抱'),
 ('181','Advance & Shake Hands','相向·握手'),
 ('7109','Meet, Shake Hands','相遇·握手'),
 ('4933','Bow Twice','鞠躬两次'),
 ('171','Extend Arms & Greet','伸臂·问候'),
 ('6979','Bounce In & Hold Hands','跳近·牵手'),
 ('6971','Jog Over, Grab Shoulders','慢跑·搭肩'),
 ('382','Lift Arms & Celebrate','举臂·庆祝'),
 ('2042','Embrace & Twirl','拥抱·旋转'),
 ('7123','Rush to Support Staggering','扶住踉跄的人'),
 ('3390','Catch a Collapsing Partner','接住倒下的同伴'),
 ('2123','Pull Away & Walk','拉手·离开'),
 ('7460','Two Steps & Face-to-Face Hug','上前·面对面拥抱'),
 ('6901','Embrace then Turn Together','相拥·同步转身'),
]
def card(t1,t2,n):
    im=Image.new('RGB',(W,H),(10,10,12)); d=ImageDraw.Draw(im)
    d.text((34,160),t1,fill=(255,220,60),font=Fb); d.text((34,225),t2,fill=(215,215,215),font=Fm)
    return [np.asarray(im)]*n
def banner(fr,en,cn):
    im=Image.fromarray(fr).convert('RGB'); d=ImageDraw.Draw(im)
    d.rectangle([0,0,W,50],fill=(0,0,0)); d.text((8,3),en,fill=(255,220,60),font=Fm)
    d.text((8,30),cn,fill=(185,185,185),font=Fs); return np.asarray(im)
frames=card("Dyadic Interaction Semantics","双人交互语义合集  ·  H1 物理仿真跟踪  ·  20 段",int(2.0*FPS))
kept=[]
for cid,en,cn in SEL:
    p=f'{VD}/clip_{cid}.mp4'
    if not os.path.exists(p): print('skip missing',cid); continue
    frames+=card(en,cn,int(1.0*FPS))
    for f in media.read_video(p): frames.append(banner(np.asarray(f),en,cn))
    frames+=[frames[-1]]*int(0.35*FPS); kept.append(cid)
out=f'{OUT}/dyadic_semantic_showcase.mp4'
media.write_video(out,frames,fps=FPS)
print(f"SHOWCASE {out} {len(frames)/FPS/60:.1f}min {len(kept)} clips: {kept}")
