import os,tempfile,numpy as np
import imageio_ffmpeg
_d=tempfile.mkdtemp(); os.symlink(imageio_ffmpeg.get_ffmpeg_exe(),os.path.join(_d,'ffmpeg')); os.environ['PATH']=_d+os.pathsep+os.environ['PATH']
import mediapy as media
from PIL import Image,ImageDraw,ImageFont
HQ='../data/videos/best/_hq'; OUT='../data/videos/best'; W,H,FPS=960,720,50
def F(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p,s)
    return ImageFont.load_default()
Fb,Fm,Fs=F(52),F(34),F(26)
# ordered best-first: (clip, EN, CN)
SEL=[
 ('171','Extend Arms & Embrace in Greeting','伸臂相迎·拥抱'),
 ('181','Advance & Shake Hands','相向·握手'),
 ('7460','Two Steps, Face-to-Face Hug','上前·面对面拥抱'),
 ('169','Warm Hug with Open Arms','张臂·温暖拥抱'),
 ('6901','Embrace then Turn Together','相拥·同步转身'),
 ('3390','Catch a Collapsing Partner','接住倒下的同伴'),
 ('4245','Pull Partner by the Hand','拉住对方的手'),
 ('2876','Grasp Arms & Lift','抓臂·抬起'),
 ('7535','Side-by-Side, Twist & Push','并肩·转身推'),
 ('6979','Bounce In & Hold Hands','跳近·牵手'),
 ('7138','Greet then Hug','打招呼·拥抱'),
 ('4364','Greet by Hugging','见面·拥抱'),
 ('39','Approach & Hug','走近·拥抱'),
 ('3950','Step Back, Step Forward','退步·进步'),
 ('6971','Jog Over, Grab Shoulders','慢跑·搭肩'),
 ('4001','Walk Together & Point','同行·指向远方'),
 ('7141','Point to the Distance, Partner Follows','指向远方·同伴跟随'),
 ('2018','Simultaneous Leg Kick','同步踢腿'),
 ('7104','Embrace from Behind','从背后环抱'),
 ('7123','Rush to Support a Staggering Friend','扶住踉跄的朋友'),
 ('3966','Embrace Each Other','彼此相拥'),
 ('4199','Extended Dynamic Interaction','长时动态交互'),
]
def card(t1,t2,n):
    im=Image.new('RGB',(W,H),(10,10,12)); d=ImageDraw.Draw(im)
    d.text((50,290),t1,fill=(255,220,60),font=Fb); d.text((50,375),t2,fill=(215,215,215),font=Fm)
    return [np.asarray(im)]*n
def banner(fr,en,cn):
    im=Image.fromarray(fr).convert('RGB'); d=ImageDraw.Draw(im)
    d.rectangle([0,0,W,66],fill=(0,0,0)); d.text((12,4),en,fill=(255,220,60),font=Fm); d.text((12,40),cn,fill=(185,185,185),font=Fs)
    return np.asarray(im)
frames=card("Dyadic Interaction Semantics (HD)","双人交互语义合集 · 高清 960x720 · H1 物理跟踪 · 22 段",int(2.2*FPS))
kept=[]
for cid,en,cn in SEL:
    p=f'{HQ}/clip_{cid}.mp4'
    if not os.path.exists(p): continue
    frames+=card(en,cn,int(1.0*FPS))
    for f in media.read_video(p): frames.append(banner(np.asarray(f),en,cn))
    frames+=[frames[-1]]*int(0.35*FPS); kept.append(cid)
out=f'{OUT}/dyadic_semantic_showcase_HD.mp4'
media.write_video(out,frames,fps=FPS)
print(f"HD SHOWCASE {out} {len(frames)/FPS/60:.1f}min {len(kept)} clips")
