import os,tempfile,numpy as np
import imageio_ffmpeg
_d=tempfile.mkdtemp(); os.symlink(imageio_ffmpeg.get_ffmpeg_exe(),os.path.join(_d,'ffmpeg')); os.environ['PATH']=_d+os.pathsep+os.environ['PATH']
import mediapy as media
from PIL import Image,ImageDraw,ImageFont
V='mjlab_motions/dyadic_montage_v16'; HQ='../data/videos/best/_hq'; OUT='../data/videos/best'; W,H,FPS=640,480,50
def Fn(s):
    for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc","/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p,s)
    return ImageFont.load_default()
Fb,Fm,Fs=Fn(38),Fn(26),Fn(20)
# easiest-first (low leg motion), clear simple interactions: (clip, EN, CN)
SEL=[
 ('6984','Hold the Mic for a Singer','为歌者持麦'),
 ('4245','Take Partner’s Hand','牵起对方的手'),
 ('5905','Face Partner & Gesture','面对面·手势'),
 ('2630','Exchange Hand Gestures','手势交流'),
 ('7535','Side-by-Side Nudge','并肩·轻推'),
 ('6920','Swing Hand, Partner Responds','挥手·对方回应'),
 ('3587','Rest a Hand on the Shoulder','搭手在肩上'),
 ('6675','Step Forward & Reach','上前·伸手'),
 ('6427','Sidestep & Gesture','侧步·手势'),
 ('6430','Step In & Interact','迈入·互动'),
 ('169','Open-Arm Hug (light)','张臂·轻拥'),
 ('1025','Notice & Approach','注意到·走近'),
]
def card(t1,t2,n):
    im=Image.new('RGB',(W,H),(10,10,12)); d=ImageDraw.Draw(im)
    d.text((36,175),t1,fill=(120,220,255),font=Fb); d.text((36,235),t2,fill=(210,210,210),font=Fm); return [np.asarray(im)]*n
def ban(fr,en,cn):
    if fr.shape[1]!=W: fr=np.asarray(Image.fromarray(fr).resize((W,H)))
    im=Image.fromarray(fr).convert('RGB'); d=ImageDraw.Draw(im)
    d.rectangle([0,0,W,50],fill=(0,0,0)); d.text((8,3),en,fill=(120,220,255),font=Fm); d.text((8,30),cn,fill=(185,185,185),font=Fs); return np.asarray(im)
frames=card("H1-Friendly Simple Interactions","H1 易学 · 简单交互合集 (站定 + 上肢主导)",int(2.0*FPS))
kept=[]
for c,en,cn in SEL:
    src=f'{HQ}/clip_{c}.mp4' if os.path.exists(f'{HQ}/clip_{c}.mp4') else f'{V}/clip_{c}.mp4'
    if not os.path.exists(src): continue
    frames+=card(en,cn,int(1.0*FPS))
    for f in media.read_video(src): frames.append(ban(np.asarray(f),en,cn))
    frames+=[frames[-1]]*int(0.35*FPS); kept.append(c)
out=f'{OUT}/dyadic_easy_showcase.mp4'; media.write_video(out,frames,fps=FPS)
print(f"EASY SHOWCASE {out} {len(frames)/FPS/60:.1f}min {len(kept)} clips: {kept}")
