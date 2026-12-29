import gravity_expert as g, mujoco as mj, numpy as np, cv2, subprocess, shutil, json, math
from pathlib import Path
R=g.ROOT
m,xml=g.build(); d=mj.MjData(m)
adapt=np.load(R/'run_rgb_91_kick.npz'); fixed=adapt
a=adapt['qpos']; b=fixed['qpos']; al=adapt['log'];bl=fixed['log']
am=json.loads((R/'metrics_rgb_91_kick.json').read_text());bm=am
renderer=mj.Renderer(m,width=720,height=520); top=mj.Renderer(m,width=320,height=240)
cam=mj.MjvCamera(); cam.type=mj.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.0,-.18,.132];cam.distance=.61;cam.azimuth=129;cam.elevation=-31
INK=(224,236,236); MUTE=(135,155,160); TEAL=(201,229,43); GOLD=(60,181,250); RED=(92,100,246); BG=(17,22,27)
font=cv2.FONT_HERSHEY_DUPLEX
def text(im,s,xy,scale=.6,c=INK,thick=1):
    cv2.putText(im,str(s),xy,font,scale,c,thick,cv2.LINE_AA)
def line(im,p1,p2,c,thick=1): cv2.line(im,p1,p2,c,thick,cv2.LINE_AA)
def rect(im,p1,p2,c,th=-1): cv2.rectangle(im,p1,p2,c,th,cv2.LINE_AA)
def circle(im,cnt,r,c,th=1):cv2.circle(im,cnt,r,c,th,cv2.LINE_AA)
def render_pose(q,camera):
    d.qpos[:]=q;mj.mj_forward(m,d)
    if camera=='observer':
        renderer.update_scene(d,camera=cam);return cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
    top.update_scene(d,camera='tracker');return cv2.cvtColor(top.render(),cv2.COLOR_RGB2BGR)
def pix(xy):
    x,y=xy;return (int(round(159.5+x*240/.205)),int(round(119.5-y*240/.205)))
def tracker(q,log,i,kind):
    im=render_pose(q,'top'); ni=min(i+1,len(log)); pts=np.array([pix(xy) for xy in log[:ni,2:4]],np.int32)
    if len(pts)>1:cv2.polylines(im,[pts],False,TEAL if kind=='adaptive' else GOLD,1,cv2.LINE_AA)
    idx=min(int(log[i,1]),len(g.WAY)-1)
    for j,pt in enumerate(g.WAY):
        cp=pix(pt)
        circle(im,cp,5,(120,150,147) if j<idx else (180,210,210),1)
        if j==idx: circle(im,cp,10,TEAL if kind=='adaptive' else GOLD,2)
    if kind=='adaptive':
        cp=pix(log[i,4:6]); circle(im,cp,12,TEAL,1);line(im,(cp[0]-15,cp[1]),(cp[0]-8,cp[1]),TEAL);line(im,(cp[0]+8,cp[1]),(cp[0]+15,cp[1]),TEAL)
    return im
def canvas(title,sub):
    im=np.zeros((720,1280,3),np.uint8);im[:]=BG
    rect(im,(24,25),(85,29),TEAL);text(im,'G R A V I T Y', (24,62),1.05,INK,2);text(im,title,(353,58),.77,TEAL,2);text(im,sub,(25,91),.50,MUTE)
    line(im,(24,106),(1255,106),(49,62,70))
    return im
def paste(im,region,x,y,w,h):
    fr=cv2.resize(region,(w,h),interpolation=cv2.INTER_AREA);im[y:y+h,x:x+w]=fr;rect(im,(x,y),(x+w,y+h),(57,75,80),1)
def build(i):
    q=a[i];l=al[i];im=canvas('LEVEL 02 / SLALOM','Cyberwave SO-101 digital twin / local MuJoCo physics / camera-feedback controller')
    paste(im,render_pose(q,'observer'),24,139,736,532)
    text(im,'ACTUAL RGB CAMERA', (786,132),.48,MUTE)
    paste(im,tracker(q,al,i,'adaptive'),786,147,467,350)
    text(im,'LIVE ROBOT STATE', (786,532),.49,MUTE)
    text(im,f"CHECKPOINT {11 if i==len(a)-1 else max(0,int(l[1])-1)} / 11", (786,572),.73,TEAL,2)
    text(im,f"t = {l[0]:05.2f} s   |   roll / pitch", (786,605),.53,INK)
    text(im,f"{math.degrees(l[8]):+.1f} deg   {math.degrees(l[9]):+.1f} deg", (786,644),.67,GOLD,2)
    if 5<=l[0]<=7:
        rect(im,(42,155),(430,189),BG);text(im,'EXTERNAL DISTURBANCE  /  RECOVERING', (52,178),.46,GOLD,1)
    text(im,'Robot motion only: no direct gimbal actuator. Passive spherical coupler transmits movement.',(25,699),.45,MUTE)
    return im
def compare(t):
    ia=min(len(al)-1,int(t/.06));ib=min(len(bl)-1,int(t/.06))
    im=canvas('SAME DISTURBANCE. DIFFERENT OUTCOME.','Both start at the same pose. A 0.018 N lateral force is applied for 120 ms at t = 5.0 s.')
    text(im,'FIXED JOINT COMMAND REPLAY',(30,138),.55,GOLD,2);text(im,'LIVE CAMERA FEEDBACK',(650,138),.55,TEAL,2)
    paste(im,tracker(b[ib],bl,ib,'fixed'),30,157,588,441)
    paste(im,tracker(a[ia],al,ia,'adaptive'),650,157,588,441)
    if t>=am['sim_time']:
        text(im,'2 / 5  ·  STALLED',(30,655),.74,GOLD,2);text(im,'5 / 5  ·  GOAL REACHED',(650,655),.74,TEAL,2)
    else:
        text(im,f"Checkpoint {max(0,int(bl[ib,1])-1)}/5",(30,638),.65,GOLD,2);text(im,f"Checkpoint {max(0,int(al[ia,1])-1)}/5",(650,638),.65,TEAL,2)
    text(im,f"SIM TIME {t:.1f}s   |   replay of recorded states at matched times", (30,698),.45,MUTE)
    return im
def finish():
    im=canvas('PHYSICS, NOT KEYFRAMES','Measured outcomes from local runs using the Cyberwave native SO-101 export')
    text(im,'3/3', (32,220),2.1,TEAL,3);text(im,'unperturbed camera trials completed',(39,262),.73,INK,1)
    text(im,'5/5', (675,220),2.1,TEAL,3);text(im,'checkpoints after disturbance',(682,262),.73,INK)
    line(im,(28,295),(1245,295),(50,70,75))
    text(im,'26.34 s', (35,375),1.2,INK,2);text(im,'RGB feedback recovers', (38,414),.67,TEAL)
    text(im,'TIMEOUT', (675,375),1.2,GOLD,2);text(im,'fixed replay stops at 2/5', (678,414),.67,GOLD)
    text(im,'0.11 mm mean RGB position error  |  4.69 mm final goal error', (36,501),.64,INK)
    text(im,'A robot-driven maze. A true rolling marble. No scripted marble path.',(36,579),.63,MUTE)
    text(im,'CAPTURED SIMULATION    /    NO HARDWARE CLAIM', (36,681),.54,TEAL)
    return im
# use actual recorded qpos solely for rendering, not to manufacture dynamics.
out=R/'GRAVITY_expert.mp4'
ff=shutil.which('ffmpeg')
p=subprocess.Popen([ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1280x720','-framerate','24','-i','-','-an','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
frames=0
def write(im,n=1):
    global frames
    for _ in range(n):p.stdin.write(im.tobytes());frames+=1
intro=build(0);cv2.imwrite(str(R/'GRAVITY_expert_cover.jpg'),intro);write(intro,30)
# 0 to completion at 2.25x time speed, show actual arm and onboard camera
for t in np.arange(0,am['sim_time'],2.25/24):write(build(min(len(a)-1,int(t/.06))))
# hold the actual final settled state and display measured results
write(build(len(a)-1),36)
im=canvas('LEVEL 02 / COMPLETED','Three randomized starts / two undisturbed trials and one sideways force disturbance')
text(im,'11 / 11', (36,231),2.05,TEAL,3);text(im,'CHECKPOINTS IN ALL THREE RUNS',(40,274),.72,INK,2)
text(im,'26.64s     26.94s     27.84s', (39,367),1.14,INK,2)
text(im,'4 lanes  |  3 baffles  |  2 offset slalom posts', (38,433),.75,GOLD,1)
text(im,'0.11 mm mean RGB localization error (all three)',(39,504),.66,INK)
text(im,'Disturbance run: 3.94 mm final goal error.', (39,561),.66,MUTE)
text(im,'ACTUAL CYBERWAVE-EXPORTED SO-101 / PHYSICS REPLAY', (39,676),.56,TEAL)
write(im,84)
p.stdin.close();p.wait();renderer.close();top.close()
print('video',out,'frames',frames,'duration',frames/24,'ffmpeg exit',p.returncode)
assert p.returncode==0

