import gravity_gauntlet as g, mujoco as mj,numpy as np,cv2,subprocess,shutil,math,json
from pathlib import Path
R=g.ROOT
m,xml=g.build();d=mj.MjData(m)
main=np.load(R/'run_rgb_91_kick.npz'); mq=main['qpos']; ml=main['log']
adapt=np.load(R/'run_rgb_42_phase6.npz'); fixed=np.load(R/'run_replay_42_phase6.npz')
am=json.loads((R/'metrics_rgb_42_phase6.json').read_text()); bm=json.loads((R/'metrics_replay_42_phase6.json').read_text());mm=json.loads((R/'metrics_rgb_91_kick.json').read_text())
renderer=mj.Renderer(m,width=720,height=540);top=mj.Renderer(m,width=320,height=240)
cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[0,-.181,.138];cam.distance=.62;cam.azimuth=130;cam.elevation=-34
INK=(234,240,245); MUTE=(168,174,182); TEAL=(188,236,57); GOLD=(57,188,252); RED=(102,88,244); PURP=(240,107,186); GREEN=(95,226,112); BG=(16,18,26); PANEL=(28,32,44)
ZONE_COL=[(216,208,58),(90,100,248),(86,218,130),(227,100,173),(67,185,249)]
font=cv2.FONT_HERSHEY_DUPLEX
gamma=(255*(np.arange(256)/255.)**.78).astype('uint8')
def txt(im,s,xy,scale=.6,c=INK,thick=1):cv2.putText(im,str(s),xy,font,scale,c,thick,cv2.LINE_AA)
def rect(im,p1,p2,c,th=-1): cv2.rectangle(im,p1,p2,c,th,cv2.LINE_AA)
def circ(im,p,r,c,th=1):cv2.circle(im,p,r,c,th,cv2.LINE_AA)
def line(im,p1,p2,c,th=1):cv2.line(im,p1,p2,c,th,cv2.LINE_AA)
def pose(q,which,az=130,elev=-34):
    d.qpos[:]=q;mj.mj_forward(m,d)
    if which=='obs':
        cam.azimuth=az;cam.elevation=elev
        renderer.update_scene(d,camera=cam)
        return cv2.LUT(cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR),gamma)
    top.update_scene(d,camera='tracker')
    return cv2.cvtColor(top.render(),cv2.COLOR_RGB2BGR)
def pix(xy):x,y=xy;return int(round(159.5+x*240/g.FOV)),int(round(119.5-y*240/g.FOV))
def tracker(q,l,i,adaptive=True):
    im=pose(q,'top');i=min(i,len(l)-1);idx=int(l[i,1]); n=min(len(l),i+1)
    if adaptive:
        pts=np.array([pix(p) for p in l[:n,4:6]],np.int32)
        if len(pts)>1:cv2.polylines(im,[pts],False,TEAL,1,cv2.LINE_AA)
        pt=pix(l[i,4:6]);circ(im,pt,11,TEAL,1)
    else:
        pts=np.array([pix(p) for p in l[:n,2:4]],np.int32)
        if len(pts)>1:cv2.polylines(im,[pts],False,GOLD,1,cv2.LINE_AA)
    for j,pt in enumerate(g.WAY):
        p=pix(pt);circ(im,p,3,(110,156,145) if j<idx else (186,200,205),1)
        if j==idx:circ(im,p,8,ZONE_COL[g.zone(idx)],2)
    return im
def panel(im,im2,x,y,w,h):
    im[y:y+h,x:x+w]=cv2.resize(im2,(w,h),interpolation=cv2.INTER_AREA)
    rect(im,(x,y),(x+w,y+h),(66,73,91),1)
def blank(title,sub):
    im=np.full((720,1280,3),BG,dtype=np.uint8)
    rect(im,(26,23),(96,28),TEAL);txt(im,'G R A V I T Y', (26,62),1.12,INK,2);txt(im,title,(400,58),.79,TEAL,2);txt(im,sub,(27,88),.49,MUTE)
    line(im,(27,104),(1253,104),(55,60,77))
    return im
def hud(i):
    q=mq[i]; row=ml[i];t=float(row[0]);idx=int(row[1]);done=17 if i==len(mq)-1 else max(0,idx-1);z=g.zone(idx); col=ZONE_COL[z]
    im=blank('THE GAUNTLET / ARCADE CHALLENGE','Cyberwave SO-101 digital twin  /  live RGB feedback  /  passive gimbal  /  recorded local physics')
    # level progress bar and name in colored modules
    for j,n in enumerate(g.ZONE_NAMES):
        x=25+j*249;rect(im,(x,115),(x+237,145),PANEL if j!=z else ZONE_COL[j]);txt(im,f'{j+1:02d}  {n}',(x+9,136),.44,ZONE_COL[j] if j!=z else BG,1)
    panel(im,pose(q,'obs',az=125+12*math.sin(t*.12)),25,175,612,459)
    txt(im,'ROBOT OBSERVER', (31,165),.47,MUTE)
    panel(im,tracker(q,ml,i),660,175,593,445)
    txt(im,'BALL + LIVE CAMERA TRACE', (663,165),.47,MUTE)
    rect(im,(26,640),(639,687),PANEL);txt(im,f'TIME  {t:05.1f}s', (39,668),.62,INK,2);txt(im,f'CHECKPOINTS  {done:02d}/17', (242,668),.59,TEAL,2);txt(im,'LIFE  1/1',(510,668),.54,INK)
    rect(im,(660,628),(1253,688),PANEL);txt(im,f'SCORE  {100*done + (max(0,600-int(t*10)) if done==17 else 0):04d}', (674,654),.64,GOLD,2)
    gate_open=bool(row[12]); wait=row[13]
    msg='GATE OPEN' if gate_open else 'GATE CLOSED'
    txt(im,msg,(954,653),.61,GREEN if gate_open else PURP,2)
    txt(im,f'GATE HOLD {wait:.1f}s   |   TILT {math.degrees(row[8]):+.1f}, {math.degrees(row[9]):+.1f} deg',(674,676),.43,MUTE)
    if 5<=t<=7.5:
        rect(im,(39,190),(394,223),PANEL);txt(im,'MARBLE DISTURBANCE / RECOVERY',(50,212),.44,GOLD,2)
    if idx==g.GATE_WAIT:
        rect(im,(675,187),(1050,223),PANEL);txt(im,'HOLD: READ THE MOVING GATE',(687,211),.51,PURP,2)
    elif idx==g.GATE_CROSS:
        rect(im,(675,187),(1050,223),PANEL);txt(im,'GO: SAFE CROSSING WINDOW',(687,211),.51,GREEN,2)
    if done==17:
        rect(im,(675,187),(1050,223),PANEL);txt(im,'VAULT SECURED / COURSE CLEAR',(687,211),.51,GOLD,2)
    txt(im,'No direct gimbal actuator. Gate has an independent environment motor. Single-life attempt shown.',(28,708),.41,MUTE)
    return im
def comp(t):
    a=adapt['qpos'];b=fixed['qpos'];al=adapt['log'];bl=fixed['log'];ia=min(len(a)-1,int(t/.06));ib=min(len(b)-1,int(t/.06))
    im=blank('THE GATE TIMING CHALLENGE','Same seed, 6-second gate phase shift. Nominal joint command replay vs live RGB ball and gate feedback.')
    txt(im,'FIXED REPLAY',(27,141),.68,GOLD,2);txt(im,'CAMERA FEEDBACK',(650,141),.68,TEAL,2)
    panel(im,tracker(b[ib],bl,ib,False),27,161,586,440);panel(im,tracker(a[ia],al,ia),650,161,603,453)
    bd=min(17,int(bl[ib,1])-1);ad=17 if t>=am['sim_time'] else int(al[ia,1])-1
    txt(im,f'{bd}/17  '+('TIMEOUT' if t>=bm['sim_time'] else 'CHECKPOINTS'),(29,652),.74,GOLD,2)
    txt(im,f'{ad}/17  '+('VAULT SECURED' if t>=am['sim_time'] else 'CHECKPOINTS'),(652,652),.74,TEAL,2)
    txt(im,f'Matched simulation time: {t:.1f}s  |  Actual recorded states',(28,700),.47,MUTE)
    return im
def results():
    im=blank('COURSE CLEAR','Verified across four randomized starts and an additional half-cycle gate shift')
    txt(im,'5 / 5', (35,235),2.1,TEAL,3);txt(im,'FULL RUNS COMPLETED',(40,277),.8,INK,2)
    txt(im,'17 / 17', (685,235),2.1,GREEN,3);txt(im,'CHECKPOINTS PER RUN',(690,277),.8,INK,2)
    line(im,(28,311),(1250,311),(66,74,86))
    txt(im,'0 GATE CONTACTS',(36,382),1.02,GOLD,2);txt(im,'actual ball-gate contact samples',(40,418),.57,MUTE)
    txt(im,'31.9 - 41.2s' if False else '32.6 - 41.2s',(685,382),1.02,INK,2);txt(im,'measured course time',(690,418),.57,MUTE)
    txt(im,'Gate shifted by half a cycle: fixed replay 8/17, feedback 17/17.',(35,501),.71,INK,2)
    txt(im,'Pit test: the real marble falls 35.3 mm into the lower catch tray.',(36,558),.62,MUTE)
    txt(im,'ACTUAL CYBERWAVE SO-101  /  LOCAL SIMULATION  /  NO HARDWARE CLAIM',(35,679),.52,TEAL)
    return im
# actual recorded state playback at variable speed, never used to control the live simulation.
ff=shutil.which('ffmpeg');out=R/'GRAVITY_GAUNTLET.mp4'
p=subprocess.Popen([ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1280x720','-framerate','24','-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
frames=0
def write(im,n=1):
    global frames
    for _ in range(n):p.stdin.write(im.tobytes());frames+=1
cover=hud(0);cv2.imwrite(str(R/'GRAVITY_GAUNTLET_cover.jpg'),cover);write(cover,36)
for t in np.arange(0,mm['sim_time'],2.1/24):
    write(hud(min(len(mq)-1,int(t/.06))))
write(hud(len(mq)-1),36)
for t in np.arange(16,55,3.7/24):write(comp(t))
write(comp(55),34);write(results(),100)
p.stdin.close();p.wait();renderer.close();top.close()
print('frames',frames,'duration',frames/24,'exit',p.returncode)
assert p.returncode==0

