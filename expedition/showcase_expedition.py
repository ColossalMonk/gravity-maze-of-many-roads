"""Cinematic replay of the actual Cosmic Links SO-101 simulation, no invented object motion."""
import gravity_expedition as g,numpy as np,mujoco as mj,cv2,math,json,subprocess,shutil
from pathlib import Path
R=g.ROOT
m,xml=g.build();d=mj.MjData(m)
trial=np.load(R/'run_42.npz');q=trial['qpos'];log=trial['log'];met=json.loads((R/'metrics_42.json').read_text())
tests=[json.loads((R/x).read_text()) for x in ['metrics_42.json','metrics_7.json','metrics_91_kick.json','metrics_123.json']]
replayfile=R/'metrics_42_phase3.14159_replay.json';adaptfile=R/'metrics_42_phase3.14159.json'
if replayfile.exists() and adaptfile.exists():
    rm=json.loads(replayfile.read_text());am=json.loads(adaptfile.read_text())
else:rm=am=None
rend=mj.Renderer(m,width=960,height=620);top=mj.Renderer(m,width=360,height=270)
cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE
board=g.id(m,mj.mjtObj.mjOBJ_BODY,'board');ball=g.id(m,mj.mjtObj.mjOBJ_BODY,'marble')
BG=(19,24,27);P=(34,42,44);INK=(240,246,238);MUTE=(169,188,182);GREEN=(134,239,101);GOLD=(69,203,255);CYAN=(239,220,66);PURP=(240,131,209)
ZCOL=[(146,229,109),(75,191,255),(242,218,84),(240,170,160),(236,125,209),(103,235,143)]
font=cv2.FONT_HERSHEY_DUPLEX
def tx(im,s,xy,sz=.55,col=INK,th=1):cv2.putText(im,str(s),xy,font,sz,col,th,cv2.LINE_AA)
def rect(im,a,b,c,th=-1):cv2.rectangle(im,a,b,c,th,cv2.LINE_AA)
def circ(im,p,r,c,th=1):cv2.circle(im,p,r,c,th,cv2.LINE_AA)
def line(im,a,b,c,th=1):cv2.line(im,a,b,c,th,cv2.LINE_AA)
def get(qp,which,az=130,elev=-39,dist=.52,look=None):
    d.qpos[:]=qp;mj.mj_forward(m,d)
    if which=='top':
        top.update_scene(d,camera='tracker');return cv2.cvtColor(top.render(),cv2.COLOR_RGB2BGR)
    cam.lookat[:]=np.array([0,-.235,.15]) if look is None else look
    cam.distance=dist;cam.azimuth=az;cam.elevation=elev
    rend.update_scene(d,camera=cam);return cv2.cvtColor(rend.render(),cv2.COLOR_RGB2BGR)
def blit(im,src,x,y,w,h):
    im[y:y+h,x:x+w]=cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA);rect(im,(x,y),(x+w,y+h),(75,94,79),1)
def pix(xy):return (int(round(179.5+xy[0]*270/g.FOV)),int(round(134.5-xy[1]*270/g.FOV)))
def mapview(qp,l,i):
    im=get(qp,'top');i=min(i,len(l)-1);idx=int(l[i,1])
    pts=np.array([pix(x) for x in l[:i+1,5:7]],np.int32)
    if len(pts)>1:cv2.polylines(im,[pts],False,(10,27,27),4,cv2.LINE_AA);cv2.polylines(im,[pts],False,GOLD,2,cv2.LINE_AA)
    circ(im,pix(l[i,5:7]),10,CYAN,2)
    if idx<g.N:circ(im,pix(g.WAY[idx]),7,(230,235,235),2)
    return im
def head(im,sub='MINI-GOLF / PHYSICAL AI'):
    rect(im,(22,22),(82,27),GREEN);tx(im,'G R A V I T Y', (24,61),1.04,INK,2);tx(im,'COSMIC EXPEDITION', (354,60),1.04,GREEN,2)
    tx(im,sub,(26,88),.48,MUTE);line(im,(25,102),(1253,102),(74,92,78))
def intro(az):
    im=np.full((720,1280,3),BG,dtype=np.uint8);head(im,'A robot-driven miniature golf park  /  Cyberwave SO-101  /  real simulated contact physics')
    shot=get(q[0],'hero',az=az,elev=-35,dist=.63,look=[0,-.23,.147])
    blit(im,shot,25,114,860,555)
    tx(im,'NEW HAZARDS',(915,153),.65,INK,2)
    for k,n in enumerate(['4 ARCHWAYS','5 FLOOR CUTOUTS','2 NARROW BRIDGES','EXPOSED DROP-OFFS','6 NEW PEGS','WINDMILL + CUP']):
        y=196+k*66;rect(im,(913,y-19),(920,y+8),ZCOL[k]);tx(im,f'{k+1:02d}',(935,y),.55,ZCOL[k],2);tx(im,n,(974,y),.49,INK,1)
    tx(im,'ARCHWAYS / OPEN CUTOUTS / EXPOSED BRIDGES / STALL RECOVERY',(27,700),.47,GOLD)
    return im
def runframe(i):
    row=log[i];t=float(row[0]);idx=int(row[1]);st=g.zone(idx);done=g.N if i==len(q)-1 and met['success'] else max(0,idx-1)
    im=np.full((720,1280,3),BG,dtype=np.uint8);head(im,'Live RGB ball & blade tracking  /  tilt-encoder correction  /  actual recorded simulation')
    for j,name in enumerate(g.NAMES):
        x=25+j*205;rect(im,(x,113),(x+198,143),ZCOL[j] if j==st else P);tx(im,f'{j+1:02d} {name}',(x+8,134),.40,BG if j==st else ZCOL[j],1)
    # Cinematic camera: wide at tee, close around actual course, close-up at final cup.
    if st==0:
        look=[-.025,-.285,.145];az=132;dist=.55;el=-36
    elif st==1:
        look=[.060,-.347,.158];az=111;dist=.35;el=-46
    elif st==2:
        look=[.008,-.300,.158];az=116;dist=.36;el=-39
    elif st==3:
        look=[-.085,-.257,.158];az=147;dist=.33;el=-37
    elif st==4:
        look=[.005,-.236,.167];az=128;dist=.34;el=-43
    else:
        look=[.105,-.234,.152];az=138;dist=.255;el=-39
    blit(im,get(q[i],'obs',az=az,elev=el,dist=dist,look=look),25,158,793,512)
    blit(im,mapview(q[i],log,i),837,165,416,312);tx(im,'CALIBRATED RGB / ROUTE TRACE',(842,158),.43,MUTE)
    rect(im,(837,490),(1253,668),P)
    tx(im,f'{done:02d}/{g.N}  CHECKPOINTS',(852,524),.78,GREEN,2)
    tx(im,f'TIME {t:05.1f}s  |  ZONE {st+1}/6',(854,552),.52,INK,1)
    tx(im,f'TILT {math.degrees(row[9]):+.1f} / {math.degrees(row[10]):+.1f} deg',(853,585),.52,CYAN)
    safe=bool(row[12])
    tx(im,'WINDMILL WINDOW: '+('CLEAR' if safe else 'BLOCKED'),(852,614),.44,GREEN if safe else PURP,1)
    tx(im,f'HOLD {row[13]:.1f}s  |  BALL Z {row[4]*1000:.1f} mm',(852,644),.46,MUTE)
    if len(row)>14 and bool(row[14]):
        rect(im,(39,174),(508,214),P);tx(im,'STALL DETECTED / BACK OFF + RECENTER',(51,201),.50,GOLD,2)
    elif idx==g.WAIT:
        rect(im,(39,174),(429,214),P);tx(im,'WAIT / WATCH THE ROTATING BLADE',(51,201),.5,PURP,2)
    elif idx==g.CROSS:
        rect(im,(39,174),(429,214),P);tx(im,'GO / CROSS THE OBSERVED WINDOW',(51,201),.5,GREEN,2)
    elif idx==g.BRIDGE:
        rect(im,(39,174),(430,214),P);tx(im,'EXPOSED SKY BRIDGE / STAY CENTERED',(51,201),.49,CYAN,2)
    if done==g.N:
        rect(im,(39,174),(430,214),P);tx(im,'HOLE IN! / BALL CAPTURED',(51,201),.65,GOLD,2)
    tx(im,'Physics replay. Mechanical linkage transmits robot motion; the rotor has a separate hazard motor.',(27,704),.45,MUTE)
    return im
def cup(i):
    im=np.full((720,1280,3),BG,dtype=np.uint8);head(im,'THE FINAL PUTT / slow-motion replay of the real marble dropping into its cup')
    blit(im,get(q[i],'cup',az=135,elev=-30,dist=.17,look=[.111,-.234,.15]),25,118,880,566)
    tx(im,'RECESSED CUP',(934,180),.67,GOLD,2)
    tx(im,'28 mm opening',(935,225),.52,INK);tx(im,'26 mm depth',(935,258),.52,INK)
    tx(im,f'BALL Z',(934,342),.58,MUTE);tx(im,f'{log[i,4]*1000:.1f} mm',(935,397),1.05,GREEN,2)
    tx(im,'Gravity, not a', (936,477),.52,INK);tx(im,'scripted goal snap.',(936,510),.52,INK)
    return im
drop=np.load(R/'validation_dune_open_notch.npz');dval=json.loads((R/'hazard_validation.json').read_text())['dune_open_notch']
def dropframe(i):
    im=np.full((720,1280,3),BG,dtype=np.uint8);head(im,'HAZARD TEST / separate physical trial, initially above the open cutout')
    qp=drop['qpos'][i];xyz=drop['xyz'][i]
    look=g.CENTER+np.array([.110,-.074,.006])
    blit(im,get(qp,'drop',az=124,elev=-24,dist=.195,look=look),25,118,825,535)
    blit(im,get(qp,'top'),874,123,370,278)
    tx(im,'NO HIDDEN FLOOR',(879,448),.65,GOLD,2);tx(im,f'BALL Z {xyz[2]*1000:+.1f} mm',(879,492),.61,CYAN,2)
    tx(im,f'{dval["drop_mm"]:.1f} mm total fall',(879,533),.54,INK)
    tx(im,'A real gap and catch tray.',(879,568),.49,INK)
    tx(im,'Deliberate initial condition; only physics steps after release.',(27,695),.46,MUTE)
    return im
def finale():
    im=np.full((720,1280,3),BG,dtype=np.uint8);head(im,'VERIFIED EXPEDITION / actual simulator trajectories')
    good=sum(bool(t['success']) for t in tests)
    tx(im,f'{good}/4',(38,220),2.0,GREEN,3);tx(im,'RANDOMIZED TEE & ROTOR TRIALS',(41,264),.72,INK,2)
    tx(im,'16/16' if good==4 else '16 TARGETS',(680,220),1.8,GOLD,3);tx(im,'CHECKPOINTS PER COMPLETE RUN',(687,264),.66,INK,2)
    line(im,(29,289),(1246,289),(72,93,80))
    for i,t in enumerate(tests):
        y=333+i*49;tx(im,f'SEED {t["seed"]}'+('  /  DISTURBANCE' if t.get('disturbance') else ''),(39,y),.59,INK);tx(im,f'{t["checkpoints"]}/16   {t["sim_time"]:.2f} s   '+('CUP' if t['success'] else 'FAILED'),(690,y),.62,GREEN if t['success'] else GOLD,2)
    tx(im,'Same course / seed 7: before recentering stalled at 10/16.', (38,551),.61,CYAN,1)
    tx(im,'With camera-based back-off and recentering: 16/16.', (38,583),.61,GREEN,1)
    tx(im,'CYBERWAVE SO-101 EXPORT / LOCAL MUJOCO / CAMERA + TILT FEEDBACK',(38,678),.53,MUTE)
    return im
ff=shutil.which('ffmpeg');out=R/'GRAVITY_EXPEDITION.mp4';p=subprocess.Popen([ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1280x720','-framerate','24','-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE);frames=0
def write(im,n=1):
    global frames
    for _ in range(n):p.stdin.write(im.tobytes());frames+=1
cover=intro(128);cv2.imwrite(str(R/'GRAVITY_COSMIC_LINKS_cover.jpg'),cover)
for a in np.linspace(104,157,80):write(intro(a))
for t in np.arange(0,met['sim_time'],1.35/24):write(runframe(min(len(q)-1,int(t/.06))))
write(runframe(len(q)-1),32)
for t in np.arange(max(0,met['sim_time']-1.4),met['sim_time'],.40/24):write(cup(min(len(q)-1,int(t/.06))))
write(cup(len(q)-1),24)
for i in np.linspace(0,len(drop['qpos'])-1,65).astype(int):write(dropframe(i))
write(dropframe(len(drop['qpos'])-1),24);write(finale(),96)
p.stdin.close();p.wait();rend.close();top.close();print('video',frames,'duration',frames/24,'exit',p.returncode);assert p.returncode==0
