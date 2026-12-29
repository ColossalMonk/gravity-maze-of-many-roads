"""Cinematic replay of the verified Living Labyrinth physical simulations."""
import gravity_living as g,numpy as np,mujoco as mj,cv2,math,json,subprocess,shutil
R=g.ROOT
m,xml=g.build();d=mj.MjData(m)
runs={k:np.load(R/f'run_{k}_42.npz') for k in ['open','closed','change']}
mets={k:json.loads((R/f'metrics_{k}_42.json').read_text()) for k in runs}
rend=mj.Renderer(m,width=960,height=620);top=mj.Renderer(m,width=400,height=300)
cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE
BG=(18,24,28);P=(37,43,48);INK=(238,245,241);MUTE=(165,184,184);TEAL=(199,236,81);GOLD=(70,204,255);PURP=(233,112,205);CYAN=(250,220,94);RED=(114,100,247)
font=cv2.FONT_HERSHEY_DUPLEX
def tx(im,s,xy,sz=.55,c=INK,th=1):cv2.putText(im,str(s),xy,font,sz,c,th,cv2.LINE_AA)
def rect(im,a,b,c,th=-1):cv2.rectangle(im,a,b,c,th,cv2.LINE_AA)
def line(im,a,b,c,th=1):cv2.line(im,a,b,c,th,cv2.LINE_AA)
def circ(im,c,r,co,th=1):cv2.circle(im,c,r,co,th,cv2.LINE_AA)
def render(q,which,look=None,az=130,el=-36,dist=.62):
    d.qpos[:]=q;mj.mj_forward(m,d)
    if which in ['tracker','lower_tracker','upper_tracker']:
        top.update_scene(d,camera=which);return cv2.cvtColor(top.render(),cv2.COLOR_RGB2BGR)
    cam.lookat[:]=[0,-.23,.14] if look is None else look;cam.azimuth=az;cam.elevation=el;cam.distance=dist
    rend.update_scene(d,camera=cam);return cv2.cvtColor(rend.render(),cv2.COLOR_RGB2BGR)
def blit(im,src,x,y,w,h):
    im[y:y+h,x:x+w]=cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA)
    rect(im,(x,y),(x+w,y+h),(75,94,92),1)
def pix(p):return(int(round(199.5+p[0]*300/g.FOV)),int(round(149.5-p[1]*300/g.FOV)))
def mapshot(q,row=None,path=None):
    im=render(q,'tracker')
    if path is not None:
        for key,w,c in [('long',g.WAY,GOLD),('short',g.SHORT,CYAN)]:
            pp=np.array([pix(x) for x in w],np.int32)
            cv2.polylines(im,[pp],False,(26,28,32),5,cv2.LINE_AA);cv2.polylines(im,[pp],False,c,2,cv2.LINE_AA)
    if row is not None:
        # Camera estimate/prediction trace marker, not ground-truth controller input.
        p=pix(row[5:7]);circ(im,p,8,CYAN if row[13] else PURP,2)
    return im
def head(t,sub):
    im=np.full((720,1280,3),BG,np.uint8);rect(im,(23,22),(90,27),TEAL)
    tx(im,'G R A V I T Y',(25,62),1.03,INK,2);tx(im,t,(345,61),.95,TEAL,2);tx(im,sub,(27,89),.48,MUTE);line(im,(25,103),(1254,103),(65,83,81));return im
def intro(az):
    im=head('LIVING LABYRINTH','One robot. Two levels. A course that physically changes.')
    q=runs['open']['qpos'][0]
    blit(im,render(q,'hero',az=az,el=-34,dist=.64),25,115,793,512)
    blit(im,mapshot(q,path=True),838,125,416,312);tx(im,'KNOWN ROUTE GRAPH / MAP OVERLAY',(840,116),.43,MUTE)
    tx(im,'CYAN: LOWER SHORTCUT',(845,469),.56,CYAN,2);tx(im,'GOLD: UPPER FAIRWAY',(845,503),.56,GOLD,2)
    tx(im,'01 / RETRACTABLE BRIDGE',(845,550),.47,INK);tx(im,'02 / TWO-LEVEL CROSSOVER',(845,578),.47,INK);tx(im,'03 / CONTACT-UNLOCKED CUP',(845,606),.47,INK);tx(im,'04 / BLIND CAMERA RECOVERY',(845,634),.47,INK)
    tx(im,'Actual Cyberwave SO-101 export, augmented local MuJoCo physics.',(27,690),.50,MUTE)
    return im
def frame(key,i):
    r=runs[key];q=r['qpos'][i];row=r['log'][i];met=mets[key];t=float(row[0]);idx=int(row[1]);mode=int(row[11]);opened=bool(row[12]);vis=bool(row[13]);lat=bool(row[14]);done=bool(i==len(r['qpos'])-1 and met['success'])
    im=head({'open':'01 / BRIDGE OPEN','closed':'02 / BRIDGE CLOSED','change':'03 / BRIDGE MOVES'}[key],'Actual recorded physics replay  /  RGB route selection and position control')
    label={0:'APPROACH FORK',1:'LOWER SHORTCUT',2:'REVERSE TO FORK',3:'UPPER FAIRWAY'}[mode]
    if key=='change' and 7.0<t<10.8:
        look=[.063,-.372,.17];az=126;el=-43;dist=.28
    elif mode==1 and idx in [5,6,7]:
        look=[.060,-.36,.158];az=125;el=-37;dist=.33
    elif mode==1 and idx in [8,9,10]:
        look=[.053,-.294,.145];az=99;el=-14;dist=.33
    elif mode==1 and idx>=11:
        look=[.111,-.239,.15];az=133;el=-24;dist=.25
    elif mode==3 and idx>=13:
        look=[-.025,-.23,.158];az=128;el=-35;dist=.43
    else:
        look=[0,-.23,.145];az=126+7*math.sin(t*.2);el=-34;dist=.60
    blit(im,render(q,'obs',look,az,el,dist),25,119,793,512)
    blit(im,mapshot(q,row,path=True),838,120,416,312);tx(im,'PRIMARY RGB / ROUTE GRAPH',(840,112),.43,MUTE)
    rect(im,(838,445),(1254,632),P)
    tx(im,label,(850,477),.58,TEAL,2);tx(im,'BRIDGE '+('ALIGNED' if opened else 'WITHDRAWN'),(850,506),.53,TEAL if opened else RED,1)
    tx(im,'LATCH '+('UNLOCKED' if lat else 'LOCKED'),(850,535),.53,GOLD if lat else MUTE,1)
    tx(im,'VISION '+('TRACKING' if vis else 'PREDICTING'),(850,564),.53,CYAN if vis else PURP,1)
    tx(im,f't={t:05.2f}s   |   ball z={row[4]*1000:+.1f}mm',(850,591),.46,INK)
    tx(im,f'CHECKPOINT {met["route_nodes"] if done else max(0,idx-1)}/{met["route_nodes"]}',(850,617),.53,INK,1)
    if mode==2:
        rect(im,(39,134),(556,173),P);tx(im,'BRIDGE WITHDRAWN / REPLAN & REVERSE',(51,161),.61,GOLD,2)
    elif key=='change' and mode==3 and t<11:
        rect(im,(39,134),(544,173),P);tx(im,'BACK AT FORK / SWITCH TO LONG ROUTE',(51,161),.57,TEAL,2)
    elif mode==1 and idx in [8,9]:
        rect(im,(39,134),(586,173),P);tx(im,'CONTROLLED DROP / UNDER THE UPPER BRIDGE',(51,161),.53,CYAN,2)
    elif not vis:
        rect(im,(39,134),(515,173),P);tx(im,'CAMERA OCCLUDED / PREDICT MOTION',(51,161),.55,PURP,2)
    elif lat:
        rect(im,(39,134),(517,173),P);tx(im,'PHYSICAL CONTACT / VAULT UNLOCKED',(51,161),.55,GOLD,2)
    if done:
        rect(im,(39,134),(520,173),P);tx(im,'GOAL CAPTURED / SAME VAULT',(51,161),.65,TEAL,2)
    tx(im,'Robot motor commands move the passive gimbal. Hazard motors are independent.',(27,682),.45,MUTE)
    return im
def result():
    im=head('THREE CONDITIONS. ONE GOAL.','Same initial seed / three actual physical simulations / no scripted ball path')
    for j,k in enumerate(['open','closed','change']):
        met=mets[k];x=27+j*418
        rect(im,(x,126),(x+400,606),P)
        tx(im,{'open':'OPEN','closed':'BLOCKED','change':'WITHDRAWN MID-RUN'}[k],(x+15,163),.59,GOLD,2)
        q=runs[k]['qpos'][-1];blit(im,mapshot(q,path=True),x+14,180,372,279)
        tx(im,f'{met["route"].upper()} ROUTE', (x+16,492),.59,TEAL,2)
        tx(im,f'{met["sim_time"]:.2f}s  |  '+('CUP' if met['success'] else 'FAILED'),(x+16,529),.66,INK,2)
        tx(im,f'{met["checkpoints"]}/{met["route_nodes"]}  |  REPLANS: {met["replans"]}', (x+16,562),.46,MUTE)
        tx(im,'CONTACT LATCH '+('OPEN' if met['gate_unlocked'] else 'CLOSED'),(x+16,591),.46,TEAL)
    tx(im,'Shortcut: actual 28mm drop + underpass. Change scenario: reverse, choose long route, finish.',(29,651),.56,INK)
    tx(im,'CYBERWAVE SO-101 / LOCAL MUJOCO / CLOSED-LOOP RGB + TILT FEEDBACK',(29,698),.47,MUTE)
    return im
ff=shutil.which('ffmpeg');out=R/'GRAVITY_LIVING_LABYRINTH.mp4';p=subprocess.Popen([ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1280x720','-framerate','24','-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE);frames=0
def write(im,n=1):
    global frames
    for _ in range(n):p.stdin.write(im.tobytes());frames+=1
def clip(key,a,b,speed):
    r=runs[key];n=len(r['qpos'])
    for t in np.arange(a,b,speed/24):write(frame(key,min(n-1,int(t/.06))))
cover=intro(127);cv2.imwrite(str(R/'GRAVITY_LIVING_LABYRINTH_cover.jpg'),cover)
for az in np.linspace(108,154,73):write(intro(az))
clip('open',6.4,mets['open']['sim_time'],1.05);write(frame('open',len(runs['open']['qpos'])-1),28)
clip('closed',6.6,9.4,1.05);write(frame('closed',len(runs['closed']['qpos'])-1),30)
clip('change',6.5,10.5,.72);clip('change',10.5,mets['change']['sim_time'],1.70);write(frame('change',len(runs['change']['qpos'])-1),35)
write(result(),96)
p.stdin.close();p.wait();rend.close();top.close();print('frames',frames,'duration',frames/24,'exit',p.returncode);assert p.returncode==0

