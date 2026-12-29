"""Replay verified maze trajectories; camera view + route network + contact objectives."""
import gravity_maze as g, numpy as np,mujoco as mj,cv2,math,json,subprocess,shutil
R=g.ROOT;m,_=g.build();d=mj.MjData(m)
met=json.loads((R/'metrics_42.json').read_text());r=np.load(R/'run_42.npz');N=len(r['qpos']);T=float(met['sim_time'])
hero=mj.Renderer(m,width=960,height=620);top=mj.Renderer(m,width=400,height=300)
cam=mj.MjvCamera();cam.type=mj.mjtCamera.mjCAMERA_FREE
BG=(16,21,29);P=(30,40,48);INK=(231,246,249);MUTE=(145,174,187);GOLD=(55,181,249);CYAN=(250,224,89);TEAL=(139,232,85);VIO=(235,132,214);RED=(99,96,240)
font=cv2.FONT_HERSHEY_DUPLEX
def tx(im,s,xy,sz=.52,c=INK,th=1):cv2.putText(im,str(s),xy,font,sz,c,th,cv2.LINE_AA)
def rect(im,a,b,c,th=-1):cv2.rectangle(im,a,b,c,th,cv2.LINE_AA)
def line(im,a,b,c,th=1):cv2.line(im,a,b,c,th,cv2.LINE_AA)
def circ(im,a,r,c,th=-1):cv2.circle(im,a,r,c,th,cv2.LINE_AA)
def blit(im,src,x,y,w,h):
    im[y:y+h,x:x+w]=cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA);rect(im,(x,y),(x+w,y+h),(61,82,96),1)
def render(q,which,az=136,el=-35,dist=.62,look=None):
    d.qpos[:]=q;mj.mj_forward(m,d)
    if which=='top':top.update_scene(d,camera='tracker');return cv2.cvtColor(top.render(),cv2.COLOR_RGB2BGR)
    cam.lookat[:]=[0,-.245,.151] if look is None else look;cam.azimuth=az;cam.elevation=el;cam.distance=dist
    hero.update_scene(d,camera=cam);return cv2.cvtColor(hero.render(),cv2.COLOR_RGB2BGR)
def head(title,subtitle):
    im=np.full((720,1280,3),BG,np.uint8);rect(im,(25,20),(105,26),TEAL);tx(im,'G R A V I T Y',(25,62),1.1,INK,2);tx(im,title,(340,62),.9,CYAN,2);tx(im,subtitle,(28,91),.48,MUTE);line(im,(25,102),(1255,102),(55,78,88));return im
def pxy(v):return (int(round(200+v[0]*1160)),int(round(132-v[1]*1160)))
def mapview(idx,obs=None):
    im=np.full((265,400,3),(23,31,40),np.uint8)
    for z in [0,1]:
        for a,b in g.EDGES:
            pa,pb=g.P[a],g.P[b];isup=max(pa[2],pb[2])>.001
            if isup!=bool(z):continue
            ca=GOLD if isup and pa[1]<0 else CYAN if isup else (75,100,118)
            line(im,pxy(pa),pxy(pb),(12,17,23),10);line(im,pxy(pa),pxy(pb),ca,5)
    for j,(a,b) in enumerate(zip(g.ROUTE,g.ROUTE[1:])):
        if j>=idx-1:break
        line(im,pxy(g.P[a]),pxy(g.P[b]),TEAL,2)
    for k,xyz in g.P.items():
        if k.endswith('o'):continue
        p=pxy(xyz);circ(im,p,4,(174,179,178))
        if k in g.TARGETS:
            circ(im,p,9,(33,40,48));circ(im,p,8,GOLD if k=='RS' else CYAN if k=='LN' else VIO if k=='D' else TEAL,2)
            tx(im,{'RS':'A','LN':'B','D':'C','R0':'D','R1':'E'}[k],(p[0]-4,p[1]+4),.34,INK,1)
    if obs is not None:circ(im,pxy(obs),6,RED);circ(im,pxy(obs),9,INK,1)
    return im
def stage(idx):
    if idx<=1:return '01 / ENTER THE NETWORK'
    if idx<=4:return '02 / AMBER SKYBRIDGE'
    if idx<=5:return '03 / WINDMILL CORRIDOR'
    if idx<=8:return '04 / AZURE SKYBRIDGE'
    if idx<=11:return '05 / BLIND UNDERPASS'
    if idx<=13:return '06 / REBOUND CUL-DE-SAC'
    if idx<=14:return '07 / SECOND UNDERPASS'
    if idx<=16:return '08 / JADE CHECKPOINT'
    return '09 / FINAL WINDMILL & EXIT'
def intro(az):
    im=head('MAZE OF MANY ROADS','A robot-controlled miniature world: two levels, five targets, no shortcut drops.')
    blit(im,render(r['qpos'][0],'hero',az=az,el=-32,dist=.61),25,118,788,507)
    tx(im,'CONNECTED ROUTE NETWORK',(838,119),.45,MUTE);blit(im,mapview(1),838,130,416,276)
    for i,(s,c) in enumerate([('AMBER + AZURE / TWIN OVERPASSES',GOLD),('TWO ROTATING SWEEPERS',VIO),('BLIND CROSSINGS / DEAD END',CYAN),('CONTACT TARGETS / BANK REBOUND',TEAL)]):tx(im,s,(846,451+i*38),.48,c,1)
    tx(im,'16 graph vertices  /  19 physical edges  /  4 independent loops',(29,665),.53,INK);tx(im,'Cyberwave native SO-101 asset + locally augmented MuJoCo simulation',(29,694),.45,MUTE);return im
def frame(i):
    i=min(N-1,i);row=r['log'][i];q=r['qpos'][i];idx=int(row[1]);t=float(row[0]);prim=bool(row[11]);seen=bool(row[12]);count=int(row[13]);obs=row[5:7]
    im=head('MAZE OF MANY ROADS','Recorded physics replay  /  camera-based control  /  passive two-axis gimbal')
    if idx in [2,3,4,6,7,8]:look=[0,-.315+.5*(g.P[g.ROUTE[idx]][1]+g.P[g.ROUTE[idx-1]][1]),.157];az=127 if idx<=4 else 52;el=-25;dist=.48
    elif idx in [11,14]:look=[.005,-.315,.146];az=110;el=-17;dist=.36
    elif idx in [12,13]:look=[.045,-.315,.15];az=113;el=-34;dist=.35
    else:look=[0,-.245,.145];az=124+9*math.sin(t*.17);el=-36;dist=.60
    blit(im,render(q,'hero',az=az,el=el,dist=dist,look=look),25,119,788,507)
    rect(im,(39,131),(603,169),P);tx(im,stage(idx),(51,158),.64,CYAN,2)
    blit(im,mapview(idx,obs),838,119,416,276)
    rect(im,(838,410),(1254,625),P);tx(im,'CONTACT OBJECTIVES  '+str(count)+'/5',(850,437),.6,TEAL,2)
    for j,(name,label) in enumerate([('RS','A | AMBER STATION'),('LN','B | AZURE STATION'),('D','C | REBOUND WALL'),('R0','D | JADE STATION'),('R1','E | EXIT')]):
        hit=name in met['target_contacts'] and met['target_contacts'][name]<=t
        circ(im,(857,458+j*23),5,TEAL if hit else (88,93,105));tx(im,label,(871,463+j*23),.46,INK if hit else MUTE)
    tx(im,'VISION '+('PRIMARY RGB' if prim else 'UNDER-DECK CAM' if seen else 'PREDICTING'),(850,591),.47,CYAN if prim else VIO);tx(im,f'T {t:05.2f}s  |  NODE {min(idx,len(g.ROUTE)-1)}/{len(g.ROUTE)-1}',(850,613),.43,MUTE)
    if not prim:
        rect(im,(38,580),(616,613),P);tx(im,'PRIMARY CAMERA BLOCKED / OCCLUSION RECOVERY',(49,603),.48,VIO,1)
    bt=(met.get('bounce') or {}).get('t',-99)
    if bt-.35<t<bt+1.1:
        rect(im,(38,580),(610,613),P);tx(im,'ELASTIC BUMPER CONTACT / BALL REVERSES',(49,603),.53,GOLD,2)
    tx(im,'Red marble is a simulated rigid body. Robot tilts the board; obstacle motors rotate independently.',(29,665),.48,INK)
    tx(im,'Graph overlay depicts known topology, not an inferred map. Green trace = visited route.',(29,694),.44,MUTE);return im
def result():
    im=head('MISSION '+('COMPLETE' if met['success'] else 'TEST REPORT'),'Measured physical simulation / no scripted marble trajectory')
    blit(im,render(r['qpos'][-1],'hero',az=118,el=-37,dist=.60),25,119,788,507)
    rect(im,(838,119),(1254,626),P)
    tx(im,f"{len(met['target_contacts'])}/5 TARGET CONTACTS",(851,163),.66,TEAL,2);tx(im,f"{met['reached_nodes']}/{met['route_edges']} ROUTE EDGES",(851,205),.61,INK,2)
    tx(im,f"{met['sim_time']:.2f}s SIMULATED TIME",(851,244),.61,INK,2);tx(im,f"{met['blind_frames']} PRIMARY BLIND FRAMES",(851,283),.50,VIO,1)
    tx(im,f"{met['under_camera_frames']} UNDER-DECK RGB FRAMES",(851,317),.48,CYAN,1)
    b=met.get('bounce') or {};tx(im,'PHYSICAL REBOUND',(851,365),.54,GOLD,2)
    if b:tx(im,f"{b['in_vx']*1000:+.0f} to {b['min_vx']*1000:+.0f} mm/s vx",(851,402),.52,INK)
    tx(im,'WINDMILL CONTACT STEPS',(851,447),.50,VIO,1);tx(im,str(met['rotor_contact_steps']),(851,483),.66,INK,2)
    tx(im,'CAMERA TRACKING ERROR',(851,526),.50,CYAN);tx(im,f"{met['tracker_error_mm']:.2f} mm mean",(851,560),.65,INK,2)
    tx(im,'Multi-objective route planning + visual feedback + rigid-body contact physics.',(29,662),.54,INK)
    tx(im,'Native Cyberwave model, local MuJoCo simulation. One recorded trial shown.',(29,694),.46,MUTE);return im
ff=shutil.which('ffmpeg');out=R/'GRAVITY_MAZE_OF_MANY_ROADS.mp4';p=subprocess.Popen([ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','1280x720','-framerate','24','-i','-','-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
frames=0
def write(im,n=1):
    global frames
    for j in range(n):p.stdin.write(im.tobytes());frames+=1
cv2.imwrite(str(R/'GRAVITY_MAZE_cover.jpg'),intro(131))
for az in np.linspace(111,143,48):write(intro(az))
# This is an actual replay. Speed up transit, slow down the rebound and difficult bridge crossings.
bt=(met.get('bounce') or {}).get('t',-99);t=0.
while t<min(T,float(r['log'][-1,0])):
    write(frame(int(t/.06)));t+= (0.72 if bt-.5<t<bt+.9 else 1.15)/24
write(result(),96)
p.stdin.close();p.wait();hero.close();top.close();print('rendered',frames,'frames',frames/24,'s',p.returncode);assert p.returncode==0

