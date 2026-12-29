import os,sys,zipfile,xml.etree.ElementTree as E,json,math,time,argparse
from pathlib import Path
import numpy as np, mujoco as mj, cv2
ROOT=Path(__file__).parent
ZIP=ROOT.parent/'cyberwave_so101.zip'
CENTER=np.array([0.,-.315,.142])
HANDLE=np.array([.055,.135,.046])
W=.22; H=.182; R=.0075
WAY=np.array([[-.086,-.068],[-.045,-.055],[.012,-.055],[.028,-.080],[.075,-.080],[.085,-.068],[.085,-.023],[.028,-.010],[-.045,-.010],[-.085,-.023],[-.085,.023],[-.037,.025],[.043,.025],[.085,.023],[.085,.068],[.042,.068],[-.037,.068],[-.082,.068]])
GATE_WAIT=15; GATE_CROSS=16; BRIDGE=12; FOV=.25
ZONE_NAMES=['SLALOM','DROP ZONE','SKY BRIDGE','SENTINEL','FINAL VAULT']
def zone(index):
    return 0 if index<=5 else 1 if index<=9 else 2 if index<=13 else 3 if index<=16 else 4
def sub(p,tag,**kw): return E.SubElement(p,tag,{k:str(v) for k,v in kw.items()})
def vec(v): return ' '.join(str(float(x)) for x in v)
def box(p,name,pos,size,color,coll=True,**kw):
    return sub(p,'geom',name=name,type='box',pos=vec(pos),size=vec(size),rgba=vec(color),contype='1' if coll else '0',conaffinity='1' if coll else '0',**kw)
def build():
    z=zipfile.ZipFile(ZIP); assets={n:z.read(n) for n in z.namelist() if n.startswith('assets/')}
    root=E.fromstring(z.read('mujoco_scene.xml')); wb=root.find('worldbody')
    opt=root.find('option'); opt.set('timestep','.002'); opt.set('gravity','0 0 -9.81'); opt.set('iterations','100')
    vis=root.find('visual')
    if vis is None: vis=sub(root,'visual')
    global_=vis.find('global')
    if global_ is None: global_=sub(vis,'global')
    global_.set('offwidth','1280');global_.set('offheight','960')
    # physical passive mechanical coupling between jaw mount and board; no direct board motor.
    grip=next(b for b in wb.iter('body') if b.get('name','').endswith('__gripper'))
    sub(grip,'site',name='tool_coupler',pos='0.002 0 -0.098',size='.004',rgba='.12 .95 .8 1')
    # all physical collision geometries from native SO101 untouched; native ground and actuator values retained.
    for g in wb.iter('geom'):
        if g.get('name')=='cyberwave_ground_plane_collision': g.set('friction','1 .005 .0001')
    base=sub(wb,'body',name='station',pos=vec(CENTER))
    box(base,'pedestal_lower',[0,0,-.105],[.045,.047,.03],[.06,.085,.12,1])
    box(base,'pedestal_plate',[0,0,-.137],[.075,.075,.005],[.08,.12,.17,1])
    sub(base,'geom',name='gimbal_spindle',type='cylinder',pos='0 0 -.055',size='.018 .043',rgba='.19 .24 .3 1')
    gimbal=sub(base,'body',name='gimbal_x',pos='0 0 0')
    sub(gimbal,'joint',name='tilt_x',type='hinge',axis='1 0 0',range='-.24 .24',damping='.028',armature='.0001')
    sub(gimbal,'geom',name='gimbal_outer',type='capsule',fromto='-.035 0 -.009 .035 0 -.009',size='.006',rgba='.28 .4 .5 1',contype='0',conaffinity='0',mass='.04')
    board=sub(gimbal,'body',name='board',pos='0 0 0')
    sub(board,'joint',name='tilt_y',type='hinge',axis='0 1 0',range='-.24 .24',damping='.028',armature='.0001')
    # segmented decks, real drop openings and a bridge over the lower catch tray
    def deck(name,x0,x1,y0,y1,col,z=-.004,thick=.004,coll=True):
        mass=max(.0001,(x1-x0)*(y1-y0)*3.0)
        box(board,name,[(x0+x1)/2,(y0+y1)/2,z],[(x1-x0)/2,(y1-y0)/2,thick],col,coll,mass=str(mass),friction='.40 .003 .0002')
    deck('slalom_deck',-.11,.11,-.091,-.0455,[.055,.13,.17,1])
    # Drop zone rectangular opening: 65 × 25 mm, no floor at z=0.
    deck('drop_left',-.11,-.041,-.0455,0,[.18,.065,.14,1])
    deck('drop_right',.024,.11,-.0455,0,[.18,.065,.14,1])
    deck('drop_lower_edge',-.041,.024,-.0455,-.044,[.18,.065,.14,1])
    deck('drop_safe_ledge',-.041,.024,-.019,0,[.23,.09,.18,1])
    deck('lower_drop_tray',-.041,.024,-.044,-.019,[.20,.12,.32,1],z=-.038)
    # Sky bridge sits on same tabletop height, over 49 × 45.5 mm void.
    deck('bridge_approach_left',-.11,-.024,0,.0455,[.06,.17,.14,1])
    deck('bridge_approach_right',.025,.11,0,.0455,[.06,.17,.14,1])
    deck('sky_bridge',-.024,.025,.012,.038,[.14,.66,.32,1],z=-.004,thick=.004)
    deck('bridge_catch_tray',-.024,.025,0,.0455,[.035,.08,.10,1],z=-.035)
    deck('sentinel_deck',-.11,.11,.0455,.091,[.15,.10,.22,1])
    # Decorative noncolliding warning bars on ledges, leaving the actual void open.
    for i in range(5):
        x=-.036+i*.013
        box(board,'hazard_strip_'+str(i),[x,-.018,.0009],[.004,.001,.0004],[.96,.69,.12,1],False,mass='0')
    for side in [-1,1]:
        box(board,'bridge_edge_'+str(side),[0,.025+side*.011,.0008],[.024,.001,.0004],[.72,1,.48,1],False,mass='0')
    # boundary and serpentine baffles (left wall gap/right wall gap)
    teal=[.11,.68,.68,1]; gold=[.85,.54,.15,1]; silver=[.18,.43,.48,1]
    for i,(x,y,sx,sy) in enumerate([(0,-H/2,.11,.0025),(0,H/2,.11,.0025),(-W/2,0,.0025,.091),(W/2,0,.0025,.091)]):
        box(board,'rim_'+str(i),[x,y,.009],[sx,sy,.009],silver,mass='.004')
    for i,(x,y,sx) in enumerate([(-.021,-.0455,.089),(.021,0,.089),(-.021,.0455,.089)]):
        box(board,'baffle_'+str(i),[x,y,.010],[sx,.0025,.010],teal,mass='.006')
    for i,(x,y) in enumerate([(-.015,-.076),(.048,-.060)]):
        sub(board,'geom',name=f'slalom_post_{i}',type='cylinder',pos=vec([x,y,.012]),size='.0045 .012',rgba='.95 .57 .12 1',mass='.002')
    # A separately driven arcade gate is an environment hazard, not a gimbal actuator.
    gate=sub(board,'body',name='sentinel_gate',pos='0 .068 .011')
    sub(gate,'joint',name='sentinel_slide',type='slide',axis='0 1 0',range='0 .047',damping='.08',armature='.001')
    box(gate,'gate_block',[0,0,0],[.0035,.017,.013],[.75,.14,.95,1],mass='.015')
    box(gate,'gate_glow',[0,0,.0135],[.004,.017,.001],[.92,.21,1,1],False,mass='0')
    act=root.find('actuator')
    sub(act,'position',name='gate_motor',joint='sentinel_slide',kp='22',ctrlrange='0 .047',forcerange='-1 1')
    # Physical final pocket open to the right.
    for n,p,sz in [('vault_west',[-.100,.068,.0075],[.002,.015,.0075]),('vault_north',[-.087,.086,.0075],[.015,.002,.0075]),('vault_south',[-.087,.050,.0075],[.015,.002,.0075])]:
        box(board,n,p,sz,[.88,.60,.18,1],mass='.002')
    # colored target rings and checkpoints are non-contact marks on board.
    for i,(x,y) in enumerate(WAY):
        sub(board,'geom',name='checkpoint_'+str(i),type='cylinder',pos=vec([x,y,.0005]),size='.0065 .0005',rgba=vec([.22,.55,.52,1] if i<len(WAY)-1 else [.90,.66,.12,1]),contype='0',conaffinity='0',mass='0')
    for j in [0,3]:
        for i in range(8):
            x=-.087+i*.024; y=(-.068+j*.0455)
            box(board,f'mark_{j}_{i}',[x,y,.0007],[.004,.0007,.0003],[.16,.34,.38,1],False,mass='0')
    # lever and spherical coupler; installed linkage, not an automatic grasp.
    sub(board,'geom',name='handle_stem',type='capsule',fromto=vec([.08,.084,.002])+ ' '+vec(HANDLE),size='.0045',rgba='.75 .53 .17 1',mass='.012',contype='0',conaffinity='0')
    sub(board,'geom',name='handle_ball',type='sphere',pos=vec(HANDLE),size='.008',rgba='.9 .63 .20 1',mass='.008',contype='0',conaffinity='0')
    sub(board,'site',name='board_coupler',pos=vec(HANDLE),size='.004',rgba='1 .75 .3 1')
    sub(board,'camera',name='tracker',pos='0 0 .45',xyaxes='1 0 0 0 1 0',projection='orthographic',fovy=str(FOV))
    ball=sub(wb,'body',name='marble',pos=vec(CENTER+np.array([WAY[0,0],WAY[0,1],R+.002])))
    sub(ball,'freejoint',name='marble_joint')
    sub(ball,'geom',name='marble_geom',type='sphere',size=str(R),rgba='1 .055 .075 1',mass='.006',friction='.35 .002 .00015',condim='6',solref='.006 1')
    eq=root.find('equality')
    if eq is None: eq=sub(root,'equality')
    sub(eq,'connect',name='mechanical_link',site1='tool_coupler',site2='board_coupler',solref='.012 1',solimp='.98 .999 .001')
    # Avoid unintended collision of adjacent gimbal support and board (mechanical design).
    contact=root.find('contact')
    if contact is None: contact=sub(root,'contact')
    for a,b in [('station','gimbal_x'),('station','board'),('gimbal_x','board')]:
        sub(contact,'exclude',body1=a,body2=b)
    xml=E.tostring(root,encoding='unicode')
    return mj.MjModel.from_xml_string(xml,assets),xml
def id(m,k,n): return mj.mj_name2id(m,k,n)
def rot(a,b):
    ca,sa=np.cos(a),np.sin(a);cb,sb=np.cos(b),np.sin(b)
    return np.array([[cb,0,sb],[sa*sb,ca,-sa*cb],[-ca*sb,sa,ca*cb]])
def ik(m,s,target,seed,site):
    q=seed.copy(); lo=m.jnt_range[:6,0];hi=m.jnt_range[:6,1]
    # fixed gripper; soft orientation regularization directs jaws down toward sphere.
    for i in range(70):
        s.qpos[:6]=q; mj.mj_forward(m,s)
        p=s.site_xpos[site].copy(); err=target-p
        jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mj.mj_jacSite(m,s,jp,jr,site)
        # tool direction is -site Z; align local Z with world up, plus position.
        direction=s.site_xmat[site].reshape(3,3)[:,2]
        er=np.cross(direction,[0,0,1])
        J=jp[:,:5]
        e=err
        if np.linalg.norm(err)<.00017 : break
        dq=J.T@np.linalg.solve(J@J.T+np.eye(3)*.00001,e)
        q[:5]=np.clip(q[:5]+np.clip(dq,-.18,.18),lo[:5]+.005,hi[:5]-.005)
    return q,float(np.linalg.norm(err)),float(np.linalg.norm(er))
def detect(frame):
    x=frame.astype(np.int16); mask=(x[:,:,0]>100)&(x[:,:,0]>2.2*x[:,:,1])&(x[:,:,0]>2.2*x[:,:,2])
    n,lab,stats,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    if n<2:return None
    k=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    if stats[k,cv2.CC_STAT_AREA]<12:return None
    u,v=cent[k]; h,w=frame.shape[:2]
    return np.array([(u-(w-1)/2)*FOV/h, ((h-1)/2-v)*FOV/h])
def detect_gate(frame):
    arr=frame.astype(np.int16); mask=(arr[:,:,2]>100)&(arr[:,:,0]>1.45*arr[:,:,1])&(arr[:,:,2]>1.5*arr[:,:,1])&(arr[:,:,2]>arr[:,:,0]*.8)
    n,lab,stats,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    if n<2:return None
    i=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    if stats[i,cv2.CC_STAT_AREA]<14:return None
    u,v=cent[i];h,w=frame.shape[:2];return ((h-1)/2-v)*FOV/h
def gate_command(t,phase):
    c=(t+phase)%12.
    if c<5.0:return 0.
    if c<5.5:return .047*(c-5.)/.5
    if c<11.0:return .047
    return .047*max(0,1-(c-11.)/1.)
def run(seed=42,mode='rgb',duration=35,record=False,render=False,disturb=False,replay=None,phase_offset=0.):
    m,xml=build(); d=mj.MjData(m); s=mj.MjData(m); rng=np.random.default_rng(seed)
    site=id(m,mj.mjtObj.mjOBJ_SITE,'tool_coupler'); bs=id(m,mj.mjtObj.mjOBJ_SITE,'board_coupler')
    board=id(m,mj.mjtObj.mjOBJ_BODY,'board'); ball=id(m,mj.mjtObj.mjOBJ_BODY,'marble')
    bq=m.jnt_qposadr[id(m,mj.mjtObj.mjOBJ_JOINT,'marble_joint')]
    start=WAY[0]+rng.uniform([-.004,-.003],[.004,.003]); d.qpos[bq:bq+3]=CENTER+np.r_[start,R+.001]
    d.qpos[bq+3:bq+7]=[1,0,0,0]
    best=None
    pool=[]
    for i in range(2500):
        cand=np.r_[rng.uniform(m.jnt_range[:5,0]+.01,m.jnt_range[:5,1]-.01),.2]
        s.qpos[:6]=cand;mj.mj_forward(m,s)
        p=s.site_xpos[site];direction=s.site_xmat[site].reshape(3,3)[:,2]
        score=np.linalg.norm(p-(CENTER+HANDLE))+.012*(1-direction[2])
        pool.append((score,cand))
    pool.sort(key=lambda x:x[0])
    for candidate in [v[1] for v in pool[:30]]:
        q,err,ori=ik(m,s,CENTER+HANDLE,candidate,site)
        if best is None or err+.003*ori<best[0]:best=(err+.003*ori,q,err,ori)
    q=best[1]; d.qpos[:6]=q; d.ctrl[:6]=q; d.ctrl[6]=gate_command(0,0); mj.mj_forward(m,d)
    print('init',seed,mode,'q',np.round(q,3),'IKerr',best[2],'ori',best[3],'link',np.linalg.norm(d.site_xpos[site]-d.site_xpos[bs]),'contacts',d.ncon,flush=True)
    if best[2]>.002: return dict(success=False,reason='IK initialization unreachable',err=best[2])
    track=mj.Renderer(m,height=240,width=320) if mode=='rgb' or render else None
    def ground():
        mat=d.xmat[board].reshape(3,3);return (mat.T@(d.xpos[ball]-d.xpos[board]))[:2]
    if render and track:
        track.update_scene(d,camera='tracker'); fr=track.render();cv2.imwrite(str(ROOT/'tracker.jpg'),cv2.cvtColor(fr,cv2.COLOR_RGB2BGR))
        print('initial tracker',detect(fr),'gt',ground(),flush=True)
    dt=.06;steps=round(dt/m.opt.timestep); index=1; prev=start.copy(); velocity=np.zeros(2); angles=np.zeros(2)
    states=[]; logs=[]; controls=[]; missing=0; errors=[]; links=[]; hold=0; prevpos=start.copy(); fail='timeout'; hits=0; impulse=False
    phase=float((rng.uniform(0,12)+phase_offset)%12);gate_pos=None;was_open=False;open_since=None;wait_time=0.;gate_events=[];obs_lost=0; gate_contacts=0
    gate_geom=id(m,mj.mjtObj.mjOBJ_GEOM,'gate_block');ball_geom=id(m,mj.mjtObj.mjOBJ_GEOM,'marble_geom')
    print('gate phase',round(phase,2),flush=True)
    replay_ctrl=np.load(replay)['ctrl'] if replay else None
    for k in range(int(duration/dt)):
        # actual camera observation; ground truth used only to score, and optional engineering baseline.
        gt=ground()
        if mode=='rgb':
            track.update_scene(d,camera='tracker'); frame=track.render(); obs=detect(frame); gate_pos=detect_gate(frame)
        else: obs=gt.copy()
        if obs is None:missing+=1; obs_lost+=1; obs=prev.copy()
        else:obs_lost=0
        if obs_lost==0:errors.append(float(np.linalg.norm(obs-gt)))
        velocity=.48*velocity+.52*((obs-prev)/dt);prev=obs.copy()
        gate_open=gate_pos is not None and gate_pos>.099
        if gate_open and not was_open:open_since=float(d.time);gate_events.append(['opened',float(d.time)])
        if not gate_open and was_open:open_since=None;gate_events.append(['closed',float(d.time)])
        was_open=gate_open
        safe_cross=gate_open and open_since is not None and d.time-open_since<2.5
        gate_ready=(index!=GATE_WAIT or mode=='replay' or (safe_cross and np.linalg.norm(velocity)<.026))
        if index==GATE_WAIT and not gate_ready and np.linalg.norm(obs-WAY[index])<.026:wait_time+=dt
        stage_reached=(np.linalg.norm(obs-WAY[index])<(.008 if index==BRIDGE-1 else .010))
        if index==BRIDGE: stage_reached=obs[0]>.035 and .010<obs[1]<.043
        if index==GATE_WAIT: stage_reached=.025<obs[0]<.057 and .052<obs[1]<.083
        if stage_reached and gate_ready and (index<len(WAY)-1 or np.linalg.norm(velocity)<.025):
            if index==len(WAY)-1:
                hold+=1
                if hold>7: fail='';break
            else:
                index+=1;hold=0
                print('checkpoint',index,'t',round(d.time,2),'xy',np.round(obs,4),flush=True)
        else:hold=0
        # PD position to velocity target, use waypoint look-ahead near corridors and bounded tilt.
        e=WAY[index]-obs
        speed=.037 if index in [7,8,11,12,15] else .058
        desired=np.clip(e*3.,-speed,speed)
        acc=np.clip((desired-velocity)*4.5,-1.35,1.35)
        ta=np.array([-acc[1]/6.8,acc[0]/6.8]); ta=np.clip(ta,-.18,.18); angles=.65*angles+.35*ta
        target=CENTER+rot(*angles)@HANDLE
        if replay_ctrl is not None:
            q=replay_ctrl[min(k,len(replay_ctrl)-1)];err=0.
        else: q,err,ori=ik(m,s,target,q,site)
        d.ctrl[:6]=q[:6]
        # Repeatable external disturbance: 0.018 N for 120ms against mid-course westward motion.
        for j in range(steps):
            if disturb and 5.0<=d.time<5.12:
                d.xfrc_applied[ball,:3]=[.018,0,0];impulse=True
            else: d.xfrc_applied[ball,:3]=0
            d.ctrl[6]=gate_command(d.time,phase)
            mj.mj_step(m,d)
            for ci in range(d.ncon):
                c=d.contact[ci]
                if {c.geom1,c.geom2}=={gate_geom,ball_geom}:gate_contacts+=1
        link=float(np.linalg.norm(d.site_xpos[site]-d.site_xpos[bs])); links.append(link)
        if record:states.append(d.qpos.copy());controls.append(d.ctrl.copy());logs.append([d.time,index,*gt,*obs,*angles,*d.qpos[6:8],link,gate_pos if gate_pos is not None else -1.,int(gate_open),wait_time])
        if k%50==0: print('t',round(d.time,1),'idx',index,'gt',np.round(gt,4),'obs',np.round(obs,4),'tilt',np.round(d.qpos[6:8],3),'cmd',np.round(angles,3),'link',round(link,5),'IK',round(err,5),flush=True)
        height=(d.xmat[board].reshape(3,3).T@(d.xpos[ball]-d.xpos[board]))[2]
        if height<-.009:fail='fell through physical hazard';break
        if not np.isfinite(d.qpos).all() or np.linalg.norm(gt)> .18 or d.xpos[ball,2]<.045:fail='ball escaped / unstable';break
    final=ground()
    out=dict(seed=seed,mode=mode,success=fail=='',reason=fail,checkpoints=index if fail=='' else index-1,sim_time=float(d.time),end_error_mm=float(np.linalg.norm(final-WAY[-1])*1000),mean_tracker_error_mm=float(np.mean(errors)*1000) if errors else None,missing_frames=missing,mean_link_error_mm=float(np.mean(links)*1000),max_link_error_mm=float(np.max(links)*1000),disturbance=impulse,gate_phase=phase,phase_offset=phase_offset,gate_wait_s=wait_time,gate_contact_steps=gate_contacts,gate_events=gate_events,final_board_angles_deg=np.rad2deg(d.qpos[6:8]).tolist())
    print(json.dumps(out),flush=True)
    if track: track.close()
    if record:
        suffix=f'{mode}_{seed}'+('_kick' if disturb else '')+(f'_phase{phase_offset:g}' if phase_offset else '')
        np.savez_compressed(ROOT/f'run_{suffix}.npz',qpos=np.array(states),log=np.array(logs),ctrl=np.array(controls))
        (ROOT/f'metrics_{suffix}.json').write_text(json.dumps(out,indent=2))
        (ROOT/'gravity_scene.xml').write_text(xml)
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=42);ap.add_argument('--mode',default='rgb');ap.add_argument('--duration',type=float,default=35);ap.add_argument('--record',action='store_true');ap.add_argument('--render',action='store_true');ap.add_argument('--disturb',action='store_true');ap.add_argument('--replay');ap.add_argument('--phase-offset',type=float,default=0.);a=ap.parse_args()
    run(a.seed,a.mode,a.duration,a.record,a.render,a.disturb,a.replay,a.phase_offset)
