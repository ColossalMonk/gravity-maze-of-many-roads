import os,sys,zipfile,xml.etree.ElementTree as E,json,math,time,argparse
from pathlib import Path
import numpy as np, mujoco as mj, cv2
ROOT=Path(__file__).parent
ZIP=ROOT.parent/'cyberwave_so101.zip'
CENTER=np.array([0.,-.315,.142])
HANDLE=np.array([.055,.135,.046])
W=.22; H=.182; R=.0075
WAY=np.array([[-.086,-.068],[.085,-.068],[.085,-.023],[.028,-.011],[-.044,-.011],[-.085,-.023],[-.085,.023],[-.025,.034],[.044,.034],[.085,.023],[.085,.068],[-.082,.068]])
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
    box(board,'maze_floor',[0,0,-.004],[W/2,H/2,.004],[.045,.09,.115,1],mass='.12',friction='.40 .003 .0002')
    # boundary and serpentine baffles (left wall gap/right wall gap)
    teal=[.11,.68,.68,1]; gold=[.85,.54,.15,1]; silver=[.18,.43,.48,1]
    for i,(x,y,sx,sy) in enumerate([(0,-H/2,.11,.0025),(0,H/2,.11,.0025),(-W/2,0,.0025,.091),(W/2,0,.0025,.091)]):
        box(board,'rim_'+str(i),[x,y,.009],[sx,sy,.009],silver,mass='.004')
    for i,(x,y,sx) in enumerate([(-.021,-.0455,.089),(.021,0,.089),(-.021,.0455,.089)]):
        box(board,'baffle_'+str(i),[x,y,.010],[sx,.0025,.010],teal,mass='.006')
    for i,(x,y) in enumerate([(-.010,-.030),(.010,.017)]):
        sub(board,'geom',name=f'slalom_post_{i}',type='cylinder',pos=vec([x,y,.012]),size='.0045 .012',rgba='.95 .57 .12 1',mass='.002')
    # colored target rings and checkpoints are non-contact marks on board.
    for i,(x,y) in enumerate(WAY):
        sub(board,'geom',name='checkpoint_'+str(i),type='cylinder',pos=vec([x,y,.0005]),size='.011 .0005',rgba=vec([.14,.42,.43,1] if i<len(WAY)-1 else [.90,.66,.12,1]),contype='0',conaffinity='0',mass='0')
    for j in range(4):
        for i in range(8):
            x=-.087+i*.024; y=(-.068+j*.0455)
            box(board,f'mark_{j}_{i}',[x,y,.0007],[.004,.0007,.0003],[.16,.34,.38,1],False,mass='0')
    # lever and spherical coupler; installed linkage, not an automatic grasp.
    sub(board,'geom',name='handle_stem',type='capsule',fromto=vec([.08,.084,.002])+ ' '+vec(HANDLE),size='.0045',rgba='.75 .53 .17 1',mass='.012',contype='0',conaffinity='0')
    sub(board,'geom',name='handle_ball',type='sphere',pos=vec(HANDLE),size='.008',rgba='.9 .63 .20 1',mass='.008',contype='0',conaffinity='0')
    sub(board,'site',name='board_coupler',pos=vec(HANDLE),size='.004',rgba='1 .75 .3 1')
    sub(board,'camera',name='tracker',pos='0 0 .45',xyaxes='1 0 0 0 1 0',projection='orthographic',fovy='.205')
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
    x=frame.astype(np.int16); mask=(x[:,:,0]>100)&(x[:,:,0]>1.50*x[:,:,1])&(x[:,:,0]>1.45*x[:,:,2])
    n,lab,stats,cent=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    if n<2:return None
    k=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    if stats[k,cv2.CC_STAT_AREA]<12:return None
    u,v=cent[k]; h,w=frame.shape[:2]
    return np.array([(u-(w-1)/2)*.205/h, ((h-1)/2-v)*.205/h])
def run(seed=42,mode='rgb',duration=35,record=False,render=False,disturb=False,replay=None):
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
    q=best[1]; d.qpos[:6]=q; d.ctrl[:]=q; mj.mj_forward(m,d)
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
    replay_ctrl=np.load(replay)['ctrl'] if replay else None
    for k in range(int(duration/dt)):
        # actual camera observation; ground truth used only to score, and optional engineering baseline.
        gt=ground()
        if mode=='rgb':
            track.update_scene(d,camera='tracker'); obs=detect(track.render())
        else: obs=gt.copy()
        if obs is None:missing+=1; obs=prev.copy()
        else:errors.append(float(np.linalg.norm(obs-gt)))
        velocity=.48*velocity+.52*((obs-prev)/dt);prev=obs.copy()
        if np.linalg.norm(obs-WAY[index])<.009 and (index<len(WAY)-1 or np.linalg.norm(velocity)<.03):
            if index==len(WAY)-1:
                hold+=1
                if hold>7: fail='';break
            else:
                index+=1;hold=0
                print('checkpoint',index,'t',round(d.time,2),'xy',np.round(obs,4),flush=True)
        else:hold=0
        # PD position to velocity target, use waypoint look-ahead near corridors and bounded tilt.
        e=WAY[index]-obs
        desired=np.clip(e*3.,-.058,.058)
        acc=np.clip((desired-velocity)*4.5,-1.35,1.35)
        ta=np.array([-acc[1]/6.8,acc[0]/6.8]); ta=np.clip(ta,-.18,.18); angles=.65*angles+.35*ta
        target=CENTER+rot(*angles)@HANDLE
        if replay_ctrl is not None:
            q=replay_ctrl[min(k,len(replay_ctrl)-1)];err=0.
        else: q,err,ori=ik(m,s,target,q,site)
        d.ctrl[:]=q
        # Repeatable external disturbance: 0.018 N for 120ms against mid-course westward motion.
        for j in range(steps):
            if disturb and 5.0<=d.time<5.12:
                d.xfrc_applied[ball,:3]=[.018,0,0];impulse=True
            else: d.xfrc_applied[ball,:3]=0
            mj.mj_step(m,d)
        link=float(np.linalg.norm(d.site_xpos[site]-d.site_xpos[bs])); links.append(link)
        if record:states.append(d.qpos.copy());controls.append(d.ctrl.copy());logs.append([d.time,index,*gt,*obs,*angles,*d.qpos[6:8],link])
        if k%50==0: print('t',round(d.time,1),'idx',index,'gt',np.round(gt,4),'obs',np.round(obs,4),'tilt',np.round(d.qpos[6:8],3),'cmd',np.round(angles,3),'link',round(link,5),'IK',round(err,5),flush=True)
        if not np.isfinite(d.qpos).all() or np.linalg.norm(gt)> .18 or d.xpos[ball,2]<.045:fail='ball escaped / unstable';break
    final=ground()
    out=dict(seed=seed,mode=mode,success=fail=='',reason=fail,checkpoints=index if fail=='' else index-1,sim_time=float(d.time),end_error_mm=float(np.linalg.norm(final-WAY[-1])*1000),mean_tracker_error_mm=float(np.mean(errors)*1000) if errors else None,missing_frames=missing,mean_link_error_mm=float(np.mean(links)*1000),max_link_error_mm=float(np.max(links)*1000),disturbance=impulse,final_board_angles_deg=np.rad2deg(d.qpos[6:8]).tolist())
    print(json.dumps(out),flush=True)
    if track: track.close()
    if record:
        suffix=f'{mode}_{seed}'+('_kick' if disturb else '')
        np.savez_compressed(ROOT/f'run_{suffix}.npz',qpos=np.array(states),log=np.array(logs),ctrl=np.array(controls))
        (ROOT/f'metrics_{suffix}.json').write_text(json.dumps(out,indent=2))
        (ROOT/'gravity_scene.xml').write_text(xml)
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=42);ap.add_argument('--mode',default='rgb');ap.add_argument('--duration',type=float,default=35);ap.add_argument('--record',action='store_true');ap.add_argument('--render',action='store_true');ap.add_argument('--disturb',action='store_true');ap.add_argument('--replay');a=ap.parse_args()
    run(a.seed,a.mode,a.duration,a.record,a.render,a.disturb,a.replay)

