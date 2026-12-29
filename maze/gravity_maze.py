"""GRAVITY: The Maze of Many Roads. Native Cyberwave SO101 robot, local MuJoCo contact physics."""
import sys,zipfile,xml.etree.ElementTree as E,json,math,argparse,heapq
from pathlib import Path
import numpy as np,mujoco as mj,cv2
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'gauntlet'))
from gravity_gauntlet import sub,vec,box,ik,id,rot
ZIP=ROOT.parent/'cyberwave_so101.zip'
CENTER=np.array([0.,-.315,.142]); HANDLE=np.array([.055,.135,.046]); R=.0075; FOV=.26
# The crossing roads are separate graph vertices, even where they overlap in projection.
P={k:np.array(v,dtype=float) for k,v in {
'L0':(-.138,-.087,0),'LS':(-.138,-.036,0),'LN':(-.138,.036,0),'L1':(-.138,.087,0),
'R0':(.138,-.087,0),'RS':(.138,-.036,0),'RN':(.138,.036,0),'R1':(.138,.087,0),
'C0':(0,-.087,0),'CM':(0,0,0),'C1':(0,.087,0),'D':(.065,0,0),
'SLo':(-.020,-.036,.0205),'SRo':(.020,-.036,.0205),'NLo':(-.020,.036,.0205),'NRo':(.020,.036,.0205),
}.items()}
EDGES=[('L0','LS'),('LS','LN'),('LN','L1'),('L1','C1'),('C1','R1'),('R1','RN'),('RN','RS'),('RS','R0'),('R0','C0'),('C0','L0'),('C0','CM'),('CM','C1'),('CM','D'),('LS','SLo'),('SLo','SRo'),('SRo','RS'),('LN','NLo'),('NLo','NRo'),('NRo','RN')]
MISSION=['LS','SLo','SRo','RS','RN','LN','C1','CM','D','C0','R0','R1']
TARGETS={'RS':'AMBER','LN':'AZURE','D':'REBBOUND','R0':'JADE','R1':'EXIT'}
GRAPH={k:[] for k in P}
for a,b in EDGES:
    w=float(np.linalg.norm(P[a]-P[b]));GRAPH[a].append((b,w));GRAPH[b].append((a,w))
def shortest(a,b):
    todo=[(0,a,[a])];done=set()
    while todo:
        w,u,path=heapq.heappop(todo)
        if u in done:continue
        done.add(u)
        if u==b:return path
        for n,c in GRAPH[u]:
            if n not in done:heapq.heappush(todo,(w+c,n,path+[n]))
def itinerary():
    out=['L0']
    for k in MISSION:out+=shortest(out[-1],k)[1:]
    return out
ROUTE=itinerary()
W=.042; HALF=W/2; COL=[.12,.40,.46,1]; GOLD=[.74,.46,.12,1]; BLUE=[.16,.43,.64,1]; GREEN=[.15,.55,.33,1]
def build():
    zf=zipfile.ZipFile(ZIP);assets={n:zf.read(n) for n in zf.namelist() if n.startswith('assets/')}
    rt=E.fromstring(zf.read('mujoco_scene.xml'));wb=rt.find('worldbody')
    opt=rt.find('option');opt.set('timestep','.002');opt.set('gravity','0 0 -9.81');opt.set('iterations','100')
    vis=rt.find('visual')
    if vis is None:vis=sub(rt,'visual')
    glob=vis.find('global')
    if glob is None:glob=sub(vis,'global')
    glob.set('offwidth','1536');glob.set('offheight','1024')
    mp=vis.find('map')
    if mp is None:mp=sub(vis,'map')
    mp.set('znear','.0005')
    grip=next(b for b in wb.iter('body') if b.get('name','').endswith('__gripper'))
    sub(grip,'site',name='tool_coupler',pos='0.002 0 -0.098',size='.004',rgba='.12 .95 .8 1')
    sub(wb,'light',name='maze_key',pos='.35 -.48 .55',dir='-.45 .25 -1',diffuse='.8 .8 .8',directional='true')
    sub(wb,'light',name='maze_rim',pos='-.38 -.16 .4',dir='.8 -.35 -1',diffuse='.38 .48 .65',directional='true')
    st=sub(wb,'body',name='station',pos=vec(CENTER))
    box(st,'plinth',[0,0,-.105],[.058,.058,.029],[.07,.09,.15,1]);box(st,'baseplate',[0,0,-.137],[.088,.088,.005],[.09,.12,.18,1])
    sub(st,'geom',name='axis_support',type='cylinder',pos='0 0 -.057',size='.018 .04',rgba='.32 .43 .52 1')
    gx=sub(st,'body',name='gimbal_x');sub(gx,'joint',name='tilt_x',type='hinge',axis='1 0 0',range='-.24 .24',damping='.032',armature='.00015')
    sub(gx,'geom',name='gimbal_ring',type='capsule',fromto='-.04 0 -.01 .04 0 -.01',size='.007',rgba='.26 .39 .51 1',contype='0',conaffinity='0',mass='.04')
    board=sub(gx,'body',name='board');sub(board,'joint',name='tilt_y',type='hinge',axis='0 1 0',range='-.24 .24',damping='.032',armature='.00015')
    box(board,'catch_deck',[0,0,-.023],[.159,.114,.004],[.038,.075,.115,1],mass='.055',friction='.5 .003 .0002')
    for i,(x,y,sx,sy) in enumerate([(0,-.114,.159,.002),(0,.114,.159,.002),(-.159,0,.002,.114),(.159,0,.002,.114)]):box(board,f'edge_{i}',[x,y,-.016],[sx,sy,.004],[.16,.26,.35,1],mass='.001')
    # Every junction has a real deck and closed sides where a graph edge does not exist.
    def rail(n,a,b,c=[.78,.85,.84,1],radius=.0028):
        a=np.array(a);b=np.array(b);a[2]+=.0075;b[2]+=.0075
        sub(board,'geom',name=n,type='capsule',fromto=vec(a)+' '+vec(b),size=str(radius),rgba=vec(c),mass='.0006',friction='.35 .003 .0002')
        a[2]+=.005;b[2]+=.005
        sub(board,'geom',name=n+'_upper',type='capsule',fromto=vec(a)+' '+vec(b),size=str(radius),rgba=vec(c),mass='.0003',friction='.35 .003 .0002')
    corners={}
    for name,p in P.items():
        if name.endswith('o'):continue
        col=GREEN if name in TARGETS else COL
        if name in TARGETS and name!='D':col={'RS':[.76,.46,.12,1],'LN':[.12,.53,.68,1],'R0':[.21,.66,.25,1],'R1':[.81,.75,.20,1]}[name]
        box(board,('target_' if name in TARGETS and name!='D' else 'node_')+name,p-[0,0,.002],[HALF,HALF,.002],col,mass='.0018',friction='.6 .009 .003' if name=='R1' else '.36 .003 .0002')
        dirs=[np.sign(P[b][:2]-p[:2]).astype(int).tolist() for b,_ in GRAPH[name]]
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            if [dx,dy] in dirs or (name=='D' and dx==1):continue
            h=np.array([dx,dy,0])*HALF;l=np.array([-dy,dx,0])*HALF
            rail(f'wall_{name}_{dx}_{dy}',p+h-l,p+h+l)
        if name in TARGETS and name!='D':
            # thin physical contact pad, visibly distinct from floor.
            color={'RS':[.98,.65,.10,1],'LN':[.10,.76,.94,1],'R0':[.32,.94,.28,1],'R1':[.97,.91,.32,1]}[name]
            sub(board,'geom',name='target_marker_'+name,type='cylinder',pos=vec(p+[0,0,.0001]),size='.015 .00015',rgba=vec(color),mass='0',contype='0',conaffinity='0')
        else:sub(board,'geom',name='mark_'+name,type='cylinder',pos=vec(p+[0,0,.0006]),size='.003 .0003',rgba='.62 .80 .82 1',mass='0',contype='0',conaffinity='0')
    # Deck connectors are joined exactly; elevated bridge ramp ends meet their neighboring deck.
    for a,b in EDGES:
        pa=P[a].copy();pb=P[b].copy();v=pb-pa;u=v[:2]/np.linalg.norm(v[:2])
        if not a.endswith('o') and max(pa[2],pb[2])==0:pa[:2]+=u*HALF
        if not b.endswith('o') and max(pa[2],pb[2])==0:pb[:2]-=u*HALF
        v=pb-pa;L=np.linalg.norm(v);X=v/L;Y=np.array([-u[1],u[0],0]);normal=np.cross(X,Y)
        raised=max(pa[2],pb[2])>0
        col=GOLD if raised and a[0]=='S' or raised and b[0]=='S' else BLUE if raised else COL
        box(board,'road_'+a+'_'+b,(pa+pb)/2-normal*.0015,[L/2+.0002,HALF,.0015],col,mass=str(max(.0005,L*W*.55)),friction='.36 .003 .0002',xyaxes=vec(X)+' '+vec(Y))
        # Real bridge guardrails. The overpass midpoint has no vertical support over the lower road.
        for side in [-1,1]:
            rail(f'rail_{a}_{b}_{side}',pa+side*Y*HALF+np.r_[u*(.023 if raised and not a.endswith('o') else .001 if raised else .004),0],pb+side*Y*HALF-np.r_[u*(.023 if raised and not b.endswith('o') else .001 if raised else .004),0],[.94,.75,.35,1] if raised else [.64,.82,.82,1])
        if raised:
            for f in [.15,.49,.85]:
                c=pa+(pb-pa)*f
                if abs(c[0])>.045:
                    for side in [-1,1]:
                        p=c+side*Y*(HALF-.002)
                        sub(board,'geom',name=f'pillar_{a}_{b}_{f}_{side}',type='capsule',fromto=vec([p[0],p[1],-.019])+' '+vec([p[0],p[1],p[2]-.003]),size='.0018',rgba='.32 .44 .52 1',mass='0',contype='0',conaffinity='0')
    # Solid terminal bumper. Ball must physically collide here to score the dead-end objective.
    # A collision with the elastic material reverses its horizontal velocity.
    box(board,'rebound_bumper',[.085,0,.008],[.002,.018,.008],[.98,.42,.08,1],mass='.002',friction='.13 .001 .0001',priority='2',solref='.004 .55')
    # Extend the side walls until the bumper so the dead end is truly closed.
    for dy in [-HALF,HALF]:rail('bank_side'+str(dy),[.065,dy,0],[.084,dy,0],[.97,.61,.24,1])
    # Two independent rotating windmill obstacles positioned at lower outer road edges.
    for i,(x,y) in enumerate([(-.151,0),(.151,0)]):
        r=sub(board,'body',name=f'rotor{i}',pos=vec([x,y,.009]))
        sub(r,'joint',name=f'rotor_joint{i}',type='hinge',axis='0 0 1',damping='.002',armature='.001')
        sub(r,'geom',name=f'rotor_hub{i}',type='cylinder',size='.0038 .007',rgba='.42 .48 .63 1',mass='.0018')
        sub(r,'geom',name=f'rotor_arm{i}',type='capsule',fromto='0 0 0 0 .022 0',size='.0022',rgba='.76 .12 .83 1',mass='.0015')
        sub(r,'geom',name=f'rotor_tip{i}',type='sphere',pos='0 .022 0',size='.0034',rgba='.88 .2 .98 1',mass='.0008')
        sub(rt.find('actuator'),'velocity',name=f'rotor_motor{i}',joint=f'rotor_joint{i}',kv='.03',ctrlrange='-2 2',forcerange='-.035 .035')
    # Two obstacle clusters, decorative terrain and ring gates. All posts are collidable.
    for i,(x,y) in enumerate([(-.075,-.100),(-.046,-.074),(.068,.099),(.102,.075)]):
        sub(board,'geom',name=f'pin_{i}',type='cylinder',pos=vec([x,y,.006]),size='.0028 .006',rgba='.94 .72 .24 1',mass='.0006')
    for i,(x,y) in enumerate([(-.095,-.010),(-.074,.014),(.104,.010),(-.093,.064),(.073,-.063)]):
        sub(board,'geom',name=f'rock_{i}',type='ellipsoid',pos=vec([x,y,-.010]),size='.012 .010 .007',rgba='.17 .28 .40 1',contype='0',conaffinity='0',mass='0')
    # Actual overhead tunnel on the northern flat road, in addition to two blind underpasses.
    box(board,'blind_roof',[.062,.087,.026],[.018,.021,.002],[.31,.27,.48,1],mass='.002')
    for dy in [-.020,.020]:box(board,'tunnel_pier'+str(dy),[.062,.087+dy,.012],[.018,.002,.012],[.40,.37,.57,1],mass='.0008')
    sub(board,'geom',name='handle_stem',type='capsule',fromto=vec([.08,.107,-.011])+' '+vec(HANDLE),size='.0045',rgba='.80 .58 .19 1',mass='.010',contype='0',conaffinity='0')
    sub(board,'geom',name='handle_ball',type='sphere',pos=vec(HANDLE),size='.008',rgba='.92 .65 .22 1',mass='.006',contype='0',conaffinity='0')
    sub(board,'site',name='board_coupler',pos=vec(HANDLE),size='.004',rgba='1 .75 .3 1')
    sub(board,'camera',name='tracker',pos='0 0 .50',xyaxes='1 0 0 0 1 0',projection='orthographic',fovy=str(FOV))
    sub(board,'camera',name='under_tracker',pos='0 0 .0182',xyaxes='1 0 0 0 1 0',projection='orthographic',fovy=str(FOV))
    ball=sub(wb,'body',name='marble',pos=vec(CENTER+P['L0']+np.array([0,0,R+.001])))
    sub(ball,'freejoint',name='marble_joint');sub(ball,'geom',name='marble_geom',type='sphere',size=str(R),rgba='1 .025 .045 1',mass='.006',friction='.30 .0018 .00012',condim='6',solref='.006 1')
    eq=rt.find('equality')
    if eq is None:eq=sub(rt,'equality')
    sub(eq,'connect',name='mechanical_link',site1='tool_coupler',site2='board_coupler',solref='.012 1',solimp='.98 .999 .001')
    ct=rt.find('contact')
    if ct is None:ct=sub(rt,'contact')
    for a,b in [('station','gimbal_x'),('station','board'),('gimbal_x','board')]:sub(ct,'exclude',body1=a,body2=b)
    xml=E.tostring(rt,encoding='unicode');return mj.MjModel.from_xml_string(xml,assets),xml
def centroid(frame):
    f=frame.astype(np.int16);r,g,b=f[:,:,0],f[:,:,1],f[:,:,2];mask=(r>110)&(r>2.1*g)&(r>2.1*b)
    n,_,stats,c=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    if n<2:return None
    k=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    if stats[k,cv2.CC_STAT_AREA]<8:return None
    u,v=c[k];h,w=frame.shape[:2];return np.array([(u-(w-1)/2)*FOV/h,((h-1)/2-v)*FOV/h])
def run(seed=42,duration=140,record=True):
    m,xml=build();d=mj.MjData(m);s=mj.MjData(m);rng=np.random.default_rng(seed)
    site=id(m,mj.mjtObj.mjOBJ_SITE,'tool_coupler');board=id(m,mj.mjtObj.mjOBJ_BODY,'board');ball=id(m,mj.mjtObj.mjOBJ_BODY,'marble')
    bq=m.jnt_qposadr[id(m,mj.mjtObj.mjOBJ_JOINT,'marble_joint')]
    start=P['L0'][:2]+rng.uniform(-.0015,.0015,2);d.qpos[bq:bq+3]=CENTER+np.r_[start,R+.001];d.qpos[bq+3:bq+7]=[1,0,0,0]
    pool=[];best=None
    for j in range(2000):
        cand=np.r_[rng.uniform(m.jnt_range[:5,0]+.01,m.jnt_range[:5,1]-.01),.2];s.qpos[:6]=cand;mj.mj_forward(m,s)
        pool.append((np.linalg.norm(s.site_xpos[site]-CENTER-HANDLE)+.012*(1-s.site_xmat[site].reshape(3,3)[2,2]),cand))
    pool.sort(key=lambda x:x[0])
    for _,cand in pool[:30]:
        q,err,ori=ik(m,s,CENTER+HANDLE,cand,site)
        if best is None or err+.003*ori<best[0]:best=(err+.003*ori,q,err,ori)
    q=best[1];d.qpos[:6]=q;d.ctrl[:6]=q
    for i in range(2):
        d.qpos[m.jnt_qposadr[id(m,mj.mjtObj.mjOBJ_JOINT,f'rotor_joint{i}')]]=rng.uniform(0,2*np.pi)
    d.ctrl[6:8]=[.65,-.8];mj.mj_forward(m,d);print('route',ROUTE,'IK',best[2],flush=True)
    rr=mj.Renderer(m,height=240,width=320)
    def local():return d.xmat[board].reshape(3,3).T@(d.xpos[ball]-d.xpos[board])
    gb=id(m,mj.mjtObj.mjOBJ_GEOM,'marble_geom')
    target_ids={id(m,mj.mjtObj.mjOBJ_GEOM,'target_'+n):n for n in TARGETS if n!='D'}
    bumper=id(m,mj.mjtObj.mjOBJ_GEOM,'rebound_bumper');target_ids[bumper]='D'
    rotors={id(m,mj.mjtObj.mjOBJ_GEOM,f'rotor_{part}{i}'):i for i in range(2) for part in ['arm','tip']}
    idx=1;prev=start.copy();velocity=np.zeros(2);angles=np.zeros(2);outer=np.zeros(2);bias=np.zeros(2);dt=.06;steps=30
    blind=0;maxblind=0;missing=0;under=0;recovered=0;hits={};events=[];rotor_hits=[0,0];bounce=None;hold=0;fail='timeout';poses=[];logs=[];ctrls=[];errlist=[];stall_t=0.;anchor=start.copy();rec_until=0.;rec_target=start.copy();rec_count=0;lastidx=1
    for k in range(int(duration/dt)):
        gt=local();a=ROUTE[idx-1];b=ROUTE[idx];pa=P[a];pb=P[b];edge=pb[:2]-pa[:2];L=np.linalg.norm(edge);unit=edge/L;grade=(pb[2]-pa[2])/L
        rr.update_scene(d,camera='tracker');obs=centroid(rr.render());prim=obs is not None
        if obs is None:
            missing+=1;blind+=1;maxblind=max(maxblind,blind)
            if blind>=5 and max(pa[2],pb[2])<.010:
                rr.update_scene(d,camera='under_tracker');obs=centroid(rr.render())
                if obs is not None:under+=1
        else:
            if blind:recovered+=1
            blind=0
        tracked=obs is not None
        if tracked:
            velocity=.49*velocity+.51*(obs-prev)/dt;errlist.append(float(np.linalg.norm(obs-gt[:2])))
        else:
            velocity=.6*velocity+.4*unit*np.clip(float(velocity@unit),.018,.05);obs=prev+velocity*dt
        prev=obs.copy()
        reached=tracked and np.linalg.norm(obs-pb[:2])<(.010 if b.endswith('o') else .012)
        if tracked and b.endswith('o') and (obs-pb[:2])@unit>-.002 and abs(unit[0]*(obs[1]-pb[1])-unit[1]*(obs[0]-pb[0]))<.021:reached=True
        if b in TARGETS and b!='D':reached=tracked and b in hits and np.linalg.norm(obs-pb[:2])<.017
        if b=='D':reached='D' in hits
        if b=='R1' and idx==len(ROUTE)-1:
            if tracked and 'R1' in hits and np.max(np.abs(obs-pb[:2]))<=HALF+.0005 and np.linalg.norm(velocity)<.055 and len(hits)==len(TARGETS):hold+=1
            else:hold=0
            if hold>=5:fail='';events.append([b,float(d.time)]);break
        elif reached:
            events.append([b,float(d.time)]);print('node',idx,b,round(d.time,2),np.round(gt,3),flush=True)
            idx+=1;outer[:]=0;rec_until=0.;a=ROUTE[idx-1];b=ROUTE[idx];pa=P[a];pb=P[b];edge=pb[:2]-pa[:2];L=np.linalg.norm(edge);unit=edge/L;grade=(pb[2]-pa[2])/L
        target=pb[:2].copy();speed=.030
        if b.endswith('o') or a.endswith('o'):speed=.025
        if b=='D':target=np.array([.090,0]);speed=.088
        if b=='R1' and idx==len(ROUTE)-1:speed=.018
        e=target-obs
        # Keep narrow corridors centered; slow as junctions approach.
        if not tracked:e=unit*.012;speed=.028
        if idx!=lastidx or np.linalg.norm(obs-anchor)>.007:
            lastidx=idx;anchor=obs.copy();stall_t=float(d.time)
        if tracked and b!='D' and d.time-stall_t>2.1 and d.time>rec_until and np.linalg.norm(velocity)<.013:
            rec_target=pa[:2]+np.clip(float((obs-pa[:2])@unit),0,L)*unit-unit*.012
            rec_until=float(d.time)+.85;rec_count+=1;stall_t=float(d.time);outer[:]=0;print('recover',b,round(d.time,2),flush=True)
        if d.time<rec_until and tracked:e=rec_target-obs;speed=.022;outer*=.3
        outer=np.clip(outer+e*dt,-.018,.018)
        if not tracked:outer*=.7
        des=np.clip(e*3.9+outer*.5,-speed,speed);acc=np.clip((des-velocity)*5.7+outer*8,-1.5,1.5)
        # Ramp feedforward is limited by the real passive tilt range.
        fraction=float((obs-pa[:2])@unit/L);ff=unit*grade*.90 if max(pa[2],pb[2])>.001 else np.zeros(2)
        if a.endswith('o') or b.endswith('o'):
            sx=float(obs[0]); lane=pa[1] if a.endswith('o') else pb[1]; rampweight=np.clip((.024-abs(obs[1]-lane))/.008,0,1)*(1.0 if -np.sign(sx)*unit[0]>0 else np.clip((.139-abs(sx))/.014,0,1)); ff=np.array([-np.sign(sx)*(.0205/.118)*.96*np.clip((abs(sx)-.016)/.010,0,1)*rampweight,0.])
            if abs(sx)>.119 and abs(obs[1]-lane)>.019:ff[:]=0.
        elif grade<0 and fraction<.10:ff*=np.clip(fraction/.10,0,1)
        ta=np.clip(np.array([-(acc[1]/6.8+ff[1]),acc[0]/6.8+ff[0]]),-.213,.213)
        bias=np.clip(bias+1.25*dt*(ta-d.qpos[6:8]),-.10,.10);angles=.45*angles+.55*np.clip(ta+bias,-.23,.23)
        q,_,_=ik(m,s,CENTER+rot(*angles)@HANDLE,q,site);d.ctrl[:6]=q
        for j in range(steps):
            # Contact flags only; no direct motion/force applied to the marble.
            pre=d.xmat[board].reshape(3,3).T@d.qvel[m.jnt_dofadr[id(m,mj.mjtObj.mjOBJ_JOINT,'marble_joint')]:][:3]
            mj.mj_step(m,d)
            for n in range(d.ncon):
                c=d.contact[n]
                if gb not in [c.geom1,c.geom2]:continue
                other=c.geom2 if gb==c.geom1 else c.geom1
                if other in rotors:rotor_hits[rotors[other]]+=1
                if other in target_ids:
                    name=target_ids[other]
                    if name not in hits:
                        hits[name]=float(d.time);print('CONTACT',name,round(d.time,3),flush=True)
                        if name=='D':bounce={'t':float(d.time),'in_vx':float(pre[0]),'min_vx':float(pre[0])}
            if bounce and d.time-bounce['t']<.16:
                post=d.xmat[board].reshape(3,3).T@d.qvel[m.jnt_dofadr[id(m,mj.mjtObj.mjOBJ_JOINT,'marble_joint')]:][:3]
                bounce['min_vx']=min(bounce['min_vx'],float(post[0]))
        if record:poses.append(d.qpos.copy());ctrls.append(d.ctrl.copy());logs.append([d.time,idx,*gt,*obs,*angles,*d.qpos[6:8],int(prim),int(tracked),len(hits),int('D' in hits)])
        if k%50==0:print('t',round(d.time,1),'to',b,'gt',np.round(gt,3),'obs',np.round(obs,3),'cam',prim,'tilt',np.round(d.qpos[6:8],2),flush=True)
        if local()[2]<-.007:fail='fell from road';break
        if not np.isfinite(d.qpos).all():fail='unstable';break
    rr.close();out={'success':fail=='','reason':fail,'seed':seed,'route':ROUTE,'reached_nodes':idx if fail=='' else idx-1,'route_edges':len(ROUTE)-1,'sim_time':float(d.time),'target_contacts':hits,'node_events':events,'blind_frames':missing,'max_primary_blind_seconds':maxblind*dt,'under_camera_frames':under,'reacquisitions':recovered,'rotor_contact_steps':rotor_hits,'bounce':bounce,'recoveries':rec_count,'tracker_error_mm':float(np.mean(errlist)*1000),'final_xyz_mm':(local()*1000).tolist()}
    print(json.dumps(out),flush=True)
    if record:
        (ROOT/'maze_scene.xml').write_text(xml);(ROOT/f'metrics_{seed}.json').write_text(json.dumps(out,indent=2));np.savez_compressed(ROOT/f'run_{seed}.npz',qpos=np.array(poses),log=np.array(logs),ctrl=np.array(ctrls))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--duration',type=float,default=140);a=p.parse_args();run(a.seed,a.duration)













