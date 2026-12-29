"""Independent proof of absent floor in the Expedition course. Each drop is a new initial condition."""
import gravity_expedition as g,numpy as np,mujoco as m,json
R=g.ROOT
mo,_=g.build();d=m.MjData(mo);ball=g.id(mo,m.mjtObj.mjOBJ_BODY,'marble');board=g.id(mo,m.mjtObj.mjOBJ_BODY,'board');bq=mo.jnt_qposadr[g.id(mo,m.mjtObj.mjOBJ_JOINT,'marble_joint')]
ref=np.load(R/'run_42.npz')
XY=g.WAY.copy();XY[-1]=[.096,.081]
tang=XY[1:]-XY[:-1];tang/=np.linalg.norm(tang,axis=1)[:,None]
sec=[]
for i,p in enumerate(XY):
    if i==0:tt=tang[0];mi=1.
    elif i==g.N:tt=tang[-1];mi=1.
    else:
        tt=tang[i-1]+tang[i];tt/=np.linalg.norm(tt);mi=min(1.32,1/max(.7,float(np.dot(tt,tang[i-1]))))
    n=np.array([-tt[1],tt[0]])
    w=g.WIDTH[min(i,g.N-1)] if i==0 or i==g.N else min(g.WIDTH[i-1],g.WIDTH[i])
    if i in [8,9]:w=.034
    if i==g.N:w=.050
    sec.append((np.r_[p+n*w/2*mi,g.Z[i]],np.r_[p-n*w/2*mi,g.Z[i]]))
def point(i,t,u):
    l0,r0=sec[i];l1,r1=sec[i+1]
    return (1-t)*((1-u)*r0+u*l0)+t*((1-u)*r1+u*l1)
def local():return d.xmat[board].reshape(3,3).T@(d.xpos[ball]-d.xpos[board])
out={}
for name,i,t,u in [('dune_open_notch',4,.55,.09),('castle_open_notch',10,.56,.91),('bridge_exposed_edge',11,.50,.04)]:
    d.qpos[:]=ref['qpos'][0];d.ctrl[:]=ref['ctrl'][0];d.qvel[:]=0;m.mj_forward(mo,d)
    p=point(i,t,u);p[2]+=.009
    d.qpos[bq:bq+3]=d.xpos[board]+d.xmat[board].reshape(3,3)@p;d.qpos[bq+3:bq+7]=[1,0,0,0];m.mj_forward(mo,d)
    before=local().copy();q=[d.qpos.copy()];xyz=[before.copy()]
    for k in range(300):
        m.mj_step(mo,d)
        if k%5==0:q.append(d.qpos.copy());xyz.append(local().copy())
    final=local();out[name]=dict(start_xyz_mm=(before*1000).tolist(),end_xyz_mm=(final*1000).tolist(),drop_mm=float((before[2]-final[2])*1000),passed_through=bool(final[2]<-.004))
    np.savez_compressed(R/f'validation_{name}.npz',qpos=np.array(q),xyz=np.array(xyz))
(R/'hazard_validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

