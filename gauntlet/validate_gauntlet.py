"""Independent evaluation: physical pit drop and actual final vault occupancy."""
import gravity_gauntlet as g, numpy as np,mujoco as m,json
model,_=g.build();d=m.MjData(model)
ball=g.id(model,m.mjtObj.mjOBJ_BODY,'marble');board=g.id(model,m.mjtObj.mjOBJ_BODY,'board')
qadr=model.jnt_qposadr[g.id(model,m.mjtObj.mjOBJ_JOINT,'marble_joint')]
ref=np.load(g.ROOT/'run_rgb_42.npz')
d.qpos[:]=ref['qpos'][0];d.ctrl[:]=ref['ctrl'][0];d.qvel[:]=0
d.qpos[qadr:qadr+3]=g.CENTER+np.array([-.0085,-.0315,.009]);d.qpos[qadr+3:qadr+7]=[1,0,0,0];m.mj_forward(model,d)
def local():return d.xmat[board].reshape(3,3).T@(d.xpos[ball]-d.xpos[board])
start=local().copy();states=[]
for _ in range(200):m.mj_step(model,d);states.append(d.qpos.copy())
drop=dict(initial_local_z_mm=float(start[2]*1000),final_local_z_mm=float(local()[2]*1000),drop_mm=float((start[2]-local()[2])*1000))
np.savez_compressed(g.ROOT/'pit_validation.npz',qpos=np.array(states))
vaults={}
for name in ['run_rgb_42.npz','run_rgb_7.npz','run_rgb_91_kick.npz','run_rgb_123.npz','run_rgb_42_phase6.npz']:
    a=np.load(g.ROOT/name);d.qpos[:]=a['qpos'][-1];m.mj_forward(model,d);p=local()
    vaults[name]=dict(final_local_xyz_mm=(p*1000).tolist(),in_vault=bool(-.098<p[0]<-.072 and .052<p[1]<.084 and p[2]>.004))
out=dict(pit=drop,vaults=vaults)
(g.ROOT/'validation.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2));assert drop['drop_mm']>25 and all(x['in_vault'] for x in vaults.values())

