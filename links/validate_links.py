import gravity_links as g, numpy as np,mujoco as m,json
model,_=g.build(); d=m.MjData(model); ball=g.id(model,m.mjtObj.mjOBJ_BODY,'marble');board=g.id(model,m.mjtObj.mjOBJ_BODY,'board')
results={}
for name in ['run_42.npz','run_7.npz','run_91_kick.npz','run_42_phase3.14159.npz']:
    run=np.load(g.ROOT/name);d.qpos[:]=run['qpos'][-1];m.mj_forward(model,d);p=d.xmat[board].reshape(3,3).T@(d.xpos[ball]-d.xpos[board])
    results[name]=dict(local_xyz_mm=(p*1000).tolist(),in_recessed_cup=bool(np.max(np.abs(p[:2]-g.GOAL))<.014 and p[2]<g.GZ-.007))
out=dict(course_centerline_m=float(np.linalg.norm(np.diff(g.WAY,axis=0),axis=1).sum()),terrain_elevation_mm=[float(g.Z.min()*1000),float(g.Z.max()*1000)],cup_depth_mm=26,results=results)
(g.ROOT/'validation.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2));assert all(x['in_recessed_cup'] for x in results.values())

