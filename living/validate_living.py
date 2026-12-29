"""Verify physical final states in the original exported SO-101 model plus living course."""
import gravity_living as g, numpy as np,mujoco as m,json
R=g.ROOT;model,_=g.build();d=m.MjData(model);board=g.id(model,m.mjtObj.mjOBJ_BODY,'board');ball=g.id(model,m.mjtObj.mjOBJ_BODY,'marble')
def jadr(n):return model.jnt_qposadr[g.id(model,m.mjtObj.mjOBJ_JOINT,n)]
jbridge=jadr('bridge_slide');jupper=jadr('upper_gate_slide');jlower=jadr('lower_gate_slide')
out={}
for k in ['open','closed','change']:
 r=np.load(R/f'run_{k}_42.npz');mt=json.loads((R/f'metrics_{k}_42.json').read_text());q=r['qpos'];log=r['log']
 d.qpos[:]=q[-1];m.mj_forward(model,d);p=d.xmat[board].reshape(3,3).T@(d.xpos[ball]-d.xpos[board])
 outcome=dict(cup_local_xyz_mm=(p*1000).tolist(),physically_in_cup=bool(np.max(np.abs(p[:2]-g.GOAL))<.014 and -.010<p[2]<g.GZ-.007),bridge_initial_mm=float(q[0,jbridge]*1000),bridge_final_mm=float(q[-1,jbridge]*1000),bridge_range_mm=float(np.ptp(q[:,jbridge])*1000),upper_gate_final_mm=float(q[-1,jupper]*1000),lower_gate_final_mm=float(q[-1,jlower]*1000),contact_latch=mt['pressure_contact'],replans=mt['replans'],backtracks=mt['backtracks'],primary_blind_prediction_seconds=mt['max_blind_seconds'])
 if k=='change':
    e=mt['plan_events']; t0=e[1][1];t1=e[2][1];i0=np.argmin(np.abs(log[:,0]-t0));i1=np.argmin(np.abs(log[:,0]-t1))
    window=[]
    for ii in range(max(0,i0-2),min(len(q),i1+7)):
        d.qpos[:]=q[ii];m.mj_forward(model,d);pp=d.xmat[board].reshape(3,3).T@(d.xpos[ball]-d.xpos[board]);window.append(pp[:2])
    arr=np.array(window);peak=int(np.argmax(arr[:,1]));outcome['actual_north_to_south_reversal_mm']=float((arr[peak,1]-np.min(arr[peak:,1]))*1000)
 if k=='open':
    outcome['drop_mm']=mt['physical_drop_mm'];outcome['underpass']=mt['underpass']
 out[k]=outcome
(R/'validation.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));assert all(x['physically_in_cup'] and x['contact_latch'] is not None for x in out.values());assert out['change']['bridge_range_mm']>35 and out['change']['replans']==1 and out['change']['backtracks']==1


