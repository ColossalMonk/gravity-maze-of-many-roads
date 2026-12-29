"""Validate the actual saved marble positions independently from the controller."""
import gravity_maze as g, numpy as np, json
from pathlib import Path
R=Path(__file__).parent
report={}
for fn in sorted(R.glob('metrics_*.json')):
    seed=fn.stem.split('_')[-1]
    met=json.loads(fn.read_text());run=np.load(R/f'run_{seed}.npz');l=run['log'];xyz=l[:,2:5]
    crossings={}
    for name,y in [('south',-.036),('north',.036)]:
        near=(np.abs(xyz[:,0])<.014)&(np.abs(xyz[:,1]-y)<.013)
        hi=xyz[near&(xyz[:,2]>.020),2];lo=xyz[near&(xyz[:,2]<.015),2]
        crossings[name]={'upper_samples':int(len(hi)),'lower_samples':int(len(lo)),'upper_median_mm':float(np.median(hi)*1000) if len(hi) else None,'lower_median_mm':float(np.median(lo)*1000) if len(lo) else None}
    xyzfinal=np.array(met['final_xyz_mm'])/1000;goal=bool(np.max(np.abs(xyzfinal[:2]-g.P['R1'][:2]))<=g.HALF+.001 and .005<xyzfinal[2]<.012)
    bounce=met.get('bounce')
    report[seed]={'success_reported':met['success'],'physical_goal_tile':goal,'targets':len(met['target_contacts']),'route_edges':met['reached_nodes'],'crossings':crossings,'min_z_mm':float(xyz[:,2].min()*1000),'max_z_mm':float(xyz[:,2].max()*1000),'rebound_reversal':bool(bounce and bounce['in_vx']>0 and bounce['min_vx']<0),'verified':bool(met['success'] and goal and len(met['target_contacts'])==5 and all(x['upper_samples'] and x['lower_samples'] for x in crossings.values()) and bounce and bounce['in_vx']>0 and bounce['min_vx']<0)}
(R/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

