"""Three-life autonomous arcade mode. Each lost life starts an independent new simulation."""
import argparse,json
import gravity_gauntlet as g
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--lives',type=int,default=3);p.add_argument('--duration',type=float,default=65);p.add_argument('--record',action='store_true');p.add_argument('--disturb',action='store_true');args=p.parse_args()
assert 1<=args.lives<=5
runs=[];score=0
for life in range(args.lives):
    seed=args.seed+life*97
    print(f'ARCADE attempt {life+1}/{args.lives} seed {seed}',flush=True)
    r=g.run(seed,'rgb',args.duration,args.record,False,args.disturb);runs.append(r)
    score=100*r.get('checkpoints',0)+(max(0,600-int(10*r['sim_time'])) if r.get('success') else 0)
    if r.get('success'):break
print(json.dumps(dict(cleared=bool(r.get('success')),lives_remaining=args.lives-len(runs)+(1 if r.get('success') else 0),score=score,attempts=runs),indent=2))

