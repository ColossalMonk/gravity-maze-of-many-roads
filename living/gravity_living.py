"""GRAVITY / LIVING LABYRINTH: model-based camera feedback on real robot-driven miniature golf terrain."""
import os,sys,zipfile,xml.etree.ElementTree as E,json,math,argparse
from pathlib import Path
import numpy as np,mujoco as mj,cv2
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'gauntlet'))
from gravity_gauntlet import sub,vec,box,ik,id,rot
ZIP=ROOT.parent/'cyberwave_so101.zip'
CENTER=np.array([0.,-.315,.142]);HANDLE=np.array([.055,.135,.046]);R=.0075;FOV=.26
WAY=np.array([[-.127,-.082],[-.080,-.082],[-.038,-.061],[.006,-.087],[.064,-.077],[.120,-.044],[.122,-.003],[.077,.013],[.029,.017],[-.025,.012],[-.078,.014],[-.123,.050],[-.112,.089],[-.063,.087],[-.046,.086],[.060,.082],[.113,.081]])
Z=np.array([.024,.024,.025,.025,.022,.021,.020,.021,.023,.023,.021,.021,.020,.021,.021,.021,.021])
WIDTH=np.array([.055,.052,.050,.052,.058,.059,.054,.052,.032,.051,.056,.058,.055,.052,.047,.056])
N=len(WAY)-1; BRIDGE=9; WAIT=14; CROSS=15; GOAL=WAY[-1]; GZ=Z[-1]
SHORT=np.vstack([WAY[:5],[[.064,-.055],[.059,-.030],[.055,-.024],[.046,.009],[.045,.043],[.105,.047],[.113,.081]]])
SZ=np.r_[Z[:5],[.022,.022,.022,-.006,-.006,-.006,-.005]]
BRIDGE_CENTER=np.array([.0615,-.0425])
NAMES=['TEE & PINES','DUNE SWITCHBACK','CANYON BRIDGE','CASTLE TURN','WINDMILL','FLAG CUP']
def zone(i):return 0 if i<=3 else 1 if i<=7 else 2 if i<=10 else 3 if i<=13 else 4 if i<=15 else 5
COLORS=[[.10,.48,.31,1],[.63,.39,.13,1],[.08,.52,.63,1],[.34,.31,.55,1],[.16,.50,.34,1],[.18,.66,.34,1]]
def geom(p,tag,**kw):return sub(p,tag,**kw)
def build():
    zf=zipfile.ZipFile(ZIP);assets={n:zf.read(n) for n in zf.namelist() if n.startswith('assets/')}
    rt=E.fromstring(zf.read('mujoco_scene.xml')); wb=rt.find('worldbody')
    opt=rt.find('option');opt.set('timestep','.002');opt.set('gravity','0 0 -9.81');opt.set('iterations','100')
    vis=rt.find('visual')
    if vis is None:vis=sub(rt,'visual')
    glob=vis.find('global')
    if glob is None:glob=sub(vis,'global')
    glob.set('offwidth','1536');glob.set('offheight','1024')
    grip=next(b for b in wb.iter('body') if b.get('name','').endswith('__gripper'))
    sub(grip,'site',name='tool_coupler',pos='0.002 0 -0.098',size='.004',rgba='.12 .95 .8 1')
    sub(wb,'light',name='links_key',pos='.35 -.48 .55',dir='-.45 .25 -1',diffuse='.7 .7 .7',specular='.15 .15 .15',directional='true')
    sub(wb,'light',name='links_rim',pos='-.38 -.16 .4',dir='.8 -.35 -1',diffuse='.32 .4 .6',specular='.1 .1 .1',directional='true')
    base=sub(wb,'body',name='station',pos=vec(CENTER))
    box(base,'plinth',[0,0,-.105],[.058,.058,.029],[.07,.09,.15,1])
    box(base,'baseplate',[0,0,-.137],[.088,.088,.005],[.09,.12,.18,1])
    sub(base,'geom',name='axis_support',type='cylinder',pos='0 0 -.057',size='.018 .04',rgba='.32 .43 .52 1')
    gx=sub(base,'body',name='gimbal_x')
    sub(gx,'joint',name='tilt_x',type='hinge',axis='1 0 0',range='-.24 .24',damping='.032',armature='.00015')
    sub(gx,'geom',name='gimbal_ring',type='capsule',fromto='-.04 0 -.01 .04 0 -.01',size='.007',rgba='.26 .39 .51 1',contype='0',conaffinity='0',mass='.04')
    board=sub(gx,'body',name='board')
    sub(board,'joint',name='tilt_y',type='hinge',axis='0 1 0',range='-.24 .24',damping='.032',armature='.00015')
    # Lower park deck catches dropped marbles. All upper fairways are separate physical solids.
    box(board,'island_base',[0,0,-.025],[.158,.114,.005],[.035,.085,.135,1],mass='.070',friction='.5 .003 .0002')
    for i,(x,y,sx,sy) in enumerate([(0,-.114,.158,.002),(0,.114,.158,.002),(-.158,0,.002,.114),(.158,0,.002,.114)]):
        box(board,f'base_edge_{i}',[x,y,-.018],[sx,sy,.004],[.12,.26,.34,1],mass='.002')
    # Continuous mitered ribbon: exact shared mesh edges between convex ramp prisms.
    # The previous overlapping-cylinder approach caused millimeter ledges, so each ramp
    # now meshes into its neighbour at an identical pair of endpoints.
    meshassets=rt.find('asset')
    if meshassets is None:meshassets=sub(rt,'asset')
    XY=WAY.copy(); XY[-1]=[.096,.081]  # terminates at the cup opening
    tang=(XY[1:]-XY[:-1]);tang/=np.linalg.norm(tang,axis=1)[:,None]
    sections=[]
    for i,p in enumerate(XY):
        if i==0:tt=tang[0];miter=1.
        elif i==N:tt=tang[-1];miter=1.
        else:
            tt=tang[i-1]+tang[i];tt/=np.linalg.norm(tt);miter=min(1.32,1/max(.7,float(np.dot(tt,tang[i-1]))))
        n=np.array([-tt[1],tt[0]])
        w=(WIDTH[min(i,N-1)] if i==0 or i==N else min(WIDTH[i-1],WIDTH[i]))
        if i in [8,9]:w=.034
        if i==N:w=.050
        sections.append((np.r_[p+n*w/2*miter,Z[i]],np.r_[p-n*w/2*miter,Z[i]]))
    # The cuts are removed collision mesh cells: not painted holes.
    # (segment index -> parametric rectangles t0,t1,u0,u1).
    CUTS={1:[(.25,.77,.63,.98)],4:[(.22,.76,0,.31)],10:[(.23,.78,.69,1)],11:[(.24,.76,0,.20),(.24,.76,.80,1)]}
    NARROW={8,11}
    def pathpoint(i,t,u):
        l0,r0=sections[i];l1,r1=sections[i+1]
        return (1-t)*((1-u)*r0+u*l0)+t*((1-u)*r1+u*l1)
    faces=[(0,1,2),(0,2,3),(4,6,5),(4,7,6),(0,4,5),(0,5,1),(1,5,6),(1,6,2),(2,6,7),(2,7,3),(3,7,4),(3,4,0)]
    def tile(i,a,b,c,e,tag):
        tv=np.array([pathpoint(i,a,e),pathpoint(i,a,c),pathpoint(i,b,c),pathpoint(i,b,e)])
        bv=tv.copy();bv[:,2]-=.008;v=np.vstack([tv,bv])
        nm=f'fairwaymesh_{i:02}_{tag}'
        col=COLORS[zone(i+1)]
        sub(meshassets,'mesh',name=nm,vertex=vec(v.flatten()),face=' '.join(str(x) for f in faces for x in f))
        area=np.linalg.norm(XY[i+1]-XY[i])*WIDTH[i]*(b-a)*(e-c)
        sub(board,'geom',name=f'fairway_{i:02}_{tag}',type='mesh',mesh=nm,rgba=vec(col),mass=str(max(.00015,area*1.1)),friction=f'{.55 if zone(i+1)==1 else .36} .003 .0002')
    for i in range(N):
        cuts=CUTS.get(i,[])
        if not cuts:
            tile(i,0,1,0,1,'full')
        else:
            ts=sorted(set([0,1]+[v for a,b,c,e in cuts for v in [a,b]]));us=sorted(set([0,1]+[v for a,b,c,e in cuts for v in [c,e]]))
            k=0
            for a,b in zip(ts,ts[1:]):
                for c,e in zip(us,us[1:]):
                    if any(aa<(a+b)/2<bb and cc<(c+e)/2<ee for aa,bb,cc,ee in cuts):continue
                    tile(i,a,b,c,e,k);k+=1
            # Noncolliding gold hazard markings around each genuine opening
            for k,(a,b,c,e) in enumerate(cuts):
                corners=[pathpoint(i,a,c),pathpoint(i,a,e),pathpoint(i,b,e),pathpoint(i,b,c)]
                for j in range(4):
                    x=corners[j].copy();y=corners[(j+1)%4].copy();x[2]+=.0008;y[2]+=.0008
                    sub(board,'geom',name=f'cut_warn_{i}_{k}_{j}',type='capsule',fromto=vec(x)+' '+vec(y),size='.0009',rgba='.99 .56 .08 1',mass='0',contype='0',conaffinity='0')
        # A low safety lip on inner edge of the first through-hole, while the floor remains absent.
        if i==4:
            # A low lip on entry to the open edge notch; it is not a hidden floor.
            x=pathpoint(i,.22,.31);y=pathpoint(i,.76,.31);x[2]+=.004;y[2]+=.004
            sub(board,'geom',name='dune_notch_lip',type='capsule',fromto=vec(x)+' '+vec(y),size='.0023',rgba='.95 .55 .10 1',mass='.0008')
        if i==10:
            x=pathpoint(i,.23,.69);y=pathpoint(i,.78,.69);x[2]+=.004;y[2]+=.004
            sub(board,'geom',name='castle_notch_lip',type='capsule',fromto=vec(x)+' '+vec(y),size='.0023',rgba='.95 .55 .10 1',mass='.0008')
        if i==11:
            for u in [.20,.80]:
                x=pathpoint(i,.22,u);y=pathpoint(i,.78,u);x[2]+=.004;y[2]+=.004
                sub(board,'geom',name=f'cutbridge_inner{u}',type='capsule',fromto=vec(x)+' '+vec(y),size='.0025',rgba='.80 .86 .72 1',mass='.0008')
        if i==1:
            x=pathpoint(i,.25,.63);y=pathpoint(i,.77,.63);x[2]+=.004;y[2]+=.004
            sub(board,'geom',name='first_pit_lip',type='capsule',fromto=vec(x)+' '+vec(y),size='.0026',rgba='.95 .60 .12 1',mass='.001')
        for side,u in enumerate([0.,1.]):
            # Explicit gaps in edge rails next to notches, and unguarded bridge midspan
            spans=[(0,1)]
            if i==8 and u==0:spans=[(0,.24),(.76,1)]
            if i==11:spans=[(0,.22),(.78,1)]
            if i in [4,10] and ((i==4 and u==0) or (i==10 and u==1)):spans=[(0,.20),(.80,1)]
            if i==3:spans=[(0,.60)]
            if i==4:spans=[(.40,1)]
            for k,(a,b) in enumerate(spans):
                x=pathpoint(i,a,u);y=pathpoint(i,b,u);x[2]+=.005;y[2]+=.005
                sub(board,'geom',name=f'rail{i}_{side}_{k}',type='capsule',fromto=vec(x)+' '+vec(y),size='.0028',rgba='.78 .86 .78 1',mass=str(.001*(b-a)))
        # Orange/blue side trusses on each bridge; not beneath the midspan.
        if i in NARROW:
            for k,t in enumerate([.07,.93]):
                v=pathpoint(i,t,.5)
                for u in [.12,.88]:
                    p=pathpoint(i,t,u);low=p.copy();low[2]-=.012
                    sub(board,'geom',name=f'bridge_abut_{i}_{k}_{u}',type='capsule',fromto=vec(low)+' '+vec(p),size='.002',rgba='.50 .38 .20 1',mass='0',contype='0',conaffinity='0')
        for k,t in enumerate([.20,.50,.80]):
            p=pathpoint(i,t,.5);p[2]+=.0008
            sub(board,'geom',name=f'mark_{i}_{k}',type='sphere',pos=vec(p),size='.0014',rgba='.72 .84 .69 1',mass='0',contype='0',conaffinity='0')
    # Four real stone archways. Their posts and curved lintels have contact geometry;
    # the thin arch crest can partially occlude the ball in overhead RGB.
    for k,(i,t) in enumerate([(0,.58),(3,.48),(6,.48),(12,.48)]):
        L=pathpoint(i,t,1);Rr=pathpoint(i,t,0);mid=(L+Rr)/2;n=(L-Rr);n[2]=0;n/=np.linalg.norm(n)
        r=np.linalg.norm(L[:2]-Rr[:2])/2+.0025
        h=mid[2]+.016;paint=[[.85,.69,.31,1],[.62,.34,.15,1],[.30,.73,.83,1],[.61,.55,.78,1]][k]
        for side in [-1,1]:
            a=mid+side*r*n;b=a.copy();b[2]=h
            sub(board,'geom',name=f'arch{k}_pier{side}',type='capsule',fromto=vec(a)+' '+vec(b),size='.0034',rgba=vec(paint),mass='.0016')
            # decorated stone footing
            c=a.copy();c[2]+=.0015
            sub(board,'geom',name=f'arch{k}_base{side}',type='cylinder',pos=vec(c),size='.0054 .002',rgba='.52 .46 .35 1',mass='.0005')
        points=[mid+r*math.cos(a)*n+np.array([0,0,h-mid[2]+r*.68*math.sin(a)]) for a in np.linspace(0,np.pi,9)]
        for j in range(8):
            sub(board,'geom',name=f'arch{k}_voussoir{j}',type='capsule',fromto=vec(points[j])+' '+vec(points[j+1]),size='.0026',rgba=vec(paint if j%2==0 else [min(1,c*1.12) for c in paint[:3]]+[1]),mass='.00025')
    # Extra staggered physical pegs at fairway edges; center clearance is intentional.
    for k,(i,t,u) in enumerate([(2,.38,.17),(2,.67,.83),(3,.70,.18),(5,.52,.86),(7,.58,.13),(12,.72,.80)]):
        p=pathpoint(i,t,u);p[2]+=.007
        sub(board,'geom',name=f'challenge_pin{k}',type='cylinder',pos=vec(p),size='.0038 .007',rgba='.97 .68 .16 1',mass='.0008',friction='.5 .003 .0002')
    for i,p in enumerate(WAY[:-1]):
        sub(board,'geom',name=f'checkpoint_{i:02}',type='cylinder',pos=vec([*p,Z[i]+.001]),size='.004 .0004',rgba='.72 .90 .74 1',mass='0',contype='0',conaffinity='0')
    # Round tee pad is coplanar with first fairway, allowing varied starts without an edge spawn.
    sub(board,'geom',name='tee_pad',type='cylinder',pos=vec([*WAY[0],Z[0]-.004]),size='.028 .004',rgba='.08 .52 .34 1',mass='.003',friction='.38 .003 .0002')
    sub(board,'geom',name='tee_backrail',type='capsule',fromto='-.151 -.102 .029 -.151 -.062 .029',size='.0029',rgba='.78 .86 .75 1',mass='.001')
    # The narrow canyon has visible turquoise water far below the bridge.
    for i,(x,y,sx,sy) in enumerate([(.002,.008,.059,.035),(.067,-.033,.04,.018)]):
        box(board,f'water_{i}',[x,y,-.019],[sx,sy,.0005],[.025,.3,.49,1],False,mass='0')
    for n,x,y in [('cliff1',-.012,-.018),('cliff2',.019,.043),('cliff3',-.048,.041),('cliff4',.039,-.022)]:
        sub(board,'geom',name=n,type='ellipsoid',pos=vec([x,y,-.011]),size='.009 .012 .009',rgba='.32 .29 .36 1',contype='0',conaffinity='0',mass='0')
    # Decorative miniature pine grove and boulders beyond the path, no hidden collisions.
    for i,(x,y,s) in enumerate([(-.151,-.041,1.0),(-.108,-.039,.8),(-.07,-.027,1.15),(-.022,-.037,.75),(.149,-.087,.8),(.145,.040,.9),(-.148,.094,.8),(-.070,.055,.9)]):
        sub(board,'geom',name=f'trunk{i}',type='cylinder',pos=vec([x,y,-.008+s*.002]),size=f'{.0025*s} {.011*s}',rgba='.34 .20 .12 1',mass='0',contype='0',conaffinity='0')
        for j in range(3):
            sub(board,'geom',name=f'tree{i}_{j}',type='ellipsoid',pos=vec([x,y,-.002+s*(.009+j*.009)]),size=vec([(.012-.002*j)*s,(.010-.002*j)*s,.010*s]),rgba=vec([.08+.028*j,.38+.07*j,.23,1]),mass='0',contype='0',conaffinity='0')
    # Two physical golf bumpers on the wide dune approach (offset from center line).
    for i,(x,y,z) in enumerate([(.080,-.094,.019),(.142,-.026,.021)]):
        sub(board,'geom',name=f'bumper_{i}',type='cylinder',pos=vec([x,y,z+.008]),size='.005 .008',rgba='.96 .68 .20 1',mass='.003',friction='.5 .003 .0002')
    # Castle entrance: decorative arch above the turn, camera face open (uprights are physical).
    for i,(x,y) in enumerate([(-.143,.038),(-.101,.058)]):
        box(board,f'castle_tower{i}',[x,y,.026],[.005,.006,.019],[.45,.51,.64,1],mass='.003')
        for k in range(3):
            box(board,f'castle_cap{i}_{k}',[x-.004+k*.004,y,.046],[.0012,.004,.0025],[.83,.71,.40,1],False,mass='0')
    # Rotating windmill sweeper. Its purple tip is visually observed; motor drives only the obstacle.
    rotor=sub(board,'body',name='windmill',pos='.014 .060 .027')
    sub(rotor,'joint',name='windmill_hinge',type='hinge',axis='0 0 1',damping='.002',armature='.002')
    sub(rotor,'geom',name='windmill_hub',type='cylinder',size='.006 .008',rgba='.65 .60 .73 1',mass='.005')
    sub(rotor,'geom',name='windmill_arm',type='capsule',fromto='0 0 0 0 .027 0',size='.0035',rgba='.69 .12 .95 1',mass='.004')
    sub(rotor,'geom',name='windmill_tip',type='sphere',pos='0 .027 0',size='.005',rgba='.88 .12 1 1',mass='.001')
    sub(rotor,'geom',name='counterweight',type='box',pos='0 -.008 0',size='.004 .005 .004',rgba='.43 .47 .55 1',mass='.002')
    sub(board,'geom',name='windmill_pylon',type='cylinder',pos='.014 .060 .003',size='.006 .020',rgba='.38 .42 .48 1',mass='.004')
    sub(rt.find('actuator'),'velocity',name='windmill_motor',joint='windmill_hinge',kv='.03',ctrlrange='-2 2',forcerange='-.04 .04')
    # True recessed cup: four top slabs around a 28-mm opening and physical lower bottom/walls.
    x,y=GOAL; half=.014; col=[.19,.72,.31,1]
    def slab(n,x0,x1,y0,y1,z,col,depth=.004,coll=True):
        box(board,n,[(x0+x1)/2,(y0+y1)/2,z-depth],[(x1-x0)/2,(y1-y0)/2,depth],col,coll,mass='.004' if coll else '0',friction='.38 .003 .0002')
    slab('putting_green_west',.085,x-half,.054,.108,GZ,col)
    slab('putting_green_east',x+half,.146,.054,.108,GZ,col)
    slab('putting_green_south',x-half,x+half,.054,y-half,GZ,col)
    slab('putting_green_north',x-half,x+half,y+half,.108,GZ,col)
    # Putting-green perimeter rails retain the ball after a windy/high-speed approach.
    for n,p,sz in [('green_east_edge',[.146,.081,GZ+.006],[.002,.027,.006]),('green_south_edge',[.1155,.054,GZ+.006],[.0305,.002,.006]),('green_north_edge',[.1155,.108,GZ+.006],[.0305,.002,.006])]:
        box(board,n,p,sz,[.80,.86,.72,1],mass='.0018')
    slab('cup_bottom',x-half,x+half,y-half,y+half,GZ-.026,[.10,.18,.15,1],depth=.003)
    for i,(dx,dy,sx,sy) in enumerate([(-half-.002,0,.002,half),(half+.002,0,.002,half),(0,-half-.002,half,.002),(0,half+.002,half,.002)]):
        box(board,f'cup_wall{i}',[x+dx,y+dy,GZ-.014],[sx,sy,.012],[.85,.88,.74,1],mass='.002')
    for i,(dx,dy,sx,sy) in enumerate([(-half-.001,0,.001,half),(half+.001,0,.001,half),(0,-half-.001,half,.001),(0,half+.001,half,.001)]):
        box(board,f'cup_rim{i}',[x+dx,y+dy,GZ+.0006],[sx,sy,.0004],[.85,.9,.72,1],False,mass='0')
    sub(board,'geom',name='flagpole',type='capsule',fromto='.142 .103 .020 .142 .103 .077',size='.0014',rgba='.92 .92 .86 1',mass='0',contype='0',conaffinity='0')
    box(board,'flag',[.132,.103,.071],[.010,.001,.007],[.97,.69,.11,1],False,mass='0')
    # Branching graph: the shortcut crosses a retractable deck, drops to a lower
    # receiver, then travels below the central upper fairway to the common cup.
    def deck(name,a,b,width,col,rails=True):
        v=b-a;L=np.linalg.norm(v);X=v/L;Y=np.array([-X[1],X[0],0.]);Y/=np.linalg.norm(Y);normal=np.cross(X,Y);axes=vec(X)+' '+vec(Y);c=(a+b)/2
        box(board,name,c-normal*.003,[L/2+.001,width/2,.003],col,mass=str(L*width*.65),friction='.37 .003 .0002',xyaxes=axes)
        if rails:
            for side in [-1,1]:
                p=a+Y*side*(width/2-.001);q=b+Y*side*(width/2-.001);p[2]+=.005;q[2]+=.005
                sub(board,'geom',name=f'{name}_rail{side}',type='capsule',fromto=vec(p)+' '+vec(q),size='.0025',rgba='.78 .91 .81 1',mass='.0006')
    green=[.11,.57,.60,1]; lower=[.055,.32,.54,1]
    sub(board,'geom',name='fork_pad',type='cylinder',pos=vec([*WAY[4],Z[4]-.003]),size='.023 .003',rgba='.12 .58 .55 1',mass='.002')
    deck('shortcut_entry',np.r_[WAY[4],Z[4]],np.r_[SHORT[5],SZ[5]],.040,green,False)
    # bridge platform is a real moving body, with a saturated blue visual marker.
    bridge=sub(board,'body',name='shortcut_bridge',pos=vec([*BRIDGE_CENTER,.018]))
    sub(bridge,'joint',name='bridge_slide',type='slide',axis='-1 0 0',range='0 .047',damping='.08',armature='.001')
    box(bridge,'moving_bridge_floor',[0,0,0],[.021,.0139,.004],[.10,.54,.62,1],mass='.009',friction='.37 .003 .0002')
    box(bridge,'bridge_blue_marker',[0,0,.0048],[.006,.009,.0007],[.025,.025,1,1],False,mass='0')
    for side in [-1,1]:box(bridge,f'bridge_rail{side}',[side*.020,0,.007],[.0018,.0139,.004],[.86,.96,.85,1],mass='.0006')
    sub(rt.find('actuator'),'position',name='shortcut_bridge_motor',joint='bridge_slide',kp='15',ctrlrange='0 .047',forcerange='-1 1')
    deck('shortcut_launch',np.r_[SHORT[6],SZ[6]],np.r_[SHORT[7],SZ[7]],.040,green,True)
    # At the end of launch, the ball is unsupported until the lower landing.
    # Receiver begins underneath the launch edge and continues through the real crossover.
    a=np.array([.055,-.036,-.006])
    deck('lower_landing',a,np.r_[SHORT[8],SZ[8]],.047,lower,True)
    deck('lower_underpass',np.r_[SHORT[8],SZ[8]],np.r_[SHORT[9],SZ[9]],.046,lower,True)
    sub(board,'geom',name='lower_turn_pad',type='cylinder',pos='.045 .043 -.009',size='.030 .003',rgba='.055 .32 .54 1',mass='.004',friction='.38 .003 .0002')
    sub(board,'geom',name='lower_turn_guard',type='capsule',fromto='.018 .069 -.001 .072 .069 -.001',size='.0032',rgba='.77 .92 .90 1',mass='.001')
    sub(board,'geom',name='lower_turn_west_guard',type='capsule',fromto='.017 .030 -.001 .017 .069 -.001',size='.0032',rgba='.77 .92 .90 1',mass='.001')
    deck('lower_exit',np.r_[SHORT[9],SZ[9]],np.r_[SHORT[10],SZ[10]],.046,lower,False)
    sub(board,'geom',name='lower_exit_south_rail',type='capsule',fromto='.072 .022 -.001 .119 .024 -.001',size='.0025',rgba='.78 .91 .81 1',mass='.001')
    sub(board,'geom',name='lower_exit_north_rail',type='capsule',fromto='.062 .067 -.001 .093 .069 -.001',size='.0025',rgba='.78 .91 .81 1',mass='.001')
    sub(board,'geom',name='lower_turn2_pad',type='cylinder',pos='.105 .047 -.009',size='.027 .003',rgba='.055 .32 .54 1',mass='.004')
    sub(board,'geom',name='lower_turn2_edgerail',type='capsule',fromto='.131 .027 -.001 .132 .066 -.001',size='.0028',rgba='.78 .91 .81 1',mass='.001')
    deck('lower_vault_approach',np.r_[SHORT[10],SZ[10]],np.r_[[.113,.069],-.005],.040,lower,False)
    # lower entrance joins the same physical cup, not a separate goal.
    deck('lower_cup_entry',np.r_[[.113,.069],-.005],np.r_[[.113,.077],-.005],.027,[.10,.40,.34,1],False)
    # Remove the cup's south wall, leaving an entrance below the upper floor.
    for elem in list(board):
        if elem.tag=='geom' and elem.get('name')=='cup_wall2':board.remove(elem)
    # Pressure switches are separate collidable contact panels, connected to a latch.
    box(board,'upper_pressure_plate',[.063,.082,.02036],[.021,.021,.0007],[.06,.95,.7,1],mass='.001',friction='.40 .003 .0002')
    box(board,'lower_pressure_plate',[.098,.047,-.00664],[.020,.020,.0007],[.06,.95,.7,1],mass='.001',friction='.4 .003 .0002')
    # Physically moving shutters, independent environmental motors.
    upper_gate=sub(board,'body',name='upper_vault_gate',pos='.085 .082 .031')
    sub(upper_gate,'joint',name='upper_gate_slide',type='slide',axis='0 1 0',range='0 .050',damping='.08',armature='.001')
    box(upper_gate,'upper_gate_bar',[0,0,0],[.0027,.023,.010],[.95,.55,.10,1],mass='.008')
    sub(rt.find('actuator'),'position',name='upper_vault_motor',joint='upper_gate_slide',kp='18',ctrlrange='0 .050',forcerange='-1 1')
    lower_gate=sub(board,'body',name='lower_vault_gate',pos='.113 .064 .003')
    sub(lower_gate,'joint',name='lower_gate_slide',type='slide',axis='1 0 0',range='0 .043',damping='.065',armature='.001')
    box(lower_gate,'lower_gate_bar',[0,0,0],[.019,.0027,.009],[.93,.54,.10,1],mass='.006')
    sub(rt.find('actuator'),'position',name='lower_vault_motor',joint='lower_gate_slide',kp='18',ctrlrange='0 .043',forcerange='-1 1')
    # A physical interlock blocks the shortcut before the bridge withdraws.
    interlock=sub(board,'body',name='bridge_interlock',pos='.064 -.054 .036')
    sub(interlock,'joint',name='interlock_slide',type='slide',axis='-1 0 0',range='0 .047',damping='.08',armature='.001')
    box(interlock,'interlock_bar',[0,0,0],[.021,.0015,.006],[.96,.55,.13,1],mass='.007')
    sub(rt.find('actuator'),'position',name='interlock_motor',joint='interlock_slide',kp='40',ctrlrange='0 .047',forcerange='-2 2')

    # An opaque tunnel roof, collision-enabled posts; actual RGB ball is partially/fully hidden.
    box(board,'blind_tunnel_roof',[-.091,.088,.049],[.015,.035,.003],[.30,.35,.48,1],mass='.004')
    for side in [-1,1]:
        box(board,f'tunnel_column{side}',[-.091,.088+side*.035,.035],[.015,.0025,.012],[.42,.48,.58,1],mass='.001')
    # Decorative lower-path guide stripes (not collision).
    for i in [8,9,10]:
        c=np.r_[SHORT[i],SZ[i]+.0009]
        sub(board,'geom',name=f'lower_marker{i}',type='cylinder',pos=vec(c),size='.004 .0006',rgba='.10 .80 .80 1',mass='0',contype='0',conaffinity='0')
    # Track handle remains a passive spherical coupling, not a direct gimbal actuator.
    sub(board,'geom',name='handle_stem',type='capsule',fromto=vec([.08,.107,-.011])+' '+vec(HANDLE),size='.0045',rgba='.80 .58 .19 1',mass='.010',contype='0',conaffinity='0')
    sub(board,'geom',name='handle_ball',type='sphere',pos=vec(HANDLE),size='.008',rgba='.92 .65 .22 1',mass='.006',contype='0',conaffinity='0')
    sub(board,'site',name='board_coupler',pos=vec(HANDLE),size='.004',rgba='1 .75 .3 1')
    sub(board,'camera',name='tracker',pos='0 0 .50',xyaxes='1 0 0 0 1 0',projection='orthographic',fovy=str(FOV))
    sub(board,'camera',name='lower_tracker',pos='0 0 .0125',xyaxes='1 0 0 0 1 0',projection='orthographic',fovy=str(FOV))
    sub(board,'camera',name='upper_tracker',pos='0 0 .044',xyaxes='1 0 0 0 1 0',projection='orthographic',fovy=str(FOV))
    vmap=vis.find('map')
    if vmap is None:vmap=sub(vis,'map')
    vmap.set('znear','.0005')
    ball=sub(wb,'body',name='marble',pos=vec(CENTER+np.r_[WAY[0],Z[0]+R+.001]))
    sub(ball,'freejoint',name='marble_joint')
    sub(ball,'geom',name='marble_geom',type='sphere',size=str(R),rgba='1 .025 .045 1',mass='.006',friction='.30 .0018 .00012',condim='6',solref='.006 1')
    eq=rt.find('equality')
    if eq is None:eq=sub(rt,'equality')
    sub(eq,'connect',name='mechanical_link',site1='tool_coupler',site2='board_coupler',solref='.012 1',solimp='.98 .999 .001')
    ct=rt.find('contact')
    if ct is None:ct=sub(rt,'contact')
    for a,b in [('station','gimbal_x'),('station','board'),('gimbal_x','board')]:sub(ct,'exclude',body1=a,body2=b)
    xml=E.tostring(rt,encoding='unicode')
    return mj.MjModel.from_xml_string(xml,assets),xml
def centroid(frame,kind):
    f=frame.astype(np.int16);r,g,b=f[:,:,0],f[:,:,1],f[:,:,2]
    if kind=='ball':mask=(r>110)&(r>2.1*g)&(r>2.1*b)
    elif kind=='bridge':mask=(b>125)&(b>2.7*r)&(b>2.7*g)
    else:mask=(b>100)&(r>1.45*g)&(b>1.7*g)&(b>.85*r)
    n,_,stats,c=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    if n<2:return None
    k=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    if stats[k,cv2.CC_STAT_AREA]<8:return None
    u,v=c[k];h,w=frame.shape[:2];return np.array([(u-(w-1)/2)*FOV/h,((h-1)/2-v)*FOV/h])
def run(seed=42,duration=100,record=False,render=False,scenario='open',close_at=10.0,disturb=False):
    m,xml=build();d=mj.MjData(m);s=mj.MjData(m);rng=np.random.default_rng(seed)
    site=id(m,mj.mjtObj.mjOBJ_SITE,'tool_coupler'); bs=id(m,mj.mjtObj.mjOBJ_SITE,'board_coupler')
    board=id(m,mj.mjtObj.mjOBJ_BODY,'board');ball=id(m,mj.mjtObj.mjOBJ_BODY,'marble')
    bq=m.jnt_qposadr[id(m,mj.mjtObj.mjOBJ_JOINT,'marble_joint')]
    rq=m.jnt_qposadr[id(m,mj.mjtObj.mjOBJ_JOINT,'windmill_hinge')]
    start=WAY[0]+rng.uniform([-.003,-.003],[.003,.003]);d.qpos[bq:bq+3]=CENTER+np.r_[start,Z[0]+R+.001];d.qpos[bq+3:bq+7]=[1,0,0,0]
    best=None;pool=[]
    for j in range(2000):
        cand=np.r_[rng.uniform(m.jnt_range[:5,0]+.01,m.jnt_range[:5,1]-.01),.2]
        s.qpos[:6]=cand;mj.mj_forward(m,s);p=s.site_xpos[site];direction=s.site_xmat[site].reshape(3,3)[:,2]
        pool.append((np.linalg.norm(p-CENTER-HANDLE)+.012*(1-direction[2]),cand))
    pool.sort(key=lambda x:x[0])
    for _,cand in pool[:30]:
        q,err,ori=ik(m,s,CENTER+HANDLE,cand,site)
        if best is None or err+.003*ori<best[0]:best=(err+.003*ori,q,err,ori)
    q=best[1];d.qpos[:6]=q;d.ctrl[:6]=q;phase=float(rng.uniform(0,2*np.pi));d.qpos[rq]=phase;d.ctrl[6]=.85
    bj=m.jnt_qposadr[id(m,mj.mjtObj.mjOBJ_JOINT,'bridge_slide')];d.qpos[bj]=.047 if scenario=='closed' else 0.;d.ctrl[7]=d.qpos[bj];d.ctrl[8:10]=0.;ij=m.jnt_qposadr[id(m,mj.mjtObj.mjOBJ_JOINT,'interlock_slide')];d.qpos[ij]=0. if scenario=='closed' else .047;d.ctrl[10]=d.qpos[ij];mj.mj_forward(m,d)
    print('init',seed,'IKerr',best[2],'phase',phase,'contacts',d.ncon,flush=True)
    if best[2]>.002:return dict(success=False,reason='IK initialization unreachable')
    rr=mj.Renderer(m,height=240,width=320)
    def local():return d.xmat[board].reshape(3,3).T@(d.xpos[ball]-d.xpos[board])
    if render:
        rr.update_scene(d,camera='tracker');fr=rr.render();cv2.imwrite(str(ROOT/'tracker.jpg'),cv2.cvtColor(fr,cv2.COLOR_RGB2BGR));print('camera start',centroid(fr,'ball'),local(),flush=True)
    dt=.06;steps=int(round(dt/m.opt.timestep));idx=1;prev=start.copy();velocity=np.zeros(2);angles=np.zeros(2);outer_i=np.zeros(2);tilt_bias=np.zeros(2)
    way=WAY;zway=Z;mode='approach';branch='undecided';plan_events=[];replans=0;backtracks=0;unlocked=False;plate_hit=None;plate_time=None
    poses=[];logs=[];ctrls=[];errors=[];missing=0;blind_streak=0;maxblind=0;reacquired=0;lower_camera_frames=0;upper_camera_frames=0;upper_fallback_active=False;gate_hold=0.;safe_since=None;was_safe=False;impulse=False;fail='timeout';contact_steps=0;hold=0;gate_events=[];stall_anchor=start.copy();stall_t=0.;stall_idx=1;recover_until=0.;recover_target=start.copy();recoveries=0
    g1=id(m,mj.mjtObj.mjOBJ_GEOM,'windmill_arm');g2=id(m,mj.mjtObj.mjOBJ_GEOM,'windmill_tip');gb=id(m,mj.mjtObj.mjOBJ_GEOM,'marble_geom')
    plate_ids={id(m,mj.mjtObj.mjOBJ_GEOM,n):n for n in ['upper_pressure_plate','lower_pressure_plate']}
    lower_enter=False;underpass=False;drop_start=None;drop_mm=0.;last_visible=0.
    def modecode():
        return {'approach':0,'short':1,'return':2,'long':3}[mode]
    for k in range(int(duration/dt)):
        gt=local();rr.update_scene(d,camera='tracker');fr=rr.render();meas=centroid(fr,'ball');blade=centroid(fr,'blade');bridge=centroid(fr,'bridge')
        if mode=='short' and idx>=8 and (idx>=10 or blind_streak>=12) and (meas is None or idx>=10):
            rr.update_scene(d,camera='lower_tracker');secondary=centroid(rr.render(),'ball')
            if secondary is not None:meas=secondary;lower_camera_frames+=1
        if meas is not None:upper_fallback_active=False
        if mode!='short' and meas is None and (blind_streak>=10 or upper_fallback_active):
            upper_fallback_active=True;rr.update_scene(d,camera='upper_tracker');secondary=centroid(rr.render(),'ball')
            if secondary is not None:meas=secondary;upper_camera_frames+=1
        bridge_open=bridge is not None and abs(bridge[0]-BRIDGE_CENTER[0])<.010 and abs(bridge[1]-BRIDGE_CENTER[1])<.014
        visible=meas is not None
        edge=way[idx]-way[max(0,idx-1)];L=max(np.linalg.norm(edge),.001);unit=edge/L
        if mode=='short' and idx in [8,9]:unit=np.array([0.,1.])
        if not visible:
            missing+=1;blind_streak+=1;maxblind=max(maxblind,blind_streak)
            # Propagate along the known tunnel centerline, not simulator object state.
            speedpred=np.clip(float(np.dot(velocity,unit)),.022,.065)
            velocity=.55*velocity+.45*unit*speedpred
            obs=prev+velocity*dt
        else:
            obs=meas
            if blind_streak:
                reacquired+=1;print('RGB reacquired after',blind_streak,'frames',flush=True);velocity=unit*.025;blind_streak=0
            else:velocity=.48*velocity+.52*(obs-prev)/dt
            errors.append(float(np.linalg.norm(obs-gt[:2])));last_visible=float(d.time)
        prev=obs.copy()
        safe=blade is not None and blade[1]<.061
        if safe and not was_safe:safe_since=float(d.time);gate_events.append(['safe',float(d.time)])
        if not safe and was_safe:safe_since=None;gate_events.append(['blocked',float(d.time)])
        was_safe=safe
        gate_ready=bool(safe and safe_since is not None and d.time-safe_since<2.7 and np.linalg.norm(velocity)<.055)
        ismain=mode!='short'
        if mode=='long' and idx==WAIT and not gate_ready and np.linalg.norm(obs-way[idx])<.022:gate_hold+=dt
        # A changing physical bridge is observed visually. Reverse to fork before gap if it is no longer aligned.
        if mode=='short' and idx in [5,6] and not bridge_open and obs[1]<-.048:
            mode='return';way=WAY;zway=Z;idx=4;replans+=1;outer_i[:]=0;recover_until=0
            plan_events.append(['bridge moved / reverse to fork',float(d.time),obs.tolist()]);print('REPLAN: bridge moved; reverse to fork',flush=True)
        actual_cup=bool(np.max(np.abs(gt[:2]-GOAL))<.013 and gt[2]<GZ-.007 and gt[2]>-.010)
        if actual_cup and unlocked:
            hold+=1
            if hold>=5:fail='';break
        else:hold=0
        nway=len(way)-1
        reached=np.linalg.norm(obs-way[idx])<(.009 if idx in [1,BRIDGE-1,BRIDGE,WAIT] and ismain else .013)
        if mode=='return':
            reached=np.linalg.norm(obs-WAY[4])<.018 and obs[1]<-.071 and np.linalg.norm(velocity)<.060
        elif mode=='short':
            # A slightly more precise checkpoint immediately before the moving bridge.
            if idx==5:reached=np.linalg.norm(obs-way[idx])<.009 and bridge_open
            elif idx==6:reached=obs[1]>-.036 and abs(obs[0]-.059)<.024
            elif idx==7:reached=obs[1]>-.027 and abs(obs[0]-.055)<.026
            elif idx in [8,9]:reached=visible and obs[1]>way[idx,1]-.008 and abs(obs[0]-way[idx,0])<.031
            elif idx==10:reached=visible and unlocked and np.linalg.norm(obs-way[idx])<.017
        else:
            if idx<nway and idx not in [1,4,BRIDGE-1,BRIDGE,WAIT,CROSS]:
                b=way[idx+1]-way[idx]; f=float(np.dot(obs-way[idx],b)/np.dot(b,b));lat=np.linalg.norm(obs-(way[idx]+np.clip(f,0,1)*b))
                reached=reached or (.18<f<1.15 and lat<WIDTH[idx]/2-.003)
            if idx==4:reached=np.linalg.norm(obs-way[idx])<.014
            if idx==WAIT:reached=np.linalg.norm(obs-way[idx])<.018 and gate_ready
            if idx==15:reached=unlocked and np.linalg.norm(obs-way[idx])<.025
        if not visible and mode!='short':reached=False
        if idx<nway and reached:
            if mode=='approach' and idx==4:
                if bridge_open:mode='short';branch='short';way=SHORT;zway=SZ;plan_events.append(['shortcut available',float(d.time),obs.tolist()])
                else:mode='long';branch='long';plan_events.append(['shortcut blocked / long route',float(d.time),obs.tolist()])
                print('ROUTE',mode,'t',round(d.time,2),flush=True)
            elif mode=='return' and idx==4:
                mode='long';branch='long';backtracks+=1;plan_events.append(['back at fork / long route',float(d.time),obs.tolist()]);print('BACKTRACK COMPLETE',flush=True)
            idx+=1;outer_i[:]=0;recover_until=0;print('checkpoint',idx,mode,'t',round(d.time,2),'xy',np.round(obs,3),flush=True)
        nway=len(way)-1;edge=way[idx]-way[idx-1];L=max(np.linalg.norm(edge),.001);unit=edge/L
        grade=(zway[idx]-zway[idx-1])/max(L,.015);grad=unit*grade
        if mode=='return':
            # return along prior shortcut approach, rather than an arbitrary slope.
            edge=WAY[4]-SHORT[5];L=np.linalg.norm(edge);unit=edge/L;grad=np.zeros(2);grade=0.
        e=way[idx]-obs;speed=.025 if mode=='long' and idx==WAIT else (.030 if idx in [1,2,4,5,8,9,10,11,12,13,nway] else .044)
        if mode=='short':
            speed=.023 if idx<=6 else .033
            if idx in [7,8]:grade=0.;grad=np.zeros(2) # controlled physical drop, not a steep ramp
        elif mode=='return':
            speed=.023
        elif idx in [2,5,9,11,12]:
            f0=float(np.dot(obs-way[idx-1],edge)/(L*L)); f=np.clip(f0+.34,0,1);off={2:-.004,5:.005,9:0,11:-.004,12:0}[idx]
            perp=np.array([-edge[1],edge[0]])/L;aim=way[idx-1]+f*edge+perp*off*math.sin(math.pi*f)
            if f0<.80:e=aim-obs
        if mode=='short' and idx in [8,9]:
            e=np.array([.045-obs[0],.045-obs[1]]) if visible else np.array([0.,.018]);speed=.030
            unit=np.array([0.,1.]);grad=np.zeros(2);grade=0.
        if not visible:
            # Hold a modest tangential rolling command until actual reacquisition.
            e=unit*.016;speed=.032
        if idx!=stall_idx or np.linalg.norm(obs-stall_anchor)>.007:
            if idx!=stall_idx:recover_until=0.
            stall_idx=idx;stall_anchor=obs.copy();stall_t=float(d.time)
        if visible and (idx not in [WAIT,nway] or (idx==WAIT and np.linalg.norm(obs-way[idx])>.026)) and d.time>recover_until and d.time-stall_t>1.65 and np.linalg.norm(velocity)<.012:
            t=np.clip(float(np.dot(obs-way[idx-1],edge)/(L*L)),0,1);center=way[idx-1]+t*edge;perp=np.array([-edge[1],edge[0]])/L
            off={2:-.005,5:.004,11:-.005}.get(idx,0.) if mode!='short' else 0.
            recover_target=center+perp*off-unit*.009;recover_until=float(d.time)+1.05;recoveries+=1;stall_t=float(d.time);outer_i[:]=0
            print('recenter',idx,mode,'t',round(d.time,2),flush=True)
        recovering=d.time<recover_until
        if recovering and visible:e=recover_target-obs;speed=.022;outer_i*=.30
        outer_i=np.clip(outer_i+e*dt,-.018,.018)
        if (mode=='long' and idx==WAIT) or not visible:outer_i*=.70
        desired=np.clip(e*3.7+outer_i*.5,-speed,speed)
        acc=np.clip((desired-velocity)*5.+outer_i*12.,-1.3,1.3)
        fraction=float(np.dot(obs-way[idx-1],edge)/(L*L));ff=grad*(.9 if grade>0 else .9*np.clip(fraction*4,0,1))
        ta=np.array([-(acc[1]/6.8+ff[1]),acc[0]/6.8+ff[0]]);ta=np.clip(ta,-.18,.18)
        if not visible and mode=='short' and idx in [8,9]:ta[0]=min(ta[0],-.038);ta[1]=0.
        tilt_bias=np.clip(tilt_bias+1.2*dt*(ta-d.qpos[6:8]),-.10,.10);angles=.65*angles+.35*np.clip(ta+tilt_bias,-.20,.20)
        q,err,_=ik(m,s,CENTER+rot(*angles)@HANDLE,q,site);d.ctrl[:6]=q
        for _ in range(steps):
            if disturb and 7.0<=d.time<7.09:d.xfrc_applied[ball,:3]=[0,-.008,0];impulse=True
            else:d.xfrc_applied[ball,:3]=0
            d.ctrl[6]=.85
            d.ctrl[7]=.047 if scenario=='closed' or (scenario=='change' and d.time>=close_at) else 0.
            d.ctrl[8]=.050 if unlocked else 0.;d.ctrl[9]=.043 if unlocked else 0.;d.ctrl[10]=0. if d.ctrl[7]>.01 else .047
            mj.mj_step(m,d)
            for j in range(d.ncon):
                c=d.contact[j]
                if gb in [c.geom1,c.geom2]:
                    other=c.geom2 if gb==c.geom1 else c.geom1
                    if other in [g1,g2]:contact_steps+=1
                    if other in plate_ids and not unlocked:
                        unlocked=True;plate_hit=plate_ids[other];plate_time=float(d.time);print('CONTACT LATCH',plate_hit,'t',round(plate_time,2),flush=True)
        loc=local()
        if mode=='short' and idx>=7 and drop_start is None:drop_start=float(loc[2])
        if mode=='short' and idx>=7 and loc[2]<.009:
            lower_enter=True
            if drop_start is not None:drop_mm=max(drop_mm,(drop_start-loc[2])*1000)
        if mode=='short' and lower_enter and -.006<loc[1]<.036:underpass=True
        if record:
            poses.append(d.qpos.copy());ctrls.append(d.ctrl.copy());logs.append([d.time,idx,*gt,*obs,*angles,*d.qpos[6:8],modecode(),int(bridge_open),int(visible),int(unlocked),int(recovering),blind_streak,gate_hold])
        if k%50==0:print('t',round(d.time,1),'idx',idx,mode,'gt',np.round(gt,3),'obs',np.round(obs,3),'bridge',bridge_open,'visible',visible,'latch',unlocked,flush=True)
        if not np.isfinite(d.qpos).all():fail='unstable';break
        if loc[2]<-.009 and not actual_cup:fail='fell to catch tray';break
    final=local();out=dict(seed=seed,scenario=scenario,success=fail=='',reason=fail,route=branch,mode=mode,checkpoints=nway if fail=='' else idx-1,route_nodes=nway,sim_time=float(d.time),final_board_xyz_mm=(final*1000).tolist(),goal_error_mm=float(np.linalg.norm(final[:2]-GOAL)*1000),mean_tracker_error_mm=float(np.mean(errors)*1000),missing_frames=missing,max_blind_seconds=maxblind*dt,reacquired=reacquired,lower_camera_frames=lower_camera_frames,upper_camera_frames=upper_camera_frames,replans=replans,backtracks=backtracks,plan_events=plan_events,pressure_contact=plate_hit,pressure_time=plate_time,gate_unlocked=unlocked,lower_enter=lower_enter,underpass=underpass,physical_drop_mm=drop_mm,recoveries=recoveries,windmill_contact_steps=contact_steps,disturbance=impulse)
    print(json.dumps(out),flush=True);rr.close()
    if record:
        suffix=f'{scenario}_{seed}'+('_kick' if disturb else '')
        np.savez_compressed(ROOT/f'run_{suffix}.npz',qpos=np.array(poses),log=np.array(logs),ctrl=np.array(ctrls));(ROOT/f'metrics_{suffix}.json').write_text(json.dumps(out,indent=2));(ROOT/'living_scene.xml').write_text(xml)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=42);p.add_argument('--duration',type=float,default=100);p.add_argument('--record',action='store_true');p.add_argument('--render',action='store_true');p.add_argument('--scenario',choices=['open','closed','change'],default='open');p.add_argument('--close-at',type=float,default=10.);p.add_argument('--disturb',action='store_true');a=p.parse_args();run(a.seed,a.duration,a.record,a.render,a.scenario,a.close_at,a.disturb)














