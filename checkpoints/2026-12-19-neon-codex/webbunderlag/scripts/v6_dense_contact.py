"""Three-ray majority parity at 480 Hz with distances to exported triangles."""
from pathlib import Path
import numpy as np,sys,json
from mathutils import Vector
from mathutils.bvhtree import BVHTree
folder=Path(sys.argv[-1])
dirs=[Vector(v).normalized() for v in [(1,.0013,.0007),(.0011,1,.0017),(.0009,.0015,1)]]
def inside(tree,v):
    votes=0
    for d in dirs:
        origin=v.copy()
        for k in range(64):
            hit=tree.ray_cast(origin,d)[0]
            if hit is None:break
            origin=hit+d*1e-6
        else:raise ValueError('ray limit')
        votes+=k%2
    return votes>=2
rows=[]
for l in (4607,4626,4679):
    points=[];tri=[]
    for p in (1,2):
        stem=folder/f'sample-{l}-{p}'
        info=json.loads(stem.with_suffix('.json').read_text())
        tri.append(info['tris'])
        points.append(np.fromfile(stem.with_suffix('.bin'),np.float32).reshape(info['frames'],-1,3))
    for f,(a,b) in enumerate(zip(*points,strict=True)):
        x=[list(map(Vector,v.tolist())) for v in (a,b)]
        trees=[BVHTree.FromPolygons(v,t,all_triangles=True) for v,t in zip(x,tri)]
        peak=0;winner=None
        for p in (0,1):
            tree=trees[1-p]
            for i,v in enumerate(x[p]):
                nearest,_,j,d=tree.find_nearest(v)
                if d>peak and inside(tree,v):
                    peak=d
                    winner=(p+1,i,tri[1-p][j])
        rows.append(dict(line=l,frame=1+f/16,mm=peak*1000,hit=winner))
assert len(rows)==1059
result=dict(maximum=max(rows,key=lambda r:r['mm']),at_or_over_40=sum(r['mm']>=40 for r in rows),samples=rows)
print(folder.name,result['maximum'],result['at_or_over_40'])
Path('v6/exp_'+folder.name+'/contact-480.json').write_text(json.dumps(result))
