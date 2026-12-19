"""Run in Blender on j10. Check actual slider curves, including negative values."""
import bpy, json, numpy as np, runpy, sys, hashlib
from pathlib import Path
src=Path(bpy.data.filepath)
root=Path('v6')
assert src.resolve()==(root/'exp_j10/j10.blend').resolve()
base=runpy.run_path('scripts/v6_dense_rebase.py')
anchors=str(root/'exp_j10/anchor-map.json')
def obj(l,p):
    return bpy.data.objects[f'SK_L{l}_P{p}_Mesh']
lines=(4607,4626,4679)
def frames(l):
    return range(1,obj(l,1).users_scene[0].frame_end+1)
def pins(m):
    return sorted(base['_find_anchor_indices_for_mesh'](m,m.data.vertices,anchors))
def channels(m):
    sk=m.data.shape_keys
    keys=sk.key_blocks
    ad=sk.animation_data
    curves={fc.data_path:fc for fc in base['get_action_fcurves'](ad.action,ad)}
    coords=np.array([[v.co[:] for v in k.data] for k in keys])
    weights=np.array([[curves[k.path_from_id('value')].evaluate(f) for k in keys[1:]] for f in range(1,m.users_scene[0].frame_end+1)])
    return coords[0],coords[1:]-coords[0],weights
def feasibility():
    report={'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'units':'mm','clips':{}}
    for l in lines:
        for p in (1,2):
            m=obj(l,p)
            b,d,w=channels(m)
            ids=pins(m)
            combined=w@d.reshape(len(d),-1)
            combined=combined.reshape(len(w),len(b),3)
            lengths=np.linalg.norm(combined[:,ids],axis=2)*1000
            singles=np.linalg.norm(d[:,ids],axis=2)*1000
            rows=[]
            for f,j in zip(*np.where(lengths>21.800001)):
                i=ids[j]
                # Lower bound for ANY vector rounding to the same float32 local point.
                x=(b[i]+combined[f,i]).astype(np.float32)
                near=(x.astype(float)+np.nextafter(x,b[i].astype(np.float32)).astype(float))/2
                rows.append(dict(frame=int(f+1),vertex=i,combined=lengths[f,j],rounding_cell_min=np.linalg.norm(near-b[i])*1000))
            report['clips'][m.name]=dict(anchors=len(ids),single_max=singles.max(),combined_max=lengths.max(),over=rows)
            print(m.name,len(rows),singles.max(),lengths.max(),max((r['rounding_cell_min'] for r in rows),default=0))
    (root/'exp_m6/feasibility.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':feasibility()
