"""Blender on j10, arguments: tag, scratch, reconstructed m17."""
import sys,runpy,json,bpy,bmesh,numpy as np
from pathlib import Path
from mathutils import Vector
tag,scratch,parent=sys.argv[-3:]
sys.argv=['s','--','m17',scratch]
api=runpy.run_path('scripts/v6_surface_trials.py')
out=Path('v6/exp_'+tag)
report=json.loads(Path('v6/exp_m17/trial.json').read_text())
report.update(tag=tag,parent='m17')
for k in ('obj','pins','channels','poses','lines','matrices','weights','samples','branch','norm'):
    globals()[k]=api[k]
base_faces=[(list(f.vertices),f.material_index) for f in obj(4607,2).data.polygons]
bpy.ops.wm.open_mainfile(filepath=parent,use_scripts=False)
audit=api['audit']
audit.__globals__.update(tag=tag,out=out,report=report,dest=Path(scratch)/(tag+'.blend'))
pulse=runpy.run_path('scripts/v6_patch_search.py',init_globals=api)['pulse']
zone=set(range(128,188))|set(range(653,663))|set(range(853,863))
def groups(m,i):
    return {m.vertex_groups[g.group].name:g.weight for g in m.data.vertices[i].groups}
def reweight(m):
    # Shift the outer collar toward thorax support, leaving anchor weights intact.
    for i in sorted(zone-set(pins(m))):
        v=m.data.vertices[i]
        side='L' if v.co.x>0 else 'R'
        g=groups(m,i)
        target='spine_03' if abs(v.co.x)<.09 else 'shoulder_bi_'+side
        a=.32 if i<172 else .14
        g={k:w*(1-a) for k,w in g.items()}
        k=m.name[:12]+target
        g[k]=g.get(k,0)+a
        for name in g:m.vertex_groups[name].remove([i])
        g=dict(sorted(g.items(),key=lambda x:-x[1])[:4])
        for name,w in g.items():m.vertex_groups[name].add([i],w/sum(g.values()),'REPLACE')
    m.data.update()
def diagnostic():
    m=obj(4626,2)
    sc=m.users_scene[0];bpy.context.window.scene=sc;sc.frame_set(19)
    dg=bpy.context.evaluated_depsgraph_get()
    arm=m.find_armature()
    result={'degrees':{b.name:np.degrees(b.matrix_basis.to_quaternion().angle) for b in arm.pose.bones if any(k in b.name for k in ('clavicle','neck','upper_arm','shoulder_bi','spine_03'))}}
    b,d,w=channels(m)
    y=b+np.einsum('k,kvc->vc',w[18],d)
    t=np.array(api['topo'](m))
    t=t[np.isin(t,list(zone)).any(1)]
    def area(x):
        a,b,c=x[t].transpose(1,0,2)
        return norm(np.cross(b-a,c-a))
    for mode in ('skin_only','full','dominant_only','spine_neck_control'):
        x=y.copy()
        for i in np.unique(t):
            g=groups(m,int(i))
            if mode=='dominant_only':g={max(g,key=g.get):1.}
            A=matrices(m,dg,g)
            if mode=='spine_neck_control' and i in zone:
                A=matrices(m,dg,{m.name[:12]+'spine_03':1.})
            x[i]=A[:,:3]@(b[i] if mode=='skin_only' else y[i])+A[:,3]
        ratio=area(x)/area(b)
        result[mode]=dict(min_ratio=float(min(ratio)),below_quarter=int(sum(ratio<.25)),triangles=len(t))
    (out/'diagnosis.json').write_text(json.dumps(result,indent=2))
if tag=='m18':
    diagnostic()
    for l in lines:reweight(obj(l,2))
else:
    runpy.run_path('scripts/v6_collar.py',init_globals=globals())['build']()
audit()
