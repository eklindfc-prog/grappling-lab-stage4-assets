"""Diagnostic experiments only. Pass tag and a fresh scratch directory after --."""
import bpy,bmesh,sys,runpy,json,hashlib
import numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from collections import defaultdict
tag,scratch=sys.argv[-2:]
assert tag in ('m6','m7','m8','m9')
out=Path('v6/exp_'+tag)
dest=Path(scratch)/(tag+'.blend')
assert not dest.exists() and dest.parent.resolve()!=out.resolve()
from_source=runpy.run_path('scripts/v6_m_feasibility.py')
globals().update({k:from_source[k] for k in ('obj','pins','channels','frames','lines','src','anchors')})
sha=hashlib.sha256(src.read_bytes()).hexdigest()
assert sha==json.loads(Path('v6/exp_j10/j10-gate.json').read_text())['input_sha256']
report=dict(source_sha256=sha,tag=tag,diagnostic_only=True)
samples={4607:3,4626:19,4679:13}
branch={4607:19,4626:1,4679:1}
def poses(l):
    sc=obj(l,1).users_scene[0]
    with bpy.context.temp_override(scene=sc,view_layer=sc.view_layers[0]):
        for f in frames(l):
            sc.frame_set(f)
            dg=bpy.context.evaluated_depsgraph_get()
            yield f,dg
def world(m,dg):
    e=m.evaluated_get(dg)
    return np.array([e.matrix_world@v.co for v in e.data.vertices])
def capture():
    return {(l,f,p):world(obj(l,p),dg) for l in lines for f,dg in poses(l) for p in (1,2)}
original=capture()
def norm(x):return np.linalg.norm(x,axis=-1)
def diagonal_fit(p):
    m=obj(4607,p)
    X=np.stack([x for (l,f,q),x in original.items() if q==p])
    region=set(range(112,188))|set(range(653,673))|set(range(853,873))
    plan={}
    for face in m.data.polygons:
        ids=list(face.vertices)
        if len(ids)!=4 or not region.issuperset(ids):continue
        scores=[]
        for r in (0,1):
            a,b,c,d=np.roll(ids,r)
            u=np.cross(X[:,b]-X[:,a],X[:,c]-X[:,a])
            v=np.cross(X[:,c]-X[:,a],X[:,d]-X[:,a])
            angle=np.degrees(np.arccos(np.clip((u*v).sum(1)/np.maximum(norm(u)*norm(v),1e-18),-1,1)))
            ratio=norm(X[:,a]-X[:,c])/(m.data.vertices[int(a)].co-m.data.vertices[int(c)].co).length
            valid=ratio.min()>.205 and ratio.max()<3.15 and min(norm(u).min(),norm(v).min())>1e-6
            scores.append((int(sum(angle>150)),int(sum(angle>120)),float(np.sum(angle**2)),valid,float(angle.max())))
        best=min(range(2),key=lambda j:scores[j][:3])
        if scores[best][3] and max(s[-1] for s in scores)>105 and scores[best][0]<scores[1-best][0]:
            plan[face.index]=dict(indices=ids,rotation=best,scores=scores)
    for l in lines:
        m=obj(l,p)
        before=channels(m)
        bm=bmesh.new()
        bm.from_mesh(m.data)
        bm.faces.ensure_lookup_table()
        selected=[(bm.faces[i],row) for i,row in plan.items()]
        for face,row in selected:
            verts=list(face.verts)
            assert [v.index for v in verts]==row['indices']
            r=row['rotation']
            bmesh.utils.face_split(face,verts[r],verts[r+2])
        bm.to_mesh(m.data)
        bm.free()
        m.data.update()
        assert all(np.array_equal(a,b) for a,b in zip(before,channels(m)))
    report['splits_P'+str(p)]=plan
def invoke(path,*args):
    sys.argv=[path,'--',*map(str,args)]
    return runpy.run_path(path,run_name='__main__')
def bounded(m,proposal):
    """Project onto zero branch/sample change and the per-frame morph balls."""
    b,d,w=channels(m)
    l=int(m.name[4:8])
    fixed=w[[branch[l]-1,samples[l]-1]]
    enabled=np.flatnonzero(norm(proposal).max(1)>0)
    if not len(enabled):return
    A=fixed[:,enabled]
    proposal[enabled]-=np.einsum('ij,jvk->ivk',np.linalg.pinv(A)@A,proposal[enabled])
    proposal[:,pins(m)]=0
    # Freeze inherited overages. Never enlarge them or clip protected data.
    old=np.concatenate([d,np.einsum('fk,kvi->fvi',w,d)])
    delta=np.concatenate([proposal,np.einsum('fk,kvi->fvi',w,proposal)])
    scale=np.ones(len(b))
    for _ in range(16):
        bad=(norm(old+scale[None,:,None]*delta)>.021795).any(0)
        if not bad.any():break
        scale[bad]*=.6
    scale[bad]=0
    for k,key in enumerate(m.data.shape_keys.key_blocks[1:]):
        for i in np.flatnonzero(norm(proposal[k])*scale>1e-10):
            key.data[int(i)].co+=Vector(proposal[k,i]*scale[i])
    m.data.update()

def correctives():
    source=Path('v6/exp_m7')
    seeds=json.loads((source/'seed-deltas.json').read_text())
    weights=json.loads((source/'seed-weights.json').read_text())
    for p in (1,2):
        for j,l in enumerate(lines):
            m=obj(l,p)
            b,d,w=channels(m)
            proposal=np.zeros_like(d)
            for i,arr in seeds[str(p)].items():
                # Keep the shared first corrective unchanged.
                proposal[1:8,int(i)]=np.array(arr[1+j*7:8+j*7])*.00072
            bounded(m,proposal)
            if p==1:
                for i,row in weights.items():
                    i=int(i)
                    if i in pins(m):continue
                    for name,v in row.items():
                        g=m.vertex_groups[m.name[:12]+name]
                        g.add([i],g.weight(i)*.9994+v*.0006,'REPLACE')
    # Vertex-wise backtracking against measured sample error and all posed edges.
    observed=capture()
    for p in (1,2):
        bad=set()
        m=obj(4607,p)
        a,b=np.array([e.vertices[:] for e in m.data.edges]).T
        rest=norm(np.array([v.co[:] for v in m.data.vertices])[a]-np.array([v.co[:] for v in m.data.vertices])[b])
        for (l,f,q),x in observed.items():
            if q!=p:continue
            if f==samples[l]:
                bad.update(np.where(norm(x-original[l,f,q])>.000095)[0])
            ratio=norm(x[a]-x[b])/rest
            mask=(ratio<.193)|(ratio>3.2)
            bad.update(a[mask]);bad.update(b[mask])
        for l in lines:
            m=obj(l,p)
            for i in map(int,bad):
                for k,co in zip(m.data.shape_keys.key_blocks,saved[l,p][0]):
                    k.data[i].co=co[i]
                for group,v in saved[l,p][1][i]:
                    m.vertex_groups[group].add([i],v,'REPLACE')
            m.data.update()
        report['backtrack_P'+str(p)]=sorted(map(int,bad))

saved={(l,p):([[v.co.copy() for v in k.data] for k in obj(l,p).data.shape_keys.key_blocks],
               [[(g.group,g.weight) for g in v.groups] for v in obj(l,p).data.vertices]) for l in lines for p in (1,2)}

def contact():
    # Reuse the production parity test and inverse skinning matrices.
    api=invoke('scripts/v6_contact_morphs.py','--measure','--anchor-map',anchors)
    report['contact_input']=api['before']
    for l in lines:
        meshes={p:obj(l,p) for p in (1,2)}
        available={}
        cost={}
        target={}
        for p,m in meshes.items():
            b,d,w=channels(m)
            peak=np.maximum(norm(d).max(0),norm(np.einsum('fk,kvi->fvi',w,d)).max(0))
            available[p]=np.maximum(.021795-peak,0)
            available[p][pins(m)]=0
            target[p]=np.zeros((len(w),len(b),3))
            for v in m.data.vertices:
                name=m.vertex_groups[max(v.groups,key=lambda g:g.weight).group].name[12:].lower()
                cost[p,v.index]=.68 if name.startswith(('spine','pelvis','thigh','chest')) else .32 if name.startswith(('head','forearm','elbow','lower_arm')) else .55
        for f,dg in poses(l):
            g={p:api['posed'](m,dg) for p,m in meshes.items()}
            trees={p:BVHTree.FromPolygons(x[0],x[1],all_triangles=True) for p,x in g.items()}
            field=defaultdict(Vector)
            for p,q in ((1,2),(2,1)):
                for i,depth in api['penetration'](g[p][0],trees[q]).items():
                    if f==samples[l] and depth>.040:
                        # Conservative lower bound allowing either diagonal of every quad.
                        faces=[]
                        for poly in meshes[q].data.polygons:
                            v=list(poly.vertices)
                            faces.extend([v[:3],v[1:],v[:2]+v[3:],v[:1]+v[2:]])
                        tree=BVHTree.FromPolygons(g[q][0],faces,all_triangles=True)
                        pt,_,idx,dist=tree.find_nearest(g[p][0][i])
                        drift=sum(norm(world(meshes[t],dg)-original[l,f,t]).max() for t in (1,2))
                        report.setdefault('peak_witness',[]).append(dict(clip=l,frame=f,player=p,vertex=i,
                            nearest=faces[idx],depth_mm=depth*1000,either_diagonal_mm=dist*1000,
                            lower_bound_same_quads_mm=(dist-drift)*1000-.2))
                    pos=g[p][0][i]
                    nearest,_,face,_=trees[q].find_nearest(pos)
                    normal=(nearest-pos).normalized()
                    ids=g[q][1][face]
                    # Two compliant surfaces share a local separation constraint.
                    share=cost[p,i]/(cost[p,i]+sum(cost[q,j] for j in ids)/3)
                    own=min(available[p][i],share*depth)
                    other=min(max(available[q][j] for j in ids),depth-own)
                    own=min(available[p][i],depth-other)
                    if own>field[p,i].length:field[p,i]=normal*own
                    for j in ids:
                        move=min(available[q][j],other)
                        if move>field[q,j].length:field[q,j]=-normal*move
            for p,m in meshes.items():
                ids=[i for (a,i),v in field.items() if a==p and v.length>0]
                matrices=api['lbs_3x3'](m,m.find_armature(),dg,ids)
                for i in ids:
                    target[p][f-1,i]=matrices[i].inverted()@field[p,i]
        for p,m in meshes.items():
            b,d,w=channels(m)
            h=w[:,8:]
            constraints=h[[samples[l]-1,branch[l]-1]]
            P=np.eye(h.shape[1])-np.linalg.pinv(constraints)@constraints
            fit=P@np.linalg.pinv(h@P,rcond=1e-6)
            proposal=np.zeros_like(d)
            proposal[8:]=np.einsum('kf,fvi->kvi',fit,target[p])
            peak=norm(proposal).max(0)
            proposal*=np.minimum(1,.004/np.maximum(peak,1e-12))[None,:,None]
            if tag=='m9':
                # Restrict wrist and neck spill near tight edge limits.
                proposal[:,170:220]*=.25
                proposal[:,783:853]*=.35
                proposal[:,983:]*=.35
            bounded(m,proposal)

def fitted():
    if tag=='m6':
        for p in (1,2):diagonal_fit(p)
    if tag in ('m7','m9'):correctives()
    if tag in ('m8','m9'):contact()
def audit():
    actual=capture()
    report['samples']={}
    for l in lines:
        for p in (1,2):
            m=obj(l,p)
            b,d,w=channels(m)
            ids=pins(m)
            combined=(w@d.reshape(len(d),-1)).reshape(len(w),len(b),3)
            drift=np.stack([norm(actual[l,f,p]-original[l,f,p])*1000 for f in frames(l)])
            report['samples'][m.name]=dict(old_mm=drift[samples[l]-1].max(),anchor_all_mm=drift[:,ids].max(),
                single_mm=norm(d).max()*1000,combined_mm=norm(combined).max()*1000,
                branch_mm=norm(actual[l,branch[l],p]-actual[4607,19,p]).max()*1000,
                weights_max=max(len(v.groups) for v in m.data.vertices))
    rows=list(report['samples'].values())
    report['checks']=dict(anchors=all(r['anchor_all_mm']==0 for r in rows),
        positions=all(r['old_mm']<=.1 for r in rows),branch=all(r['branch_mm']==0 for r in rows),
        influences=all(r['weights_max']<=4 for r in rows),
        morph=all(max(r['single_mm'],r['combined_mm'])<=21.800001 for r in rows))
    print(tag,report['checks'],max(r['old_mm'] for r in rows),flush=True)
    (out/'trial.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item()))
    # Scratch copy only for the unchanged external validators. Never a release asset.
    bpy.ops.wm.save_as_mainfile(filepath=str(dest))
    invoke('scripts/v6_contact_morphs.py','--measure','--report',out/'contact.json')
    invoke('v6/exp_j11/folds.py',out/'folds.json')
fitted()
audit()
