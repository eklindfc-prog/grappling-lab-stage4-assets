"""Diagnostic experiments only. Pass tag and a fresh scratch directory after --."""
import bpy,bmesh,sys,runpy,json,hashlib
import numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from collections import defaultdict
tag,scratch=sys.argv[-2:]
assert tag in tuple('m'+str(i) for i in range(10,18))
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
def invoke(path,*args):
    sys.argv=[path,'--',*map(str,args)]
    return runpy.run_path(path,run_name='__main__')
def topo(m):
    m.data.calc_loop_triangles()
    return [tuple(t.vertices) for t in m.data.loop_triangles]

def matrices(m,dg,bones):
    arm=m.find_armature().evaluated_get(dg)
    return sum(weight*np.asarray(arm.matrix_world@arm.pose.bones[name].matrix@
               arm.data.bones[name].matrix_local.inverted()@arm.matrix_world.inverted()@
               m.matrix_world)[:3] for name,weight in bones.items())

def weights(m,ids,c):
    acc=defaultdict(float)
    for i,w in zip(ids,c):
        for g in m.data.vertices[i].groups:
            acc[m.vertex_groups[g.group].name]+=w*g.weight
    top=sorted(acc.items(),key=lambda x:-x[1])[:4]
    return {k:v/sum(s for _,s in top) for k,v in top if v>0}

def contact_plan():
    patches={}
    for row in json.loads(Path('v6/exp_m10/peaks.json').read_text()):
        if row['mm']<=40 or row['face'] in patches:continue
        patches[row['face']]=row
    return patches

def inset(p,patches):
    # One central sample and two nested loops in each source face.
    source=obj(4607,p)
    plan=[]
    for fi,row in patches.items():
        ids=row['quad']
        c=np.array([row['coeff'][row['tri'].index(i)] if i in row['tri'] else 0 for i in ids])
        c=c*.92+.02
        for radius,fall in ([(0,1)] if tag!="m10" else [(0,1),(.25,.68),(.62,.2)]):
            for corner in range(4 if radius else 1):
                coeff=c*(1-radius)+radius*np.eye(4)[corner]
                plan.append((ids,coeff,row,fall))
    new=[]
    for ids,c,row,fall in plan:
        m=obj(row['line'],p)
        b,d,w=channels(m)
        groups=weights(m,ids,c)
        f=row['frame']
        sc=m.users_scene[0]
        with bpy.context.temp_override(scene=sc,view_layer=sc.view_layers[0]):
            sc.frame_set(f)
            A=matrices(m,bpy.context.evaluated_depsgraph_get(),groups)
        posed=original[row['line'],f,p]
        aim=c@posed[ids]+fall*np.array(row['direction'])*(row['mm']-39.55)/1000
        local=c@b[ids]
        morph=np.einsum('k,kvc,v->c',w[f-1],d[:,ids],c)
        offset=np.linalg.solve(A[:,:3],aim-A[:,3])-local-morph
        new.append((local+offset,{k[12:]:v for k,v in groups.items()}))
    report['new_P'+str(p)]=[dict(ids=ids,coeff=c.tolist(),co=co.tolist(),groups=g)
                              for (ids,c,_,_),(co,g) in zip(plan,new)]
    for l in lines:
        m=obj(l,p)
        b,d,w=channels(m)
        bm=bmesh.new()
        bm.from_mesh(m.data)
        bm.faces.ensure_lookup_table()
        by_indices={frozenset(v.index for v in face.verts):face for face in bm.faces}
        faces=[by_indices[frozenset(r["quad"])] for r in patches.values()]
        deform=bm.verts.layers.deform.verify()
        layers=[bm.verts.layers.shape[k.name] for k in m.data.shape_keys.key_blocks]
        created=[]
        for (ids,c,row,fall),(co,g) in zip(plan,new):
            v=bm.verts.new(co)
            for name,val in g.items():v[deform][m.vertex_groups[m.name[:12]+name].index]=val
            v[layers[0]]=co
            for key,delta in zip(layers[1:],d):
                v[key]=co+c@delta[ids]
            created.append(v)
        for j,face in enumerate(faces):
            verts=list(face.verts)
            mat=face.material_index
            bm.faces.remove(face)
            mid=created[j if tag!="m10" else j*9]
            inner=created[j*9+1:j*9+5]
            outer=created[j*9+5:j*9+9]
            def add(v):
                q=bm.faces.new(v)
                q.material_index=mat
                q.smooth=True
            for i in range(4):
                k=(i+1)%4
                if tag!="m10":
                    add([mid,verts[i],verts[k]])
                    continue
                add([mid,inner[i],inner[k]])
                for a,z in ((outer,inner),(verts,outer)):add([a[i],a[k],z[k],z[i]])
        assert all(e.is_manifold for e in bm.edges)
        bm.normal_update()
        bm.to_mesh(m.data)
        bm.free()
        m.data.update()
        assert len(m.data.vertices)==len(b)+len(plan)
        assert np.array_equal(channels(m)[0][:len(b)],b)

def triangulations(ids):
    if len(ids)<3:
        yield []
        return
    for j in range(1,len(ids)-1):
        for left in triangulations(ids[:j+1]):
            for right in triangulations(ids[j:]):
                yield left+right+[(ids[0],ids[j],ids[-1])]

def edges(t):
    return [tuple(sorted((t[i-1],t[i]))) for i in range(len(t))]

def reshape(p,zone):
    # Optimize local six-vertex patches, including every adjacent face normal.
    from functools import lru_cache
    m=obj(4607,p)
    polygons=[list(f.vertices) for f in m.data.polygons]
    incident=defaultdict(list)
    for i,face in enumerate(polygons):
        for e in edges(face):incident[e].append(i)
    X=np.stack([x for (l,f,q),x in original.items() if q==p])
    rest=np.array([v.co[:] for v in m.data.vertices])
    history=[]
    for l in lines:
        for f,dg in poses(l):
            me=obj(l,p).evaluated_get(dg).data
            me.calc_loop_triangles()
            history.append([(t.polygon_index,tuple(t.vertices)) for t in me.loop_triangles])
    @lru_cache(None)
    def normals(tri):
        a,b,c=tri
        v=np.cross(X[:,b]-X[:,a],X[:,c]-X[:,a])
        return v/np.maximum(norm(v)[:,None],1e-12)
    @lru_cache(None)
    def valid(edge):
        a,b=edge
        ratio=norm(X[:,a]-X[:,b])/norm(rest[a]-rest[b])
        return ratio.min()>.205 and ratio.max()<3.16
    def cost(a,b):
        cos=np.clip(np.sum(a*b,axis=1),-1,1)
        return float(np.sum(100*(cos<-.8660254037844386)+5*(cos<-.5)+np.maximum(.35-cos,0)**2))
    def adjacent(face,edge):
        return incident[edge][0] if incident[edge][1]==face else incident[edge][1]
    @lru_cache(None)
    def side(face,e):
        return np.stack([normals(next(t for k,t in row[face*2:face*2+2] if k==face and e in edges(t)))[j] for j,row in enumerate(history)])
    def original_cost(i,j):
        return cost(normals_by_face[i][0],normals_by_face[i][1])+cost(normals_by_face[j][0],normals_by_face[j][1])
    normals_by_face={}
    candidates=[]
    for e,(i,j) in incident.items():
        if not zone.issuperset(e):continue
        if m.data.polygons[i].material_index!=m.data.polygons[j].material_index:continue
        if tag=='m13' and ({i,j}&set(contact_plan())):continue
        a,b=polygons[i],polygons[j]
        if len(set(a+b))!=6:continue
        # Follow the two oriented boundary arcs, omitting the shared edge.
        nxt={v:t[k-3] for t in (a,b) for k,v in enumerate(t) if tuple(sorted((v,t[k-3])))!=e}
        cycle=[e[0]]
        for _ in range(5):cycle.append(nxt[cycle[-1]])
        assert len(set(cycle))==6 and nxt[cycle[-1]]==cycle[0]
        if max(cost(side(i,e),side(j,e)),1)<100:continue
        for fi in (i,j):
            if fi not in normals_by_face:
                normals_by_face[fi]=[np.stack([normals(row[fi*2+k][1])[u] for u,row in enumerate(history)]) for k in (0,1)]
        outside={}
        before=original_cost(i,j)+cost(side(i,e),side(j,e))
        for fi in (i,j):
            for edge in edges(polygons[fi]):
                if edge==e:continue
                outside[edge]=side(adjacent(fi,edge),edge)
                before+=cost(side(fi,edge),outside[edge])
        for tris in triangulations(cycle):
            links=defaultdict(list)
            for t in tris:
                for edge in edges(t):links[edge].append(t)
            added=set(links)-set(outside)
            if e in added or any(edge in incident or not valid(edge) for edge in added):continue
            # Reject triangles with reversed or near-degenerate rest normals.
            ref=np.array(m.data.polygons[i].normal)+np.array(m.data.polygons[j].normal)
            if any(np.cross(rest[v]-rest[u],rest[w]-rest[u])@ref<1e-6 for u,v,w in tris):continue
            after=sum(cost(normals(ts[0]),outside[k] if k in outside else normals(ts[1])) for k,ts in links.items())
            if before-after>90:candidates.append((before-after,i,j,tris,added,e))
    chosen=[]
    used=set()
    taken=set()
    for gain,i,j,tris,added,e in sorted(candidates,reverse=True):
        if {i,j}&used or added&taken:continue
        chosen.append(dict(faces=[i,j],triangles=tris,removed=e,gain=gain))
        taken.update(added)
        used.update((i,j))
        if tag!="m13":
            for fi in (i,j):
                for edge in edges(polygons[fi]):used.update(incident[edge])
    apply_patches(p,chosen)

def apply_patches(p,chosen):
    report['reshape_P'+str(p)]=chosen
    print('patches',p,len(chosen),flush=True)
    for l in lines:
        m=obj(l,p)
        bm=bmesh.new()
        bm.from_mesh(m.data)
        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        operations=[([bm.faces[i] for i in row['faces']],row) for row in chosen]
        for (f,g),row in operations:
            mat=f.material_index
            edge=next(iter(set(f.edges)&set(g.edges)))
            bm.edges.remove(edge)
            for t in row['triangles']:
                face=bm.faces.new([bm.verts[i] for i in t])
                face.material_index=mat
                face.smooth=True
        assert all(e.is_manifold and e.is_contiguous for e in bm.edges)
        bm.normal_update()
        bm.to_mesh(m.data)
        bm.free()
        m.data.update()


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
            bounded(m,proposal)

def pin_new_samples():
    # Keep the peak fit and branch untouched. Fit only residuals on new samples.
    peaks=list(contact_plan().values())
    for l in lines:
        f=samples[l]
        m=obj(l,1)
        b,d,w=channels(m)
        sc=m.users_scene[0]
        tree=BVHTree.FromPolygons(original[l,f,1].tolist(),oldfaces[l,1],all_triangles=True)
        with bpy.context.temp_override(scene=sc,view_layer=sc.view_layers[0]):
            sc.frame_set(f)
            dg=bpy.context.evaluated_depsgraph_get()
            x=world(m,dg)
            for i,row in enumerate(peaks,1053):
                pt,_,_,dist=tree.find_nearest(Vector(x[i]))
                if dist<.00485 or (l==row['line'] and f==row['frame']):continue
                g={m.vertex_groups[a.group].name:a.weight for a in m.data.vertices[i].groups}
                A=matrices(m,dg,g)
                rhs=np.linalg.solve(A[:,:3],(np.asarray(pt)-x[i])*(1-.003/dist))
                constraints=[w[branch[l]-1]]
                if l==row['line']:constraints.append(w[row['frame']-1])
                B=np.array(constraints)
                direction=w[f-1]@(np.eye(len(d))-np.linalg.pinv(B)@B)
                update=np.outer(direction/(direction@direction),rhs)
                for scale in (1,.8,.6,.4,.2):
                    test=d[:,i]+scale*update
                    if max(norm(test).max(),norm(w@test).max())<=.021795:
                        for k,delta in enumerate(update):
                            if abs(direction[k])>1e-8:
                                m.data.shape_keys.key_blocks[k+1].data[i].co+=Vector(scale*delta)
                        break
        m.data.update()

def fitted():
    shoulder=set(range(108,188))|set(range(653,683))|set(range(853,883))
    if tag in ('m11','m12'):
        for p in (1,2):reshape(p,shoulder if tag=='m11' else set(range(1053))-shoulder)

    if tag=='m10':inset(1,contact_plan())
    if tag=='m13':
        for p in (1,2):reshape(p,set(range(1053)))
        contact()
        inset(1,contact_plan())
        pin_new_samples()

def audit():
    actual=capture()
    report['samples']={}
    for l in lines:
        for p in (1,2):
            m=obj(l,p)
            b,d,w=channels(m)
            ids=pins(m)
            combined=(w@d.reshape(len(d),-1)).reshape(len(w),len(b),3)
            drift=np.stack([norm(actual[l,f,p][:1053]-original[l,f,p])*1000 for f in frames(l)])
            f=samples[l]
            surface=BVHTree.FromPolygons(original[l,f,p].tolist(),oldfaces[l,p],all_triangles=True)
            errors=[surface.find_nearest(Vector(v))[3]*1000 for v in actual[l,f,p][1053:]]
            report['samples'][m.name]=dict(new_mm=max(errors,default=0),old_mm=drift[samples[l]-1].max(),anchor_all_mm=drift[:,ids].max(),
                single_mm=norm(d).max()*1000,combined_mm=norm(combined).max()*1000,
                branch_mm=norm(actual[l,branch[l],p]-actual[4607,19,p]).max()*1000,
                weights_max=max(len(v.groups) for v in m.data.vertices))
    rows=list(report['samples'].values())
    report['checks']=dict(surface=all(r['new_mm']<=5 for r in rows),anchors=all(r['anchor_all_mm']==0 for r in rows),
        positions=all(r['old_mm']<=.1 for r in rows),branch=all(r['branch_mm']==0 for r in rows),
        influences=all(r['weights_max']<=4 for r in rows),
        morph=all(max(r['single_mm'],r['combined_mm'])<=21.800001 for r in rows))
    print(tag,report['checks'],max(r['old_mm'] for r in rows),flush=True)
    (out/'trial.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item()))
    # Scratch copy only for the unchanged external validators. Never a release asset.
    bpy.ops.wm.save_as_mainfile(filepath=str(dest))
    invoke('scripts/v6_contact_morphs.py','--measure','--report',out/'contact.json')
    invoke('v6/exp_j11/folds.py',out/'folds.json')
oldfaces={}
for l in lines:
    for f,dg in poses(l):
        if f==samples[l]:
            for p in (1,2):oldfaces[l,p]=topo(obj(l,p).evaluated_get(dg))
if __name__=='__main__':
    if tag in ('m10','m11','m12','m13'):
        fitted()
    else:
        runpy.run_path('scripts/v6_patch_search.py',init_globals=globals())['build']()
    audit()
