"""Run via v6_surface_trials.py on j10. Reuse the reconstructed m13 skin data."""
from pathlib import Path
import numpy as np
import json
prior=json.loads(Path('v6/exp_m13/trial.json').read_text())
cache=Path(scratch).parent/'frozen.npz'

def restore(include_new):
    with np.load(cache) as data:
        for l in lines:
            for p in (1,2):
                m=obj(l,p)
                coords=data[m.name]
                count=len(m.data.vertices)
                for k,values in zip(m.data.shape_keys.key_blocks[1:],coords[1:],strict=True):
                    k.data.foreach_set('co',values[:count].ravel())
                m.data.update()
                if include_new:
                    assert np.array_equal(channels(m)[0],coords[0])

def ablate():
    # Keep vertex IDs stable for each measurement by doing leave-one-out
    # comparisons directly on the evaluated triangle arrays.
    api=invoke('scripts/v6_contact_morphs.py','--measure','--anchor-map',anchors)
    report['contact_only']=api['before']
    reference={}
    for l in lines:
        for f,dg in poses(l):
            m=obj(l,1).evaluated_get(dg)
            m.data.calc_loop_triangles()
            reference[l,f]=[[tuple(t.vertices) for t in m.data.loop_triangles if t.polygon_index==fi] for fi in contact_plan()]
    inset(1,contact_plan())
    restore(True)
    rows=[]
    for l in lines:
        for f,dg in poses(l):
            g=[api['posed'](obj(l,p),dg) for p in (1,2)]
            x,faces,_=g[0]
            y,t,_=g[1]
            other=BVHTree.FromPolygons(y,t,all_triangles=True)
            fixed=api['penetration'](x,other)
            for j,old in enumerate(reference[l,f]):
                i=1053+j
                new=[tri for tri in faces if i not in tri]+old
                tree=BVHTree.FromPolygons(x,new,all_triangles=True)
                pen=api['penetration'](y,tree)
                rows.append(dict(clip=l,frame=f,omitted=i,cross=len(tree.overlap(other)),
                                 max_mm=1000*max([v for k,v in fixed.items() if k!=i]+list(pen.values())+[0.])))
    (out/'leave-one-out.json').write_text(json.dumps(rows,indent=1))
    print('leave-one-out',[(i,max(r['max_mm'] for r in rows if r['omitted']==i)) for i in range(1053,1058)])

def margin():
    # A small local wrist-facing correction centered on 4607 f9.
    m=obj(4607,1)
    i=1054
    b,d,w=channels(m)
    row=list(contact_plan().values())[1]
    sc=m.users_scene[0]
    with bpy.context.temp_override(scene=sc,view_layer=sc.view_layers[0]):
        sc.frame_set(9)
        groups={m.vertex_groups[g.group].name:g.weight for g in m.data.vertices[i].groups}
        A=matrices(m,bpy.context.evaluated_depsgraph_get(),groups)
    direction=np.linalg.solve(A[:,:3],np.array(row['direction']))
    fixed=w[[2,18]]
    axis=w[8]@(np.eye(len(d))-np.linalg.pinv(fixed)@fixed)
    move=np.outer(axis/(axis@axis),direction)
    for mm in (.7,.45,.25,.1,0):
        trial=d[:,i]+move*mm/1000
        if max(norm(trial).max(),norm(w@trial).max())<.021795:
            for key,delta in zip(m.data.shape_keys.key_blocks[1:],move):
                if norm(delta)>1e-8:key.data[i].co+=Vector(delta*mm/1000)
            report['wrist_target_mm']=mm
            break
    m.data.update()

def build():
    if tag=='m14':
        restore(False)
        ablate()
    else:
        if tag=='m15':
            pool=[(p,row) for p in (1,2) for row in prior['reshape_P'+str(p)]]
            selected=select_patches(pool)
            for p in (1,2):apply_patches(p,selected[p])
        if tag=='m16':refine()
        if tag=='m17':apply_layers(json.loads(Path('v6/exp_m16/trial.json').read_text())['layers'])
        restore(False)
        inset(1,contact_plan())
        restore(True)
    margin()
    if tag=='m17':finalize()

def select_patches(pool,label="selection"):
    """Interactions are quadratic: both triangles must exist for a pair to count."""
    from itertools import combinations
    gate=runpy.run_path('scripts/07b_quality_gate_reference_bone_order.py')
    seg=gate['seg_tri']
    n=len(pool)
    owners={1:{},2:{}}
    additions={1:[],2:[]}
    for j,(p,patch) in enumerate(pool,1):
        for fi in patch['faces']:
            key=frozenset(obj(4607,p).data.polygons[fi].vertices)
            assert key not in owners[p]
            owners[p][key]=-j
        additions[p].extend((tuple(t),j) for t in patch['triangles'])
    restore(False)
    inset(1,contact_plan())
    restore(True)
    margin()
    def triangles(me,p):
        me.calc_loop_triangles()
        ids=[owners[p].get(frozenset(poly.vertices),0) for poly in me.polygons]
        return [(tuple(t.vertices),ids[t.polygon_index]) for t in me.loop_triangles]+additions[p]
    fixed={p:triangles(obj(4607,p).data,p) for p in (1,2)}
    terms=defaultdict(lambda:np.zeros((69,5),dtype=np.int32))
    def record(a,b,k,value=1):
        if a and a==-b:return
        terms[tuple(sorted((a,b)))][frame,k]+=value
    def folds(x,ts):
        adj=defaultdict(list)
        for i,(tri,_) in enumerate(ts):
            for e in edges(tri):adj[e].append(i)
        indices=np.array([pair for ids in adj.values() for pair in combinations(ids,2)])
        a,b,c=x[np.array([t for t,_ in ts]).T]
        normals=np.cross(b-a,c-a)
        normals/=np.maximum(norm(normals)[:,None],1e-14)
        i,j=indices.T
        dots=np.sum(normals[i]*normals[j],1)
        for k,cut in [(3,-np.sqrt(.75)),(4,-.5)]:
            for i,j in indices[dots<cut]:record(ts[i][1],ts[j][1],k)
    frame=-1
    for l in lines:
        for f,dg in poses(l):
            frame+=1
            dynamic={}
            for p in (1,2):
                m=obj(l,p)
                x=world(m,dg)
                vs=[Vector(v) for v in x]
                ts=triangles(m.evaluated_get(dg).data,p)
                folds(x.astype(float),ts)
                dynamic[p]=(BVHTree.FromPolygons(vs,[t for t,_ in ts],all_triangles=True),ts)
                ts=fixed[p]
                tree=BVHTree.FromPolygons(vs,[t for t,_ in ts],all_triangles=True)
                for i,j in tree.overlap(tree):
                    if i>=j:continue
                    a,u=ts[i];b,v=ts[j]
                    if set(a).intersection(b) or (u and u==-v):continue
                    aa=[vs[k] for k in a];bb=[vs[k] for k in b]
                    if any(seg(t[k-1],t[k],*other) for t,other in ((aa,bb),(bb,aa)) for k in range(3)):
                        record(u,v,p)
            for i,j in dynamic[1][0].overlap(dynamic[2][0]):
                record(dynamic[1][1][i][1],dynamic[2][1][j][1],0)
    # Convert signed activation terms into a baseline, increments and pair terms.
    base=np.zeros((69,5),int)
    inc=np.zeros((n,69,5),int)
    pair=np.zeros((n,n,69,5),np.int16)
    for (a,b),values in terms.items():
        i,j=abs(a)-1,abs(b)-1
        if a<=0 and b<=0:base+=values
        if a==b:
            if a:inc[i]+=np.sign(a)*values
            continue
        if a and b<=0:inc[i]+=np.sign(a)*values
        if b and a<=0:inc[j]+=np.sign(b)*values
        if a and b:
            pair[i,j]+=np.sign(a*b)*values
            pair[j,i]=pair[i,j]
    caps=np.array([447,495,505])
    def metrics(v):
        return dict(peaks=v[:,:3].max(0).tolist(),folds=v[:,3:].sum(0).tolist())
    print('baseline',metrics(base),flush=True)
    assert (base[:,:3]<=caps).all()
    def score(v):
        excess=np.maximum(0,v[:,:,:3]-caps)
        return (excess**2).sum((1,2))*1000000+v[:,:,3].sum(1)*100+v[:,:,4].sum(1)
    rng=np.random.default_rng(14017)
    best=(score(base[None])[0],np.zeros(n,bool),base.copy())
    for attempt in range(48):
        active=np.zeros(n,bool)
        cur=base.copy()
        delta=inc.copy()
        for iteration in range(2*n):
            moves=delta*np.where(active,-1,1)[:,None,None]
            scores=score(cur[None]+moves)
            ids=np.argsort(scores)
            valid=ids[scores[ids]<score(cur[None])[0]]
            if not len(valid):
                # Search one-for-one replacements before declaring a local minimum.
                swaps=np.array([(i,j) for i in np.where(active)[0] for j in np.where(~active)[0]])
                if not len(swaps):break
                a,b=swaps.T
                penalties=score(cur[None]+moves[a]+moves[b]-pair[a,b])
                k=penalties.argmin()
                if penalties[k]>=score(cur[None])[0]:break
                todo=swaps[k]
            else:
                todo=[valid[0] if not attempt else rng.choice(valid[:6])]
            for i in todo:
                sign=-1 if active[i] else 1
                cur+=sign*delta[i]
                delta+=sign*pair[i]
                active[i]=not active[i]
        value=score(cur[None])[0]
        if value<best[0]:best=value,active.copy(),cur.copy()
    _,active,cur=best
    assert (cur[:,:3]<=caps).all()
    result=dict(baseline=metrics(base),selected=metrics(cur),frames=cur.tolist(),
                columns=['cross','self1','self2','over150','over120'],options=[
                    dict(player=p,removed=r['removed'],solo=metrics(base+inc[i]),keep=bool(active[i]))
                    for i,(p,r) in enumerate(pool)])
    print('selection',result['selected'],flush=True)
    (out/(label+'.json')).write_text(json.dumps(result,indent=1))
    # Restore the intact j10 mesh before applying the selected patches by original ID.
    bpy.ops.wm.open_mainfile(filepath=str(src),use_scripts=False)
    return {p:[r for i,(q,r) in enumerate(pool) if active[i] and q==p] for p in (1,2)}
def residual_pool(p):
    """Retriangulate adjacent triangles and quads around persistent creases."""
    from functools import lru_cache
    m=obj(4607,p)
    faces=[list(f.vertices) for f in m.data.polygons]
    incident=defaultdict(list)
    for i,face in enumerate(faces):
        for e in edges(face):incident[e].append(i)
    b=np.array([v.co[:] for v in m.data.vertices])
    history=[]
    coords=[]
    for l in lines:
        for f,dg in poses(l):
            ob=obj(l,p)
            coords.append(world(ob,dg))
            me=ob.evaluated_get(dg).data
            me.calc_loop_triangles()
            tris=[[] for _ in faces]
            for t in me.loop_triangles:tris[t.polygon_index].append(tuple(t.vertices))
            history.append(tris)
    X=np.stack(coords).astype(float)
    @lru_cache(None)
    def normals(t):
        a,b,c=t
        v=np.cross(X[:,b]-X[:,a],X[:,c]-X[:,a])
        return v/np.maximum(norm(v)[:,None],1e-14)
    def cost(u,v):
        x=(u*v).sum(1)
        return 100*int((x<-.866025404).sum())+int((x<-.5).sum())+.05*np.maximum(.3-x,0).sum()
    @lru_cache(None)
    def side(fi,e):
        if len(faces[fi])==3:return normals(tuple(faces[fi]))
        possible={tuple(row[fi]) for row in history}
        lookup={ts:normals(next(t for t in ts if e in edges(t))) for ts in possible}
        return np.stack([lookup[tuple(row[fi])][idx] for idx,row in enumerate(history)])
    def internal(fi):
        if len(faces[fi])==3:return 0
        return cost(*[np.stack([normals(r[fi][j])[idx] for idx,r in enumerate(history)]) for j in (0,1)])
    @lru_cache(None)
    def valid(edge):
        a,z=edge
        ratio=norm(X[:,a]-X[:,z])/norm(b[a]-b[z])
        return ratio.min()>.205 and ratio.max()<3.16
    candidates=[]
    locked={frozenset(r['ids']) for r in prior['new_P1']}
    for e,(i,j) in incident.items():
        a,z=faces[i],faces[j]
        if frozenset(a) in locked or frozenset(z) in locked:continue
        if m.data.polygons[i].material_index!=m.data.polygons[j].material_index:continue
        if len(set(a+z))!=len(a+z)-2:continue
        seam=cost(side(i,e),side(j,e))
        if seam<90:continue
        nxt={u:t[(idx+1)%len(t)] for t in (a,z) for idx,u in enumerate(t)
             if tuple(sorted((u,t[(idx+1)%len(t)])))!=e}
        cycle=[e[0]]
        for _ in range(len(nxt)-1):cycle.append(nxt[cycle[-1]])
        outside={}
        before=seam+internal(i)+internal(j)
        for fi in (i,j):
            for edge in edges(faces[fi]):
                if edge==e:continue
                other=next(k for k in incident[edge] if k!=fi)
                outside[edge]=side(other,edge)
                before+=cost(side(fi,edge),outside[edge])
        for tris in triangulations(cycle):
            links=defaultdict(list)
            for t in tris:
                for edge in edges(t):links[edge].append(t)
            added=set(links)-set(outside)
            if any(k in incident or not valid(k) for k in added):continue
            ref=np.array(m.data.polygons[i].normal)+np.array(m.data.polygons[j].normal)
            if any(np.cross(b[v]-b[u],b[w]-b[u])@ref<1e-6 for u,v,w in tris):continue
            after=sum(cost(normals(ts[0]),outside[k] if k in outside else normals(ts[1])) for k,ts in links.items())
            gain=before-after
            if gain>70:candidates.append((gain,i,j,tris,added,e))
    selected=[]
    used=set()
    taken=set()
    for gain,i,j,tris,added,e in sorted(candidates,reverse=True):
        if used.intersection((i,j)) or added&taken:continue
        selected.append((p,dict(faces=[i,j],triangles=tris,removed=e,gain=gain)))
        used.update((i,j))
        taken.update(added)
    return selected

def apply_layers(layers):
    for layer in layers:
        for p in (1,2):apply_patches(p,layer[str(p)])
    for p in (1,2):
        report['reshape_P'+str(p)]=[r for layer in layers for r in layer[str(p)]]
    report['layers']=layers

def refine():
    m15=json.loads(Path('v6/exp_m15/trial.json').read_text())
    layers=[{str(p):m15['reshape_P'+str(p)] for p in (1,2)}]
    for iteration in range(3):
        apply_layers(layers)
        restore(False)
        pool=residual_pool(1)+residual_pool(2)
        print('options',iteration,len(pool),flush=True)
        if not pool:
            bpy.ops.wm.open_mainfile(filepath=str(src),use_scripts=False)
            break
        chosen=select_patches(pool,'round-'+str(iteration))
        if not any(chosen.values()):break
        layers.append({str(k):v for k,v in chosen.items()})
    apply_layers(layers)
def pulse(m,name,values,delta):
    assert not set(delta).intersection(pins(m))
    key=m.shape_key_add(name=m.name[:12]+name,from_mix=False)
    for i,d in delta.items():key.data[int(i)].co+=Vector(d)
    for f,v in enumerate(values,1):
        key.value=float(v)
        key.keyframe_insert('value',frame=f)
    sk=m.data.shape_keys
    ad=sk.animation_data
    curves=from_source['base']['get_action_fcurves'](ad.action,ad)
    fc=next(c for c in curves if c.data_path==key.path_from_id('value'))
    for point in fc.keyframe_points:point.interpolation='LINEAR'
    fc.update()
    m.data.update()

def residual_contacts():
    rows=json.loads((out/'subframe-targets.json').read_text())
    for line,player,index,frames_on,amount in [
        (4607,2,430,[4],-.00455),(4607,1,1053,[8,9],.0048),(4626,1,1056,[22,23],.0046)]:
        row=next(r for r in rows if r['l']==line and (index==r['vertex'] or index in r['face']))
        m=obj(line,player)
        sc=m.users_scene[0]
        with bpy.context.temp_override(scene=sc,view_layer=sc.view_layers[0]):
            sc.frame_set(int(row['f']),subframe=row['f']%1)
            g={m.vertex_groups[a.group].name:a.weight for a in m.data.vertices[index].groups}
            A=matrices(m,bpy.context.evaluated_depsgraph_get(),g)
        delta=np.linalg.solve(A[:,:3],np.array(row['direction'])*amount)
        b,d,w=channels(m)
        ramp=np.array([float(f in frames_on) for f in frames(line)])
        for factor in np.linspace(1,0,101):
            if norm(w@d[:,index]+ramp[:,None]*delta*factor).max()<.021795:break
        report['peak_'+str(index)]=dict(scale=float(factor),delta=(delta*factor).tolist())
        pulse(m,'SurfaceContact',ramp,{index:delta*factor})

def pose_fit(l,p):
    """Joint least-squares normal-angle descent in rest space over all posed triangles."""
    m=obj(l,p)
    b,d,w=channels(m)
    N=len(b)
    X=[];M=[];pairs=[]
    for f,dg in poses(l):
        x=world(m,dg)*1000
        X.append(x)
        tris=np.array(topo(m.evaluated_get(dg)))
        e=np.sort(tris[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),1)
        order=np.argsort(e[:,0]*N+e[:,1])
        assert np.array_equal(e[order[::2]],e[order[1::2]])
        pairs.append(tris[order.reshape(-1,2)//3]+N*(f-1))
        ea=m.find_armature().evaluated_get(dg)
        mats={pb.name:np.array(ea.matrix_world@pb.matrix@pb.bone.matrix_local.inverted()@ea.matrix_world.inverted()@m.matrix_world)[:3,:3] for pb in ea.pose.bones}
        M.append([sum(g.weight*mats[m.vertex_groups[g.group].name] for g in v.groups) for v in m.data.vertices])
    X=np.array(X,float);M=np.array(M,float)
    pairs=np.concatenate(pairs)
    def normals(x,t):
        i,j,k=x[t.T]
        r=np.cross(j-i,k-i)
        area=norm(r).clip(.01)
        return r/area[:,None],area
    Y=X.reshape(-1,3)
    a,_=normals(Y,pairs[:,0]);z,_=normals(Y,pairs[:,1])
    severe=(a*z).sum(1)<-.78
    ids=set((pairs[severe]%N).flatten())-set(pins(m))-set(range(1053,N))
    ids-=set([430,758,8,325,326,316,335,112,96,121,122,138,137,171])
    ids=np.array(sorted(ids))
    pairs=pairs[np.isin(pairs%N,ids).any((1,2))]
    u,v=np.array([e.vertices[:] for e in m.data.edges]).T
    use=np.isin(u,ids)|np.isin(v,ids)
    u,v=u[use],v[use]
    rest=1000*norm(b[u]-b[v])
    t=np.ones(len(w))
    t[[samples[l]-1,branch[l]-1]]=0
    q=np.einsum('fk,kvi->fvi',w,d[:,ids])*1000
    D=np.zeros((len(ids),3))
    mask=t.astype(bool)
    def pose():
        y=X.copy()
        y[:,ids]+=np.einsum('fvij,vj,f->fvi',M[:,ids],D,t)
        return y
    first=second=0.
    for step in range(70):
        y=pose()
        Y=y.reshape(-1,3)
        n1,A=normals(Y,pairs[:,0]);n2,B=normals(Y,pairs[:,1])
        cos=(n1*n2).sum(1).clip(-1,1)
        idx=np.where(cos<-.55)[0]
        G=np.zeros_like(Y)
        grad=-(np.arccos(cos[idx])-2.10)/np.sqrt(1-cos[idx]**2).clip(.01)
        for side,a,c,area in [(0,n1,n2,A),(1,n2,n1,B)]:
            i,j,k=pairs[idx,side].T
            dn=(c[idx]-a[idx]*cos[idx,None])*(grad/area[idx])[:,None]
            gj=np.cross(Y[k]-Y[i],dn)
            gk=np.cross(dn,Y[j]-Y[i])
            np.add.at(G,i,-gj-gk);np.add.at(G,j,gj);np.add.at(G,k,gk)
        G=G.reshape(y.shape)
        diff=y[:,u]-y[:,v]
        r=norm(diff).clip(.001)
        stretch=r-np.clip(r,.225*rest,3.10*rest)
        I,J=np.where(abs(stretch)>1e-6)
        g=diff[I,J]*(stretch[I,J]/r[I,J])[:,None]
        np.add.at(G,(I,u[J]),g);np.add.at(G,(I,v[J]),-g)
        g=np.einsum('fvij,fvi,f->vj',M[:,ids],G[:,ids],t)+.01*D
        first=.8*first+.2*g
        second=.95*second+.05*g*g
        D-=.34*(1-step/75)*first/(np.sqrt(second)+1e-7)
        D*=np.minimum(1,5.5/norm(D).clip(.01))[:,None]
        for qf in q[mask]:
            val=qf+D
            D-=val*np.maximum(0,1-21.794/norm(val).clip(.01))[:,None]
    for _ in range(20):
        y=pose()
        ratio=norm(y[:,u]-y[:,v])/rest
        bad=((ratio<.2)|(ratio>3.18)).any(0)
        unsafe=np.isin(ids,np.r_[u[bad],v[bad]])
        unsafe|=norm(q[mask]+D).max(0)>.021799*1000
        if not unsafe.any():break
        D[unsafe]*=.55
    D[unsafe]=0
    D[norm(D)<.06]=0
    pulse(m,'SurfacePose',t,{int(i):delta/1000 for i,delta in zip(ids,D) if norm(delta)>0})
    report['pose_'+m.name]=int((norm(D)>0).sum())

def finalize():
    residual_contacts()
    for l in lines:
        for p in (1,2):pose_fit(l,p)
