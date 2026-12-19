"""Local shoulder trials. Loaded by v6_shoulders.py."""
def relax(l,m,ids,limit):
    sc=m.users_scene[0]
    bpy.context.window.scene=sc
    f=samples[l]
    sc.frame_set(f)
    dg=bpy.context.evaluated_depsgraph_get()
    y=api['world'](m,dg).astype(float)
    nbr={i:[] for i in ids}
    for e in m.data.edges:
        i,j=e.vertices
        if i in nbr:nbr[i].append(j)
        if j in nbr:nbr[j].append(i)
    z=y.copy()
    for step in range(5):
        old=z.copy()
        for i,adj in nbr.items():z[i]=.55*old[i]+.45*old[adj].mean(0)
    delta={}
    for i in ids:
        A=matrices(m,dg,groups(m,i))[:,:3]
        d=np.linalg.lstsq(A,z[i]-y[i],rcond=.03)[0]
        delta[i]=d*min(1,limit/max(norm(d),1e-10))
    values=np.maximum(0,1-abs(np.arange(1,sc.frame_end+1)-f)/9)
    values[branch[l]-1]=0
    pulse(m,'CollarSupport',values,delta)

def build():
    for l in lines:
        m=obj(l,2)
        if tag=='m19':relax(l,m,sorted(zone-set(pins(m))),.018)
        else:bridge(l,m)

def bridge(l,m):
    # Reconstruct the thoracic, cervical and two sleeve bands from j10.
    rings=[(list(range(156,172)),list(range(172,188))),
           ([130,131,132,133,147,161,160,159,158,146],list(range(653,663))),
           ([138,139,140,141,153,169,168,167,166,152],list(range(853,863)))]
    report['reshape_P2']=[]
    report['rings']=rings
    b,d,w=channels(m)
    bm=bmesh.new()
    bm.from_mesh(m.data)
    for f in list(bm.faces):bm.faces.remove(f)
    for e in list(bm.edges):bm.edges.remove(e)
    bm.verts.ensure_lookup_table()
    vs=list(bm.verts)
    deform=bm.verts.layers.deform.verify()
    layers=[bm.verts.layers.shape[k.name] for k in m.data.shape_keys.key_blocks]
    cut={}
    new=[]
    for inner,outer in rings:
        for i,j in zip(inner,outer):
            ids=[i,j]
            c=np.array([.5,.5])
            co=c@b[ids]
            g=weights(m,ids,c)
            v=bm.verts.new(co)
            for k,val in g.items():v[deform][m.vertex_groups[k].index]=val
            v[layers[0]]=co
            for key,delta in zip(layers[1:],d):v[key]=co+c@delta[ids]
            cut[frozenset(ids)]=len(vs)
            vs.append(v)
            new.append(dict(ids=ids,coeff=c.tolist(),co=co.tolist()))
    report['new_P2']=new
    def add(ids,mat):
        f=bm.faces.new([vs[i] for i in ids])
        f.material_index=mat
        f.smooth=True
    faces=base_faces
    if tag=='m21':
        # Retain disjoint m17 reroutes. Restore both source faces for each
        # reroute touching a longitudinal cut or its circumferential boundary.
        links={tuple(sorted((i,ids[k-1]))):[] for ids,_ in base_faces for k,i in enumerate(ids)}
        for idx,(ids,_) in enumerate(base_faces):
            for k,i in enumerate(ids):links[tuple(sorted((i,ids[k-1])))].append(idx)
        skip=set()
        extra=[]
        for patch in json.loads(Path('v6/exp_m17/trial.json').read_text())['reshape_P2']:
            e=tuple(patch['removed'])
            if e not in links:continue
            pair=links[e]
            if len(pair)!=2 or skip.intersection(pair):continue
            ids=set(sum((base_faces[j][0] for j in pair),[]))
            if ids.intersection(zone) or ids!=set(sum(patch['triangles'],[])):continue
            skip.update(pair)
            report['reshape_P2'].append(patch)
            extra.extend((tri,base_faces[pair[0]][1]) for tri in patch['triangles'])
        faces=[face for i,face in enumerate(base_faces) if i not in skip]+extra
    for ids,mat in faces:
        edges=[cut.get(frozenset((i,ids[k-1]))) for k,i in enumerate(ids)]
        if not any(edges):add(ids,mat);continue
        k=next(i for i,e in enumerate(edges) if e)
        assert len(ids)==4 and edges[k-2]
        a,z=edges[k],edges[k-2]
        i,j,h,t=ids[k:]+ids[:k]
        add([a,i,j,z],mat)
        add([z,h,t,a],mat)
    assert all(e.is_manifold for e in bm.edges)
    bm.normal_update()
    bm.to_mesh(m.data)
    bm.free()
    m.data.update()
    assert np.array_equal(channels(m)[0][:1053],b)
    if tag=='m21':fit(l,m,new)
def fit(l,m,new):
    from mathutils.bvhtree import BVHTree
    sc=m.users_scene[0]
    bpy.context.window.scene=sc
    f=samples[l]
    sc.frame_set(f)
    dg=bpy.context.evaluated_depsgraph_get()
    y=api['world'](m,dg)
    surface=BVHTree.FromPolygons(api['original'][l,f,2].tolist(),api['oldfaces'][l,2],all_triangles=True)
    b,d,w=channels(m)
    base=w[f-1]@d.reshape(len(d),-1)
    delta={}
    for i,row in enumerate(new,1053):
        a,c=row['ids']
        smooth=(y[a]+y[c])/2
        near=np.array(surface.find_nearest(Vector(smooth))[0])
        target=near+.35*(smooth-near)
        A=matrices(m,dg,groups(m,i))[:,:3]
        step=np.linalg.lstsq(A,target-y[i],rcond=.015)[0]
        for scale in np.linspace(1.,0.,101):
            if max(norm(step*scale),norm(base.reshape(-1,3)[i]+scale*step))<=.02179:break
        delta[i]=scale*step
    values=np.maximum(0,1-abs(np.arange(1,sc.frame_end+1)-f)/5)
    values[branch[l]-1]=0
    pulse(m,'CollarFit',values,delta)
