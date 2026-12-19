"""Independent glTF CPU skinning and non-adjacent triangle overlap audit.
Run with headless Blender to use its mathutils BVH. Does not load source scripts.
"""
import json,math,struct,sys,hashlib
from pathlib import Path
import numpy as np
from mathutils import Quaternion
from mathutils.bvhtree import BVHTree

def read(path):
    data=path.read_bytes()
    assert struct.unpack_from('<4sII',data)==(b'glTF',2,len(data))
    n,t=struct.unpack_from('<I4s',data,12)
    assert t==b'JSON'
    g=json.loads(data[20:20+n])
    size,t=struct.unpack_from('<I4s',data,20+n)
    assert t==b'BIN\x00' and size==len(data)-28-n
    buf=memoryview(data)[28+n:]
    def attr(i):
        a=g['accessors'][i];v=g['bufferViews'][a['bufferView']]
        dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        k={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
        assert not a.get('sparse') and not a.get('normalized') and v['buffer']==0
        return np.ndarray((a['count'],k),dtype=dt,buffer=buf,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dt.itemsize*k),dt.itemsize))
    return g,attr,hashlib.sha256(data).hexdigest()

def overlaps(points,tri,weld):
    tree=BVHTree.FromPolygons(points.tolist(),tri.tolist(),all_triangles=True,epsilon=0)
    ortho=weld[tri]
    hits=[]
    for a,b in tree.overlap(tree):
        if a<b and not set(ortho[a]) & set(ortho[b]):hits.append((a,b))
    return hits

def axis_quaternion(v):
 if isinstance(v,(int,float)):return Quaternion((1,0,0),math.radians(v))
 x,y,z=v
 return Quaternion((1,0,0),math.radians(x))@Quaternion((0,1,0),math.radians(y))@Quaternion((0,0,1),math.radians(z))

def read_points(path):
    g,attr,digest=read(path)
    so=[(i,n) for i,n in enumerate(g['nodes']) if 'mesh' in n];assert len(so)==1
    mesh_index,m=so[0]; s=g['skins'][m['skin']]; p=g['meshes'][m['mesh']]['primitives'][0]
    assert p.get('mode',4)==4 and 'JOINTS_1' not in p['attributes']
    pos,weights,joints=(attr(p['attributes'][k]) for k in ['POSITION','WEIGHTS_0','JOINTS_0'])
    tris=attr(p['indices']).reshape(-1,3)
    ibm=attr(s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
    jointnames=[g['nodes'][i]['name'] for i in s['joints']]
    assert np.max(np.abs(weights.sum(1)-1))<1e-6
    parent={c:i for i,n in enumerate(g['nodes']) for c in n.get('children',[])}
    variants={'neutral':{},'elbow_x90':{'lowerarm_l':90},'thigh_x60':{'thigh_r':60},'calf_x60':{'calf_r':60},'demo_x60':dict.fromkeys(['lowerarm_l','calf_r','thigh_r'],60)}
    variants={f'hip-{i:03d}':{'thigh_r':i} for i in range(121)}
    variants.update({f'demo-{i:03d}':dict.fromkeys(['lowerarm_l','calf_r','thigh_r'],i) for i in range(61)})
    result={'sha256':digest,'exportedVertices':len(pos),'triangles':len(tris),'joints':len(jointnames),'animations':len(g.get('animations',[])),'poses':{}}
    _,weld=np.unique(np.rint(pos.astype('float64')*1e6).astype('int64'),axis=0,return_inverse=True)
    result['weldedPositionCount']=len(set(weld))
    homogeneous=np.column_stack((pos,np.ones(len(pos))))
    dominant=np.argmax(weights,axis=1)
    names=np.asarray(jointnames)[joints[np.arange(len(pos)),dominant]]
    def pointset(pose, delta=None, matrix=False):
        world={}
        def visit(i):
            if i in world:return world[i]
            n=g['nodes'][i]
            if 'matrix' in n:
                assert n.get('name') not in pose
                local=np.array(n['matrix']).reshape(4,4).T
            else:
                x,y,z,w=n.get('rotation',[0,0,0,1])
                q=Quaternion((w,x,y,z))
                if n.get('name') in pose:q=q@axis_quaternion(pose[n['name']])
                local=np.eye(4);local[:3,:3]=np.array(q.to_matrix())@np.diag(n.get('scale',[1,1,1]));local[:3,3]=n.get('translation',[0,0,0])
            world[i]=visit(parent[i])@local if i in parent else local
            return world[i]
        skin=np.stack([visit(i) for i in s['joints']])@ibm
        eff=np.einsum('nk,nkij->nij',weights,skin[joints]); x=np.einsum('nij,nj->ni',eff,homogeneous)[:,:3]; return (x,eff[:,:3,:3]) if matrix else (x if delta is None else x+np.einsum('nij,nj->ni',eff[:,:3,:3],delta))
    return pos,tris,joints,weights,jointnames,pointset
