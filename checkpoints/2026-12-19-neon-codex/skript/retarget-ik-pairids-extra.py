import json,numpy as np,hashlib,struct,os
from pathlib import Path
from mathutils.bvhtree import BVHTree
p=Path(__file__).parent
version=os.environ['GL_POSE_VERSION']
meshes=[bpy.data.objects['mesh_blue'],bpy.data.objects['mesh_red']]
tri=[];weld=[];keys=[]
for m in meshes:
 m.data.calc_loop_triangles();t=[tuple(x.vertices) for x in m.data.loop_triangles];tri.append(t)
 rest=np.array([v.co[:] for v in m.data.vertices],dtype=float);rounded=np.rint(rest*1e6).astype(np.int32)
 _,wd=np.unique(rounded,axis=0,return_inverse=True);weld.append(wd)
 ids=[]
 for face in t:
  coords=sorted(tuple(int(c) for c in rounded[i]) for i in face)
  ids.append(hashlib.blake2b(struct.pack('<9i',*(x for point in coords for x in point)),digest_size=16).hexdigest())
 keys.append(ids)
def pairid(a,b):return hashlib.blake2b((a+b).encode('ascii'),digest_size=12).hexdigest()
rows=[]
for f in range(1,sc.frame_end+1):
 sc.frame_set(f);bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();trees=[]
 for m,t in zip(meshes,tri):
  e=m.evaluated_get(dg);coords=[e.matrix_world@v.co for v in e.data.vertices];trees.append(BVHTree.FromPolygons(coords,t,all_triangles=True))
 selfs=[]
 for k,tree in enumerate(trees):
  ids=[]
  for i,j in tree.overlap(tree):
   if i<j and not set(weld[k][list(tri[k][i])])&set(weld[k][list(tri[k][j])]):
    x,y=sorted((keys[k][i],keys[k][j]));ids.append(pairid(x,y))
  selfs.append(sorted(set(ids)))
 cross=sorted(set(pairid(keys[0][i],keys[1][j]) for i,j in trees[0].overlap(trees[1])))
 rows.append(dict(frame=f,self_pairs=selfs,cross_pairs=cross))
 if f%10==0 or f==sc.frame_end:print('PAIRIDS',version,sc.name,f,'/',sc.frame_end,flush=True)
clip=sc.name.split('_')[1]
result={'diagnostic_only':True,'identity_quantization_mm':.001,'version':version,'scene':sc.name,'samples':len(rows),'rows':rows}
(p/f'retarget-ik-{version}-{clip}-pairids.json').write_text(json.dumps(result,separators=(',',':')))
print('IDS_DONE',version,sc.name,len(rows),flush=True)
