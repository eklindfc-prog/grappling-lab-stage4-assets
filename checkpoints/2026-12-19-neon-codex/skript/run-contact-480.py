import bpy,json,sys,os,numpy as np
from pathlib import Path
from mathutils.bvhtree import BVHTree
p=Path(__file__).parent
version,clip=sys.argv[sys.argv.index('--')+1:]
assert version in ('v30','v32') and clip in ('4607','4626','4679')
template=(p/f'retarget-ik-pairids-v30-{clip}.py').read_text(encoding="utf-8-sig")
code=template.split("exec(compile((p/'retarget-ik-pairids-extra.py')")[0]
assert len(code)>4000
code=code.replace("f'{color}-neck-v30-reduced.blend'","f'{color}-neck-{version}-reduced.blend'").replace("f'retarget-ik-v30-", "f'dense-work-{version}-{clip}-")
ctx=dict(__name__='__main__',__file__=__file__,version=version,clip=clip)
exec(compile(code, f'base-{clip}.py','exec'),ctx)
sc=ctx['sc']; meshes=[bpy.data.objects[f'mesh_{c}'] for c in ('blue','red')]
assert sc.render.fps==30 and sc.render.fps_base==1
tri=[];seam_tri=[]
for mesh in meshes:
 mesh.data.calc_loop_triangles()
 t=np.array([tuple(f.vertices) for f in mesh.data.loop_triangles]);tri.append(t)
 rest=np.array([v.co[:] for v in mesh.data.vertices]);_,weld=np.unique(np.rint(rest*1e6).astype(int),axis=0,return_inverse=True)
 seam_tri.append([frozenset(row) for row in weld[t]])
triangles=[t.tolist() for t in tri];rows=[]
for i in range((sc.frame_end-sc.frame_start)*16+1):
 f=sc.frame_start+i/16;sc.frame_set(int(f),subframe=f-int(f)); dg=bpy.context.evaluated_depsgraph_get();trees=[]
 for mesh,t in zip(meshes,triangles):
  m=mesh.evaluated_get(dg);coords=[m.matrix_world@v.co for v in m.data.vertices]
  trees.append(BVHTree.FromPolygons(coords,t,all_triangles=True))
 row=[i,f]
 for k,tree in enumerate(trees):
  faces=seam_tri[k];row.append(sum(a<b and not(faces[a]&faces[b]) for a,b in tree.overlap(tree)))
 row.append(len(trees[0].overlap(trees[1])));rows.append(row)
(p/f'contact-480-{version}-{clip}.json').write_text(json.dumps({'diagnostic':True,'version':version,'clip':clip,'fps':480,'sampleCount':len(rows),'fields':['sample','sourceFrame','selfBlue','selfRed','cross'],'rows':rows},separators=(',',':')))
print('DENSE',version,clip,len(rows),[max(r[j] for r in rows) for j in (2,3,4)],flush=True)
