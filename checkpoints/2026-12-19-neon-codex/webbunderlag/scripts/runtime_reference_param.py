"""Read-only independent Blender reference for full-vertex GLB comparison."""
import bpy,json,hashlib,sys,numpy as np
from pathlib import Path
ROOT=Path(r'C:\Users\Linus\GrappleMap-Neon-Lab\stage4-skinned-review')
sys.path.insert(0,str(ROOT))
import stage4_refine_parent_carried_exp as base
folder=Path(sys.argv[sys.argv.index('--')+1])
original=ROOT/'skinned-refined-labeled-exp'/'skinned-refined.blend'
candidate=Path(sys.argv[sys.argv.index('--')+2])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(original)=='e186d8b8f148616e1a322653f61b80c91f96dfecbf4e89cd6f57e56539ad27a7'
print('CANDIDATE_SHA',sha(candidate))
def coords(v):return [float(v[0]),float(v[2]),float(-v[1])]
bpy.ops.wm.open_mainfile(filepath=str(original),load_ui=False)
orig={}
for line,slug,kfs in base.PILOT_CLIPS:
 sc=bpy.data.scenes[f'Skinned_L{line}_{slug}']
 for p in (1,2):
  me=sc.objects[f'SK_L{line}_P{p}_Mesh']
  orig[(line,p)]=([coords(v.co) for v in me.data.vertices],[list(e.vertices) for e in me.data.edges])
bpy.ops.wm.open_mainfile(filepath=str(candidate),load_ui=False)
out={}
for line,slug,kfs in base.PILOT_CLIPS:
 sc=bpy.data.scenes[f'Skinned_L{line}_{slug}'];entry={}
 for p in (1,2):
  me=sc.objects[f'SK_L{line}_P{p}_Mesh'];me.data.calc_loop_triangles()
  rest=[coords(v.co) for v in me.data.vertices];edges=[list(e.vertices) for e in me.data.edges]
  old,oe=orig[(line,p)];assert oe==edges and len(old)==len(rest)
  tris=[list(t.vertices) for t in me.data.loop_triangles]
  ekeys={tuple(sorted(e)) for e in edges}
  diags=sorted({tuple(sorted((t[i],t[(i+1)%3]))) for t in tris for i in range(3)}-ekeys)
  rr=np.array(rest);dist=np.linalg.norm(rr[:,None]-rr[None,:],axis=2);np.fill_diagonal(dist,np.inf);assert dist.min()>2e-5
  frames=[]
  for f in range(1,sc.frame_end+1):
   dg=base.set_active_scene(sc,f);em=me.evaluated_get(dg);tmp=em.to_mesh()
   try:frames.append([coords(em.matrix_world@v.co) for v in tmp.vertices])
   finally:em.to_mesh_clear()
  entry[str(p)]={'name':me.name,'rest':rest,'original_rest':old,'edges':edges,'diagonals':diags,'triangles':tris,'frames':frames,'min_separation_m':float(dist.min()),'rest_drift_max_m':float(np.linalg.norm(rr-np.array(old),axis=1).max())}
 out[str(line)]=entry
with (folder/'runtime-reference.json').open('x') as f:json.dump(out,f,separators=(',',':'),allow_nan=False)
print('REFERENCE_WRITTEN',flush=True)
