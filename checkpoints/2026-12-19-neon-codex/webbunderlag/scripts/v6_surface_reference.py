"""Supplemental 480 Hz input. Include all historical AND current edges.
Use the barycentric parent and the same local sculpt offset for new points in
the historical rest space. Never substitute this for the stock edge-list gate.
"""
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
tag=folder.name
report=json.loads(Path('v6/exp_'+tag+'/trial.json').read_text())
assert report['tag']==tag and tag in tuple('m'+str(i) for i in range(10,22))
out={}
canonical={}
def edge_set(es):return {tuple(sorted(e)) for e in es}
def verify(p,rest,edges,old,oe):
 extra=report.get('new_P'+str(p),[])
 assert len(rest)==len(old)+len(extra)
 actual=edge_set(edges)
 original=edge_set(oe)
 expected=set(original)
 for patch in report.get('reshape_P'+str(p),[]):
  expected.remove(tuple(patch['removed']))
  for tri in patch['triangles']:
   expected.update(edge_set([(tri[k-1],tri[k]) for k in range(3)]))
 parent_count=len(old)
 for i,row in enumerate(extra,parent_count):
  assert np.linalg.norm(np.array(rest[i])-coords(row['co']))<1e-6
  ids=row['ids']
  w=np.array(row['coeff'])
  assert abs(w.sum()-1)<1e-5 and w.min()>=0 and max(ids)<parent_count
  delta=w@(np.array(old)[ids]-np.array(rest)[ids])
  old.append((np.array(rest[i])+delta).tolist())
  if tag!='m10':
   expected.update((k,i) for k in ids)
  else:
   n=(i-parent_count)%9
   if n:
    j=(n-1)%4
    expected.add((i-3,i) if j==3 else (i,i+1))
    expected.add((i-n,i) if n<=4 else (i-4,i))
    if n>4:expected.add((ids[j],i))
 if p==2 and 'rings' in report:
  index=parent_count
  for inner,outer in report['rings']:
   first=index
   for a,b in zip(inner,outer,strict=True):
    expected.remove(tuple(sorted((a,b))))
    expected.add((index,index+1 if index+1<first+len(inner) else first) if index+1<first+len(inner) else (first,index))
    index+=1
  assert index==len(rest)
 assert actual==expected,(len(actual),len(expected),list(actual^expected)[:10])
 if p not in canonical:canonical[p]=(rest,actual)
 assert canonical[p]==(rest,actual)
 return sorted(actual|original)

for line,slug,kfs in base.PILOT_CLIPS:
 sc=bpy.data.scenes[f'Skinned_L{line}_{slug}'];entry={}
 for p in (1,2):
  me=sc.objects[f'SK_L{line}_P{p}_Mesh'];me.data.calc_loop_triangles()
  rest=[coords(v.co) for v in me.data.vertices];edges=[list(e.vertices) for e in me.data.edges]
  old,oe=orig[(line,p)];edges=verify(p,rest,edges,old,oe)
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
