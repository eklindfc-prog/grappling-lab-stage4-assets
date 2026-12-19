import json,os,math
from pathlib import Path
p=Path(__file__).parent
def read(n):return json.loads((p/n).read_text(encoding="utf-8-sig"))
clips=('4607','4626','4679'); colors=('blue','red'); out={}
def matrixdiff(a,b):return max(abs(x-y) for c in colors for n in a[c] for x,y in zip(a[c][n],b[c][n]))
for version in ('v30','v31','v32'):
 es=[r for c in clips for col in colors for r in read(f'report-{version}-{c}-'+(c+'-' if c!='4626' else '')+col+'.json')]
 ekl=[k['error_mm'] for r in es for k in r['ik']]
 assert len(es)==138 and len(ekl)==552
 entries={c:read(f'retarget-ik-{version}-L{c}-pairids.json')['rows'] for c in clips}
 frames={c:len(r) for c,r in entries.items()};assert sum(frames.values())==69
 j={k:[max(len(row[k][i]) for r in entries.values() for row in r) for i in (0,1)] for k in ('self_pairs',)}
 j['cross_pairs']=max(len(row['cross_pairs']) for r in entries.values() for row in r)
 q=read(f'branch-{version}-4607-last.json')
 branches={c:matrixdiff(q,read(f'branch-{version}-{c}-first.json')) for c in clips[1:]}
 edges={c:read(f'{c}-{version}-480-edges.json') for c in colors}
 row=dict(crossingsOutputFrames=frames,  jointsMaxMM=max(r['max_head_mm'] for r in es), jointDirectionsMaxDegrees=max(r['max_angle_deg'] for r in es), extremitiesMaxMM=max(ekl), branchWorldMatrixDeltaMax=branches, pairCountsOriginalTime=j, singleFigureHipEdgeWarnings={c:edges[c]['violations'] for c in colors})
 if version in ('v30','v32'):
  dense={c:read(f'contact-480-{version}-{c}.json') for c in clips}
  assert sum(v['sampleCount'] for v in dense.values())==1059
  row['densePairCounts480Hz']={c:{'samples':d['sampleCount'],'peaks':[max(r[i] for r in d['rows']) for i in (2,3,4)],'sums':[sum(r[i] for r in d['rows']) for i in (2,3,4)]} for c,d in dense.items()}
  row['densePairMaxAll']=[max(v['peaks'][i] for v in row['densePairCounts480Hz'].values()) for i in range(3)]
 out[version]=row
(p/'RESULTAT-neon.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(out,indent=2,ensure_ascii=False))
