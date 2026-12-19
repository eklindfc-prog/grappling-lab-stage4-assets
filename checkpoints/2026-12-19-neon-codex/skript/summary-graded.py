import json
from pathlib import Path
p=Path()
def jr(f):return json.loads(Path(f).read_text(encoding="utf-8-sig"))
clips=('4607','4626','4679')
out={}
for stage in ('v32','v32-torso-15','v32-torso-30','v32-torso-50','v32-torso-75','v32-torso-trial'):
 result=[]
 for c in clips:
  pre=(f'report-v32-{c}-' if stage=='v32' else f'torso-{stage.split(chr(45))[-1]}-{c}-')+(c+'-' if c!='4626' else '')
  joints=[x for col in ('blue','red') for x in jr(pre+col+'.json')]
  hits=jr(f'retarget-ik-{stage}-L{c}-pairids.json')['rows']
  channels={name:[float(e)*1000 for j in joints for n,e in j['errors'] if n==name] for name,_ in joints[0]['errors']}
  torso=[v for n,value in channels.items() if n.startswith(('spine','clavicle','upperarm','head','neck')) for v in value]
  result.append(dict(clip=c,n=len(hits),upperAvgMM=sum(torso)/len(torso),upperMaxMM=max(torso),overallMaxMM=max(j['max_head_mm'] for j in joints),forearmMaxMM=max(channels['lowerarm_l']+channels['lowerarm_r']),extremityMaxMM=max(k['error_mm'] for j in joints for k in j['ik']),unreachable=sum(k['unreachable'] for j in joints for k in j['ik']),angleMax=max(j['max_angle_deg'] for j in joints),crossMax=max(len(h['cross_pairs']) for h in hits),crossSum=sum(len(h['cross_pairs']) for h in hits),selfMax=[max(len(h['self_pairs'][i]) for h in hits) for i in range(2)]))
 out[stage]=result
for stage,rows in out.items():print(stage,[(x['clip'],round(x['upperAvgMM'],2),x['crossMax'],x['crossSum'],x['unreachable']) for x in rows])
(p/'RESULTAT-bröstkorg-profiler.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
