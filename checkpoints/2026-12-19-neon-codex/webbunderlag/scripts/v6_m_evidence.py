"""Check the evidence from the scratch exports, not a release gate."""
import json,sys,hashlib
from pathlib import Path
work=Path(sys.argv[1])
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
summary={}
for tag in ['j10','m6','m7','m8','m9']:
    folder=Path('v6/exp_'+tag)
    glbs=folder/'glb' if tag=='j10' else work/tag/'opt/glb'
    row={}
    for line,f in [(4607,3),(4626,19),(4679,13)]:
        record=read(work/f'{tag}-{line}-frame.json')
        assert record['revision']=='187' and record['frame']==f and abs(record['time']-(f-1)/30)<1e-6
        assert record['sha256']==digest(next(glbs.glob(f'*_{line}_*.glb')))
        row[line]=record
    summary[tag]=dict(mobile=row)
    if tag=='j10':continue
    gate=read(folder/f'{tag}-gate.json')
    trial=read(folder/'trial.json')
    assert gate['input_sha256']==digest(work/tag/f'{tag}.blend')
    assert trial['source_sha256']==read(Path('v6/exp_j10/j10-gate.json'))['input_sha256']
    assert read(folder/'folds.json')['sha256']==gate['input_sha256']
    assert len(gate['gates'])==18 and all(gate['gates'].values())
    assert all(trial['checks'][k] for k in ('anchors','positions','branch','influences'))
    opt=[read(x) for x in folder.glob('*-opt.json')]
    assert len(opt)==3 and all(x['verification']['passed'] and x['verification']['sa_counts_unchanged'] for x in opt)
    for three,audit in [('threejs_validation_report','runtime-native-480hz-volume-audit'),('optimized-three','optimized-480')]:
        t=read(folder/(three+'.json'))
        a=read(folder/(audit+'.json'))
        assert t['overall_verdict']=='PASS' and str(t['three_revision'])=='187'
        assert a['frames']==1059 and a['status']=='FULLMESH_AUDIT_PASS'
        assert a['bytes']==t['combined_bytes']
    assert a['bytes']==sum(x.stat().st_size for x in glbs.glob('*.glb'))<=2000000
    folds=read(folder/'folds.json')
    c=read(folder/'contact.json')['before']
    assert c['frames']==69 and len(folds['frames'])==138
    assert folds['over150']>833 and c['max_depth_mm']>=40
    summary[tag].update(verdict='REJECTED',standard_480='BLOCKED_EDGE_LIST' if tag=='m6' else 'PASS',
        supplemental_480='PASS' if tag=='m6' else None,optimized_bytes=a['bytes'],folds=[folds['over120'],folds['over150']],
        contact=c,self_pairs=gate['metrics']['self_intersection_max_pairs'],checks=trial['checks'])
    print(tag,a['bytes'],folds['over150'],c['max_depth_mm'],gate['metrics']['self_intersection_max_pairs'])
Path('v6/exp_m9/evidence.json').write_text(json.dumps(summary,indent=2))
