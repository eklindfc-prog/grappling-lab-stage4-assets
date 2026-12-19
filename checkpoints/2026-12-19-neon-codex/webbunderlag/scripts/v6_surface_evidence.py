"""Verify artifacts for rejected surface trials. This is not a release gate."""
from pathlib import Path
import sys,hashlib,json
work=Path(sys.argv[1])
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
summary={}
source=read(Path('v6/exp_j10/j10-gate.json'))['input_sha256']
patches='--patches' in sys.argv
ref=Path('baselines/i4-reference/i4-reference.blend')
if patches:
    pin=read(Path('v6/exp_m14/reference.json'))
    assert pin['j10']==source and digest(ref)==pin['previous_i4_sha256']
    ref=work/'surface-reference.blend'
    assert digest(ref)==pin['reference_sha256']
for tag in (['j10','m14','m15','m16','m17'] if patches else ['j10','m10','m11','m12','m13']):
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
    def load(name):return read(folder/(name+'.json'))
    raw=load(tag+'-gate')
    gate=load('optimized-gate')
    trial=load('trial')
    assert raw['input_sha256']==gate['input_sha256']==digest(work/tag/f'{tag}.blend')
    assert raw['reference_sha256']==gate['reference_sha256']==digest(ref)
    assert trial['source_sha256']==source
    folds=load('folds')
    assert folds['sha256']==gate['input_sha256']
    assert all(trial['checks'][k] for k in ('anchors','positions','branch','influences'))
    opt=[read(x) for x in folder.glob('*-opt.json')]
    assert len(opt)==3 and all(x['verification']['passed'] and x['verification']['sa_counts_unchanged'] for x in opt)
    for name,pair in load('optimized-binary')['provenance']['raw_and_optimized_sha256'].items():
        assert pair==[digest(work/tag/'glb'/name),digest(glbs/name)]
    for three,audit in [('threejs_validation_report','runtime-native-480hz-volume-audit'),('optimized-three','optimized-480')]:
        t=load(three)
        a=load(audit)
        assert str(t['three_revision'])=='187' and a['frames']==1059 and a['bytes']==t['combined_bytes']
    assert a['bytes']==sum(x.stat().st_size for x in glbs.glob('*.glb'))<=2000000
    assert t['overall_verdict']=='PASS' and t['accuracy']['maxRestVertexMatchErr']==0
    assert 'assert oe==edges' in (work/tag/(tag+'-reference.log')).read_text()
    c=load('contact')['before']
    assert c['frames']==69 and len(folds['frames'])==138
    if patches:
        stock=load('stock-optimized-gate')
        assert stock['input_sha256']==gate['input_sha256']
        assert stock['reference_sha256']==pin['previous_i4_sha256']
        summary[tag].update(stock_optimized_gate=sum(stock['gates'].values()),
                            stock_failed=[k for k,v in stock['gates'].items() if not v])
        dense=load('contact-480')
        assert len(dense['samples'])==1059
        assert dense['maximum']==max(dense['samples'],key=lambda x:x['mm'])
        assert dense['at_or_over_40']==sum(x['mm']>=40 for x in dense['samples'])
        m=gate['metrics']
        pairs=m['self_intersection_max_pairs']
        summary[tag].update(diagnostic_reference=pin['reference_sha256'],
            dense_max=dense['maximum'],dense_over_or_equal=dense['at_or_over_40'],
            gate_cross=m['cross_player_max_pairs'],thresholds=dict(
                depth=c['max_depth_mm']<40 and c['mean_depth_mm']<7,
                dense=dense['maximum']['mm']<40,cross=c['max_tri_pairs']<=447,
                self_p1=pairs['1']<=495,self_p2=pairs['2']<=505,
                severe=folds['over150']<=833,morph=trial['checks']['morph']))
    else:
        assert folds['over150']>833
    print(tag,sum(raw['gates'].values()),sum(gate['gates'].values()),a['status'],c,folds['over150'],gate['metrics']['self_intersection_max_pairs'])
    summary[tag].update(verdict='REJECTED',standard_480='BLOCKED_EDGE_LIST',
        supplemental_optimized_480=a['status'],optimized_bytes=a['bytes'],folds=[folds['over120'],folds['over150']],
        raw_gate=sum(raw['gates'].values()),optimized_gate=sum(gate['gates'].values()),
        contact=c,self_pairs=gate['metrics']['self_intersection_max_pairs'],checks=trial['checks'])
Path('v6/exp_m17/evidence.json' if patches else 'v6/exp_m13/evidence.json').write_text(json.dumps(summary,indent=2))
