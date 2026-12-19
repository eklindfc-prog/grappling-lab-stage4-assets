from pathlib import Path
import json,sys,hashlib
work=Path(sys.argv[1])
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
summary={}
for tag in ['j10','m18','m19','m20','m21']:
    d=Path('v6/exp_'+tag)
    x=work/tag
    glbs=d/'glb' if tag=='j10' else x/'opt/glb'
    row=summary[tag]={}
    for l,f in [(4607,3),(4626,19),(4679,13)]:
        r=read(work/f'{tag}-{l}-frame.json')
        assert r['revision']=='187' and r['frame']==f and abs(r['time']-(f-1)/30)<1e-6
        assert r['sha256']==sha(next(glbs.glob(f'*_{l}_*.glb')))
        row[l]=r
    if tag=='j10':continue
    def load(name):return read(d/(name+'.json'))
    raw,g,a,c,t,h=[load(k) for k in (tag+'-gate','optimized-gate','optimized-480','contact-480','trial','folds')]
    assert raw['input_sha256']==g['input_sha256']==sha(x/(tag+'.blend'))==h['sha256']
    assert g['reference_sha256']==raw['reference_sha256']==sha(Path('baselines/i4-reference/i4-reference.blend'))
    assert t['source_sha256']==read(Path('v6/exp_j10/j10-gate.json'))['input_sha256']
    assert 'assert oe==edges' in (x/(tag+'-reference.log')).read_text()
    assert len(c['samples'])==a['frames']==1059 and len(h['frames'])==138
    assert max(c['samples'],key=lambda r:r['mm'])==c['maximum']
    assert sum(f.stat().st_size for f in glbs.glob('*.glb'))==a['bytes']<=2000000
    assert load('optimized-three')['overall_verdict']=='PASS'
    opts=list(d.glob('*-opt.json'))
    assert len(opts)==3 and all(read(p)['verification']['passed'] and read(p)['verification']['sa_counts_unchanged'] for p in opts)
    for name,pair in load('optimized-binary')['provenance']['raw_and_optimized_sha256'].items():
        assert pair==[sha(x/'glb'/name),sha(glbs/name)]
    row.update(status='REJECTED',standard_480='BLOCKED_EDGE_LIST',supplemental_480=a['status'],
               depth_480=c['maximum'],source=load('contact')['before'],checks=t['checks'],
               raw_gate=sum(raw['gates'].values()),optimized_gate=sum(g['gates'].values()),
               self_pairs=g['metrics']['self_intersection_max_pairs'],folds=[h['over120'],h['over150']],
               regression_png_sha256=sha(d/(tag+'-4626-f19.png')))
    print(tag,row['source'],row['folds'])
Path('v6/exp_m21/evidence.json').write_bytes(json.dumps(summary,indent=2).encode())
