"""Run the v3 binary verifier on the optimized GLBs instead of exporting again."""
import sys, json, shutil, hashlib, bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import stage4_export_skinned_glb_v3 as v3

blend=Path(bpy.data.filepath)
scratch=blend.parent
tag=scratch.name
results=Path('v6/exp_'+tag)
raw=json.loads((results/'stage4_skinned_glb_report.json').read_text())
assert raw['provenance']['input_blend_sha256']==v3.sha256_file(blend)
hashes={}
def optimized_input(destination,*args):
    original=scratch/'glb'/destination.name
    optimized=scratch/'opt/glb'/destination.name
    report=json.loads((results/(destination.stem+'-opt.json')).read_text())
    assert report['verification']['passed'] and report['verification']['sa_counts_unchanged']
    assert Path(report['optimization']['input_path']).samefile(original)
    assert Path(report['optimization']['output_path']).samefile(optimized)
    hashes[destination.name]=[v3.sha256_file(f) for f in (original,optimized)]
    shutil.copyfile(optimized,destination)
    assert v3.sha256_file(destination)==hashes[destination.name][1]

# Only select input bytes. Keep binary LBS, counts, budgets and branch checks.
v3.export_skinned_clip_glb=optimized_input
folder=scratch/'verified-opt'
sys.argv=['verify','--','--skinned-blend',str(blend),'--expected-blend-sha256',raw['provenance']['input_blend_sha256'],
          '--source-json',str(Path('../technical-ready-v3/source-frames.json').resolve()),
          '--anchor-map',str(scratch/'anchor-map.json'),'--output-dir',str(folder)]
code=v3.main()
r=json.loads((folder/'stage4_skinned_glb_report.json').read_text())
r['provenance']['input_kind']='post-optimizer binary validation'
r['provenance']['raw_and_optimized_sha256']=hashes
(results/'optimized-binary.json').write_text(json.dumps(r,indent=2))
if code:raise SystemExit(code)
