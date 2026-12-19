"""Codex v30/v31/v32 diagnostics: preserve original animation and compare fixed pose transfer."""
import sys,json,re,os
from pathlib import Path
p=Path(__file__).parent
version,clip=sys.argv[sys.argv.index('--')+1:]
assert version in ('v30','v31','v32') and clip in ('4607','4626','4679')
template=(p/f'retarget-ik-pairids-v30-{clip}.py').read_text(encoding="utf-8-sig")
code=template.split("exec(compile((p/'retarget-ik-pairids-extra.py')")[0]
assert len(code)>4000
code=code.replace("f'{color}-neck-v30-reduced.blend'","f'{color}-neck-{version}-reduced.blend'").replace("f'retarget-ik-v30-", "f'report-{version}-{clip}-")
ctx=dict(__name__='__main__',__file__=__file__,version=version,clip=clip)
exec(compile(code, f'base-{clip}.py','exec'),ctx)
os.environ['GL_POSE_VERSION']=version
exec(compile((p/'retarget-ik-pairids-extra.py').read_text(encoding="utf-8-sig"),'verified-pair-audit.py','exec'),ctx)
bpy=ctx['bpy']; sc=ctx['sc']
for time,name in [(1,'first'),(sc.frame_end,'last')]:
 sc.frame_set(time);bpy.context.view_layer.update()
 data={}
 for c in ('blue','red'):
  rig=bpy.data.objects['retarget_'+c]
  data[c]={b.name:[float(v) for row in rig.matrix_world@b.matrix for v in row] for b in rig.pose.bones}
 (p/f'branch-{version}-{clip}-{name}.json').write_text(json.dumps(data))
print('NEON_DIAGNOSTIC',version,clip,sc.frame_start,sc.frame_end,sc.render.fps,sc.render.fps_base,flush=True)
