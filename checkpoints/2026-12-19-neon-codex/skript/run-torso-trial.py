import sys,json,os
from pathlib import Path
p=Path(__file__).parent
clip=sys.argv[-1];assert clip in ('4607','4626','4679')
template=(p/f'retarget-ik-pairids-v30-{clip}.py').read_text(encoding="utf-8-sig")
code=template.split("exec(compile((p/'retarget-ik-pairids-extra.py')")[0]
code=code.replace("f'{color}-neck-v30-reduced.blend'","f'{color}-neck-v32-reduced.blend'").replace("f'retarget-ik-v30-", "f'torso-trial-{clip}-")
assert code.count('  ik=[]')==1 and code.count('for color in')==1
marker='for color in'
code=code.replace(marker,(p/'torso-refinement.py').read_text(encoding='utf-8-sig')+'\n'+marker,1)
code=code.replace("  ik=[]","  refine_torso(rig,src,prefix,mapping)\n  ik=[]")
ctx=dict(__name__='__main__',__file__=__file__,clip=clip)
exec(compile(code, f'base-{clip}.py','exec'),ctx)
os.environ['GL_POSE_VERSION']='v32-torso-trial'
exec(compile((p/'retarget-ik-pairids-extra.py').read_text(encoding="utf-8-sig"),'verified-pair-audit.py','exec'),ctx)
bpy=ctx['bpy'];scene=ctx['sc']
for time,name in [(1,'first'),(scene.frame_end,'last')]:
 scene.frame_set(time);bpy.context.view_layer.update()
 data={}
 for c in ('blue','red'):
  rig=bpy.data.objects['retarget_'+c]
  data[c]={b.name:[float(v) for row in rig.matrix_world@b.matrix for v in row] for b in rig.pose.bones}
 (p/f'branch-torso-{clip}-{name}.json').write_text(json.dumps(data))
