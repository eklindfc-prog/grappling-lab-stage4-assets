"""Replay the captured Blender orthographic viewport in Workbench."""
import bpy,sys,json,numpy as np
from pathlib import Path
from mathutils import Quaternion,Vector
root,parent=map(Path,sys.argv[-2:])
v=json.loads(Path('v6/exp_m18/view.json').read_text())
assert v['projection']=='ORTHO' and v['frame']==19
projection=np.array(v['matrix'])
for tag in ['m17','m18','m19','m20','m21']:
    path=parent if tag=='m17' else root/tag/(tag+'.blend')
    bpy.ops.wm.open_mainfile(filepath=str(path),use_scripts=False)
    m=bpy.data.objects['SK_L4626_P2_Mesh']
    sc=m.users_scene[0]
    bpy.context.window.scene=sc
    sc.frame_set(19)
    for o in sc.objects:o.hide_render=o.name not in ['SK_L4626_P1_Mesh','SK_L4626_P2_Mesh']
    cam=bpy.data.objects.new('Regression',bpy.data.cameras.new('Regression'))
    sc.collection.objects.link(cam)
    sc.camera=cam
    cam.data.type='ORTHO'
    cam.data.ortho_scale=2/np.linalg.norm(projection[0,:3])
    cam.rotation_mode='QUATERNION'
    cam.rotation_quaternion=Quaternion(v['rotation'])
    cam.location=Vector(v['location'])+cam.rotation_quaternion@Vector((0,0,4))
    r=sc.render
    r.engine='BLENDER_WORKBENCH'
    sc.display.shading.color_type='MATERIAL'
    sc.display.shading.light='STUDIO'
    r.resolution_x=2100
    r.resolution_y=round(2100*np.linalg.norm(projection[0,:3])/np.linalg.norm(projection[1,:3]))
    r.resolution_percentage=100
    r.pixel_aspect_x=r.pixel_aspect_y=1
    r.image_settings.file_format='PNG'
    bpy.context.view_layer.update()
    dg=bpy.context.evaluated_depsgraph_get()
    mat=np.array(cam.calc_matrix_camera(dg,x=r.resolution_x,y=r.resolution_y)@cam.matrix_world.inverted())
    err=float(abs(mat[:2]-projection[:2]).max())
    print('PROJECTION',tag,err,r.resolution_y,flush=True)
    assert err<1e-5 and sc.frame_current==19
    folder=Path('v6/exp_m18' if tag=='m17' else 'v6/exp_'+tag)
    r.filepath=str((folder/(tag+'-4626-f19.png')).resolve())
    bpy.ops.render.render(write_still=True,scene=sc.name)
