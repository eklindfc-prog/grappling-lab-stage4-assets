import bpy,json,math,sys
from pathlib import Path
from mathutils import Vector,Matrix
p=Path(__file__).parent
source=Path(r'C:/Users/Linus/GrappleMap-Neon-Lab/stage4-continuation-20261218/v6/exp_j10/j10.blend')
bpy.ops.wm.open_mainfile(filepath=str(source),use_scripts=False)
sc=bpy.data.scenes['Skinned_L4607_Back_to_pre_web'];bpy.context.window.scene=sc

def set_aim(b, direction):
 rest=(b.bone.tail_local-b.bone.head_local).normalized()
 mat=(rest.rotation_difference(direction.normalized())@b.bone.matrix_local.to_quaternion()).to_matrix().to_4x4()
 mat.translation=b.head;b.matrix=mat;bpy.context.view_layer.update()
def solve_chain(rig,src,prefix,up,lo,end,source_up,source_lo,source_end):
 a=rig.pose.bones[up];b=rig.pose.bones[lo]
 def srcpoint(name):return src.matrix_world@src.pose.bones[prefix+name].head
 P=rig.matrix_world@a.head;W=srcpoint(source_end);E=srcpoint(source_lo)
 target=W-P;D=target.length;L1=a.bone.length;L2=b.bone.length
 if D<1e-8:return {'error_mm':0,'unreachable':True}
 axis=target.normalized();R=max(abs(L1-L2)+1e-5,min(D,L1+L2-1e-5))
 along=(L1*L1-L2*L2+R*R)/(2*R);height=math.sqrt(max(0,L1*L1-along*along))
 pole=(E-P)-axis*(E-P).dot(axis)
 if pole.length<1e-6:pole=axis.cross(Vector((0,0,1)))
 if pole.length<1e-6:pole=axis.cross(Vector((0,1,0)))
 elbow=P+axis*along+pole.normalized()*height
 set_aim(a,elbow-P);start=rig.matrix_world@b.head
 set_aim(b,(P+axis*R)-start)
 actual=rig.matrix_world@rig.pose.bones[end].head
 return {'error_mm':(actual-W).length*1000,'unreachable':D>L1+L2 or D<abs(L1-L2)}

for color in ('blue','red'):
 with bpy.data.libraries.load(str(p/f'{color}-neck-v30-reduced.blend'),link=False) as (s,t):t.objects=['Pilot_MPFBRig','Male1591_Reference']
 rig,mesh=t.objects
 sc.collection.objects.link(rig);sc.collection.objects.link(mesh)
 rig.name='retarget_'+color;mesh.name='mesh_'+color
 rig.animation_data_clear();mesh.data.shape_keys.animation_data_clear()
 rig.matrix_world.identity()
 src=bpy.data.objects['SK_L4607_P'+('1' if color=='blue' else '2')+'_Armature']
 prefix='SK_L4607_P'+('1' if color=='blue' else '2')+'_'
 mapping={'pelvis':'pelvis','spine_01':'spine_01','spine_02':'spine_01','spine_03':'spine_02','neck_01':'neck','head':'head'}
 for side in ('l','r'):
  for a,b in [('clavicle','clavicle'),('upperarm','upper_arm'),('lowerarm','forearm'),('hand','hand'),('thigh','thigh'),('calf','shin'),('foot','foot'),('ball','toe')]:mapping[a+'_'+side]=b+'_'+side.upper()
 case=json.loads((p/f'{color}.json').read_text())
 rows=[]
 for f in range(1,sc.frame_end+1):
  sc.frame_set(f);bpy.context.view_layer.update()
  pelvis_src=src.matrix_world@src.pose.bones[prefix+'pelvis'].head
  root=rig.pose.bones['pelvis'];rig.location=pelvis_src-root.bone.head_local
  for bone in rig.pose.bones:
   if bone.name not in mapping:continue
   orig=src.pose.bones[prefix+mapping[bone.name]]
   # Apply source rest-to-pose world rotation to target rest frame.
   R=(src.matrix_world.to_quaternion()@orig.matrix.to_quaternion()@orig.bone.matrix_local.to_quaternion().inverted())
   rest_src=(orig.bone.tail_local-orig.bone.head_local).normalized()
   rest_dst=(bone.bone.tail_local-bone.bone.head_local).normalized()
   desired=(src.matrix_world.to_3x3()@(orig.tail-orig.head)).normalized()
   target=rest_dst.rotation_difference(desired)@bone.bone.matrix_local.to_quaternion()
   if bone.name=='pelvis':
    def basis(x,z):
     x=x.normalized();z=(z-x*x.dot(z)).normalized();y=z.cross(x).normalized();return Matrix((x,y,z)).transposed()
    sl=src.matrix_world@src.pose.bones[prefix+'thigh_L'].head;sr=src.matrix_world@src.pose.bones[prefix+'thigh_R'].head;up=(src.matrix_world@src.pose.bones[prefix+'spine_03'].tail)-pelvis_src
    tl=rig.data.bones['thigh_l'].head_local;tr=rig.data.bones['thigh_r'].head_local;tu=rig.data.bones['neck_01'].head_local-rig.data.bones['pelvis'].head_local
    target=(basis(sl-sr,up)@basis(tl-tr,tu).transposed()).to_quaternion()@bone.bone.matrix_local.to_quaternion()
   matrix=bone.matrix.copy();matrix=target.to_matrix().to_4x4();matrix.translation=bone.head
   bone.matrix=matrix;bpy.context.view_layer.update()
  bpy.context.view_layer.update()
  ik=[]
  for side in ('l','r'):
   ik.append(solve_chain(rig,src,prefix,'upperarm_'+side,'lowerarm_'+side,'hand_'+side,'upper_arm_'+side.upper(),'forearm_'+side.upper(),'hand_'+side.upper()))
   ik.append(solve_chain(rig,src,prefix,'thigh_'+side,'calf_'+side,'foot_'+side,'thigh_'+side.upper(),'shin_'+side.upper(),'foot_'+side.upper()))
  bpy.context.view_layer.update()
  errors=[];orient=[]
  for name,srcname in mapping.items():
   a=src.pose.bones[prefix+srcname];b=rig.pose.bones[name]
   ah=src.matrix_world@a.head;bh=rig.matrix_world@b.head
   at=src.matrix_world@a.tail;bt=rig.matrix_world@b.tail
   errors.append((name,(ah-bh).length))
   orient.append((name,math.degrees((at-ah).angle(bt-bh))))
  q=rig.pose.bones['thigh_r'].matrix_basis.to_quaternion(); thigh_angle=math.degrees(2*math.atan2(q.x,q.w)); rows.append(dict(ik=ik,thigh_angle=thigh_angle,frame=f,max_head_mm=max(x[1] for x in errors)*1000,mean_head_mm=sum(x[1] for x in errors)/len(errors)*1000,max_angle_deg=max(x[1] for x in orient),errors=errors,angles=orient))
  for bone in rig.pose.bones:
   bone.rotation_mode='QUATERNION';bone.keyframe_insert('rotation_quaternion',frame=f);bone.keyframe_insert('location',frame=f)
  rig.keyframe_insert('location',frame=f)
  print('FRAME',color,f,round(rows[-1]['max_head_mm'],1),round(rows[-1]['max_angle_deg'],1),flush=True)
 (p/f'retarget-ik-v30-4607-{color}.json').write_text(json.dumps(rows,indent=2))
print('REVIEW_ONLY')




exec(compile((p/'retarget-ik-pairids-extra.py').read_text(),str(p/'retarget-ik-pairids-extra.py'),'exec'))
