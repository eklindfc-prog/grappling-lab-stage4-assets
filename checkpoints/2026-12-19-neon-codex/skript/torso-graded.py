import numpy as np
from mathutils import Matrix,Quaternion

def refine_torso(rig,src,prefix,mapping,sweeps=3,cap_degrees=16.0,strength=1.0):
 """Improve upper-body landmarks without translations/scaling or changing the source rig."""
 pb=rig.pose.bones
 wishes={n:src.matrix_world@src.pose.bones[prefix+mapping[n]].head for n in ('spine_03','neck_01','head','clavicle_l','clavicle_r','upperarm_l','upperarm_r')}
 def world(b):return rig.matrix_world@b.head
 def related(j,b):
  while b.parent is not None:
   b=b.parent
   if j.name==b.name:return True
  return False
 weights={'spine_03':1.3,'neck_01':1.7,'head':1.2,'clavicle_l':1.2,'clavicle_r':1.2,'upperarm_l':2.0,'upperarm_r':2.0}
 def rotate(b,q):
  world_rest=rig.matrix_world.to_quaternion()
  local=world_rest.inverted()@q@world_rest
  m=b.matrix.copy();rotation=local.to_matrix().to_4x4()
  nxt=rotation@m;nxt.translation=m.translation;b.matrix=nxt
  bpy.context.view_layer.update()
 for _ in range(sweeps):
  for name in ('spine_03','spine_02','spine_01','spine_02','spine_03'):
   b=pb[name];x0=world(b);wanted=[k for k in wishes if related(b,pb[k])]
   if not wanted:continue
   x=np.array([list(world(pb[k])-x0) for k in wanted]); y=np.array([list(wishes[k]-x0) for k in wanted])
   ww=np.array([weights[k] for k in wanted])
   u,d,v=np.linalg.svd((x*ww[:,None]).T@y)
   if d[0]<1e-10:continue
   if d[1]<d[0]*1e-5:
    a=max(range(len(x)),key=lambda i:np.linalg.norm(x[i]));q=Vector(x[a]).rotation_difference(Vector(y[a]))
   else:
    fix=np.eye(3);fix[2,2]=np.linalg.det(v.T@u.T);q=Matrix(v.T@fix@u.T).to_quaternion()
   if q.w<0:q.negate()
   angle=math.degrees(q.angle)
   if angle>1e-7:rotate(b,Quaternion().slerp(q,strength*min(.65,cap_degrees/angle)))
 # Adjust the clavicle direction, not its joint location or length.
 for side in ('l','r'):
  b=pb['clavicle_'+side]; child=pb['upperarm_'+side]
  if not related(b,child):continue
  pivot=world(b);d0=world(child)-pivot;d1=wishes[child.name]-pivot
  if d0.length>1e-5 and d1.length>1e-5:
   q=d0.rotation_difference(d1)
   if q.w<0:q.negate()
   angle=math.degrees(q.angle)
   if angle>1e-7:rotate(b,Quaternion().slerp(q,strength*min(.85,30/angle)))
