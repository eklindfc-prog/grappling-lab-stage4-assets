import bpy, sys, json, math
from mathutils import Vector, Matrix
argv = sys.argv[sys.argv.index("--")+1:]
out, tag = argv[0], argv[1]
poses = json.load(open(argv[2]))
sc = bpy.context.scene
rig = bpy.data.objects["Pilot_MPFBRig"]
vis = bpy.data.objects["Male1591_Reference"]
proxy = bpy.data.objects.get("Male1591_Reference_ContactProxy")
for o in sc.objects:
    if o.type == "MESH" and o is not vis:
        o.hide_render = True
# Shade smooth for review (render-only state, file not saved)
for p in vis.data.polygons: p.use_smooth = True
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y = 900, 1100
sc.world = sc.world or bpy.data.worlds.new("W"); sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.05,0.06,0.08,1)
for name,(loc,en) in {"Key":((2.5,-3,3),900),"Fill":((-3,-1.5,2),350),"Rim":((0,3,2.5),500)}.items():
    L = bpy.data.lights.new(name,"AREA"); L.energy=en; L.size=2
    o = bpy.data.objects.new(name,L); sc.collection.objects.link(o); o.location=loc
    o.rotation_euler = (Vector((0,0,1))-Vector(loc)).to_track_quat("-Z","Y").to_euler()
cam = bpy.data.objects.new("RevCam", bpy.data.cameras.new("RevCam")); sc.collection.objects.link(cam); sc.camera = cam
def look(pos, tgt, lens):
    cam.location = pos; cam.data.lens = lens
    cam.rotation_euler = (Vector(tgt)-Vector(pos)).to_track_quat("-Z","Y").to_euler()
views = {"front":((0,-4.2,1.0),(0,0,0.95),50),"side":((4.2,0,1.0),(0,0,0.95),50),"elbow_close":((-1.0,-1.2,1.15),(-0.35,0,1.05),70)}
for pname in argv[3:]:
    for pb in rig.pose.bones: pb.matrix_basis = Matrix.Identity(4)
    for b,ax,ang in poses[pname]:
        pb = rig.pose.bones[b]; pb.rotation_mode="XYZ"; pb.rotation_euler["XYZ".index(ax)] = math.radians(ang)
    bpy.context.view_layer.update()
    for v,(pos,tgt,lens) in views.items():
        look(pos,tgt,lens); sc.render.filepath = f"{out}/{tag}_{pname}_{v}.png"; bpy.ops.render.render(write_still=True)
print("RENDER_DONE")
