import bpy, sys
from mathutils import Vector
argv = sys.argv[sys.argv.index("--")+1:]
out, tag, scene_name, frame = argv[0], argv[1], argv[2], int(argv[3])
kit = "--keep-materials" in argv
sc = bpy.data.scenes[scene_name]; bpy.context.window_manager.windows[0].scene = sc if bpy.context.window_manager.windows else None
sc.frame_set(frame)
ids = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in ids else "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y = 1200, 800
sc.view_settings.view_transform = "AgX"
try: sc.view_settings.look = "AgX - Medium High Contrast"
except Exception: pass
sc.view_settings.exposure = -0.4
meshes = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("SK_L")]
for o in sc.objects:
    if o.type == "MESH" and o not in meshes: o.hide_render = "Floor" not in o.name and "Mat" not in o.name
dg = bpy.context.evaluated_depsgraph_get()
pts = []
for o in meshes:
    em = o.evaluated_get(dg); me = em.to_mesh(); pts += [em.matrix_world @ v.co for v in me.vertices]; em.to_mesh_clear()
lo = Vector([min(p[i] for p in pts) for i in range(3)]); hi = Vector([max(p[i] for p in pts) for i in range(3)]); c = (lo + hi) / 2; r = (hi - lo).length / 2
w = bpy.data.worlds.new("RevW"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0.035, 0.04, 0.05, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
fl = bpy.data.meshes.new("RevFloor"); fl.from_pydata([(-4,-4,0),(4,-4,0),(4,4,0),(-4,4,0)], [], [(0,1,2,3)])
fo = bpy.data.objects.new("RevFloor", fl); sc.collection.objects.link(fo); fm = bpy.data.materials.new("RevMat"); fm.use_nodes = True
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.11, 0.12, 0.13, 1); fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85; fl.materials.append(fm)
for o in list(sc.objects):
    if o.type == "LIGHT": o.hide_render = True
for name, off, en in (("K", (2.0, -2.5, 3.0), 700), ("F", (-3, -1, 1.8), 220), ("Rm", (0.5, 3, 2.2), 450)):
    L = bpy.data.lights.new(name, "AREA"); L.energy = en; L.size = 2.5
    lo_ = bpy.data.objects.new(name, L); sc.collection.objects.link(lo_); lo_.location = c + Vector(off)
    lo_.rotation_euler = (c - lo_.location).to_track_quat("-Z", "Y").to_euler()
cam = bpy.data.objects.new("RevCam", bpy.data.cameras.new("RevCam")); sc.collection.objects.link(cam); sc.camera = cam
views = {"three_quarter": Vector((1.6, -2.2, 1.5)), "side": Vector((0.0, -2.9, 0.7)), "top": Vector((0.2, -0.4, 3.0)), "close": Vector((0.7, -1.0, 0.75))}
for v, d in views.items():
    k = 0.55 if v == "close" else 1.0
    cam.location = c + d.normalized() * (r * 2.6 * k + 0.3); cam.data.lens = 50
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = f"{out}/{tag}_{v}.png"; bpy.ops.render.render(write_still=True, scene=sc.name)
print("V6RENDER_DONE", tag)
