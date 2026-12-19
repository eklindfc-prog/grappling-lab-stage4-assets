"""Export a self-contained text pack of the V6 h5 candidate for an offline model (no PC access).
Writes OBJ meshes (rest + worst keyframes), rig JSON and per-vertex data JSON. Read-only on the blend."""
import bpy, sys, json, os, math
from mathutils import Vector
from mathutils.bvhtree import BVHTree

out = sys.argv[sys.argv.index("--") + 1]
anchor_path = sys.argv[sys.argv.index("--") + 2]
os.makedirs(out, exist_ok=True)
CLIPS = [(4607, 4), (4626, 7), (4679, 3)]
DIRS = [Vector((1, 0.0013, 0.0007)).normalized(), Vector((0.0011, 1, 0.0017)).normalized(), Vector((0.0009, 0.0015, 1)).normalized()]
am = json.load(open(anchor_path, encoding="utf-8-sig"))
anchors = {1: set(), 2: set()}
for scd in am["scenes"].values():
    for pk, pm in scd["players"].items():
        for j in pm.values():
            anchors[int(pk.split("_")[1])].update(j["skin_correspondence"]["vertex_indices"])

def scene_of(line):
    return next(s for s in bpy.data.scenes if f"SK_L{line}_P1_Mesh" in s.objects)

def frame_eval(sc, f):
    vl = sc.view_layers[0]
    with bpy.context.temp_override(scene=sc, view_layer=vl):
        sc.frame_set(f); vl.update()
        return bpy.context.evaluated_depsgraph_get()

def posed(m, dg):
    em = m.evaluated_get(dg); me = em.to_mesh(); mw = em.matrix_world
    co = [mw @ v.co for v in me.vertices]; me.calc_loop_triangles()
    tris = [tuple(t.vertices) for t in me.loop_triangles]; em.to_mesh_clear()
    return co, tris

def inside(bvh, p):
    votes = 0
    for d in DIRS:
        n, o = 0, p.copy()
        for _ in range(64):
            h = bvh.ray_cast(o, d)
            if h[0] is None: break
            n += 1; o = h[0] + d * 1e-6
        votes += n % 2
    return votes >= 2

def write_obj(path, co, polys, name):
    with open(path, "w") as f:
        f.write(f"# {name} | Blender world space, Z up, metres | vertex order = mesh vertex index (0-based in JSON, 1-based in OBJ)\n")
        for c in co: f.write(f"v {c.x:.5f} {c.y:.5f} {c.z:.5f}\n")
        for p in polys: f.write("f " + " ".join(str(i + 1) for i in p) + "\n")

sc0 = scene_of(4607)
summary = {"pack": "Grappling Lab V6 h5 offline pack", "units": "metres, Blender world, Z up", "vertex_count": None, "files": []}
for p in (1, 2):
    m = sc0.objects[f"SK_L4607_P{p}_Mesh"]; arm = sc0.objects[f"SK_L4607_P{p}_Armature"]; pre = f"SK_L4607_P{p}_"
    mw = m.matrix_world; amw = arm.matrix_world
    rest = [mw @ v.co for v in m.data.vertices]; polys = [list(pl.vertices) for pl in m.data.polygons]
    summary["vertex_count"] = len(rest)
    write_obj(f"{out}/P{p}_rest.obj", rest, polys, f"P{p} rest (bind) mesh"); summary["files"].append(f"P{p}_rest.obj")
    rig = {b.name[len(pre):]: {"parent": b.parent.name[len(pre):] if b.parent else None,
                               "head": [round(x, 5) for x in amw @ b.head_local], "tail": [round(x, 5) for x in amw @ b.tail_local]}
           for b in arm.data.bones}
    json.dump(rig, open(f"{out}/P{p}_rig.json", "w"), indent=0); summary["files"].append(f"P{p}_rig.json")
    gname = {g.index: g.name[len(pre):] for g in m.vertex_groups}
    # existing corrective magnitude (max over all clips/frames) and penetration depth (max over keyframes)
    corr_max = [0.0] * len(rest); pen_max = [0.0] * len(rest); pen_where = [None] * len(rest)
    for line, nkf in CLIPS:
        sc = scene_of(line); mm = sc.objects[f"SK_L{line}_P{p}_Mesh"]; other = sc.objects[f"SK_L{line}_P{3 - p}_Mesh"]
        kb = mm.data.shape_keys.key_blocks; basis = kb[0].data
        corr = [k for k in list(kb)[1:] if "_Corr_" in k.name]
        for f in range(1, sc.frame_end + 1):
            dg = frame_eval(sc, f)
            vals = {k.name: k.value for k in corr}
            em = mm.evaluated_get(dg)
            ek = em.data.shape_keys.key_blocks if em.data.shape_keys else None
            w = {k.name: (ek[k.name].value if ek else k.value) for k in corr}
            for i in range(len(basis)):
                d = Vector()
                for k in corr:
                    if abs(w[k.name]) > 1e-9: d += (k.data[i].co - basis[i].co) * w[k.name]
                if d.length > corr_max[i]: corr_max[i] = d.length
            if (f - 1) % 6 == 0:
                co_s, tr_s = posed(mm, dg); co_o, tr_o = posed(other, dg)
                bvh = BVHTree.FromPolygons(co_o, tr_o, all_triangles=True)
                for i, c in enumerate(co_s):
                    if inside(bvh, c):
                        d = bvh.find_nearest(c)[3] or 0.0
                        if d > pen_max[i]: pen_max[i] = d; pen_where[i] = f"{line}/f{f}"
    verts = []
    for i, v in enumerate(m.data.vertices):
        ws = sorted(((gname[g.group], round(g.weight, 4)) for g in v.groups if g.weight > 0), key=lambda x: -x[1])[:4]
        verts.append({"i": i, "w": ws, "anchor": i in anchors[p],
                      "corr_max_mm": round(corr_max[i] * 1000, 2), "headroom_mm": round(max(0.0, 21.8 - corr_max[i] * 1000), 2),
                      "pen_max_mm": round(pen_max[i] * 1000, 2), "pen_at": pen_where[i]})
    mats = [0] * len(rest)
    for pl in m.data.polygons:
        for vi in pl.vertices: mats[vi] = max(mats[vi], pl.material_index)
    for v in verts: v["material"] = ["skin", "rashguard", "shorts"][mats[v["i"]]]
    json.dump(verts, open(f"{out}/P{p}_vertices.json", "w"), separators=(",", ":")); summary["files"].append(f"P{p}_vertices.json")
# worst keyframes posed (both athletes, world space) for spatial context
for line, f in ((4607, 7), (4626, 19), (4679, 13)):
    sc = scene_of(line); dg = frame_eval(sc, f)
    for p in (1, 2):
        mm = sc.objects[f"SK_L{line}_P{p}_Mesh"]; co, _t = posed(mm, dg)
        write_obj(f"{out}/posed_{line}_f{f}_P{p}.obj", co, [list(pl.vertices) for pl in mm.data.polygons], f"P{p} posed clip {line} frame {f}")
        summary["files"].append(f"posed_{line}_f{f}_P{p}.obj")
json.dump(summary, open(f"{out}/pack-summary.json", "w"), indent=1)
print("PACK_DONE", summary["files"])
