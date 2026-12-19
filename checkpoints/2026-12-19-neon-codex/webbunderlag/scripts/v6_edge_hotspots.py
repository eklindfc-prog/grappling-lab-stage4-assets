import bpy, sys, json, collections
from mathutils import Vector
out = sys.argv[sys.argv.index("--")+1]
res = {"edges": {}, "per_scene": {}}
agg = collections.defaultdict(lambda: {"viol": 0, "max": 0.0, "min": 9.0, "kf": 0})
for sc in bpy.data.scenes:
    meshes = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("SK_L") and o.name.endswith("_Mesh")]
    if not meshes: continue
    vl = sc.view_layers[0]
    rest = {}
    for m in meshes:
        mw = m.matrix_world
        vr = [mw @ v.co for v in m.data.vertices]
        rest[m.name] = [(e.vertices[0], e.vertices[1], (vr[e.vertices[0]]-vr[e.vertices[1]]).length) for e in m.data.edges]
    cnt = 0
    for f in range(sc.frame_start, sc.frame_end + 1):
        with bpy.context.temp_override(scene=sc, view_layer=vl):
            sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
            for m in meshes:
                em = m.evaluated_get(dg); me = em.to_mesh(); co = [em.matrix_world @ v.co for v in me.vertices]
                p = m.name.split("_")[2]
                for a, b, rl in rest[m.name]:
                    if rl <= 1e-6: continue
                    r = (co[a]-co[b]).length / rl
                    if r < 0.18 or r > 3.25:
                        k = f"{p}:{a}-{b}"; d = agg[k]; d["viol"] += 1; d["max"] = max(d["max"], r); d["min"] = min(d["min"], r)
                        d["kf"] += (f - 1) % 6 == 0; cnt += 1
                em.to_mesh_clear()
    res["per_scene"][sc.name] = cnt
# describe edges using any scene's mesh for that player (topology identical across clips)
mesh_by_p = {}
for o in bpy.data.objects:
    if o.type == "MESH" and o.name.endswith("_Mesh") and o.name.startswith("SK_L"):
        mesh_by_p.setdefault(o.name.split("_")[2], o)
def desc(m, vi):
    v = m.data.vertices[vi]
    ws = sorted(((m.vertex_groups[g.group].name.split("_",3)[-1], round(g.weight,3)) for g in v.groups), key=lambda x: -x[1])
    return {"co": [round(c,3) for c in (m.matrix_world @ v.co)], "w": ws}
top = sorted(agg.items(), key=lambda kv: -kv[1]["viol"])
total = sum(d["viol"] for d in agg.values())
res["total_violations"] = total; res["unique_edges"] = len(agg)
for k, d in top[:30]:
    p, e = k.split(":"); a, b = map(int, e.split("-")); m = mesh_by_p[p]
    res["edges"][k] = dict(d, a=desc(m, a), b=desc(m, b), rest_len_mm=round((m.data.vertices[a].co - m.data.vertices[b].co).length*1000, 2))
json.dump(res, open(out, "w"), indent=1)
print("HOTSPOT total", total, "unique", len(agg), res["per_scene"])
