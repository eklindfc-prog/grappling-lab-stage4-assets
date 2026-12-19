import bpy, sys, json, collections
from mathutils.bvhtree import BVHTree
out = sys.argv[sys.argv.index("--")+1]; res = {}
for sc in bpy.data.scenes:
    m = next((o for o in sc.objects if o.name.startswith("SK_L") and o.name.endswith("_P2_Mesh")), None)
    if not m: continue
    names = {g.index: g.name.split("_P2_")[-1] for g in m.vertex_groups}
    dom = [names[max(v.groups, key=lambda g: g.weight).group] for v in m.data.vertices]
    vl = sc.view_layers[0]
    for f in range(sc.frame_start, sc.frame_end + 1):
        with bpy.context.temp_override(scene=sc, view_layer=vl):
            sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
            em = m.evaluated_get(dg); me = em.to_mesh(); me.calc_loop_triangles()
            co = [em.matrix_world @ v.co for v in me.vertices]; tris = [tuple(t.vertices) for t in me.loop_triangles]; em.to_mesh_clear()
        t = BVHTree.FromPolygons(co, tris, all_triangles=True)
        pairs = [(i, j) for i, j in t.overlap(t) if i < j and not set(tris[i]) & set(tris[j])]
        zones = collections.Counter()
        verts = set()
        for i, j in pairs:
            a = collections.Counter(dom[v] for v in tris[i]).most_common(1)[0][0]; b = collections.Counter(dom[v] for v in tris[j]).most_common(1)[0][0]
            zones["/".join(sorted((a, b)))] += 1; verts.update(tris[i] + tris[j])
        res[f"{sc.name.split('_')[1]}_f{f}"] = {"pairs": len(pairs), "zones": dict(zones.most_common(6)), "verts": sorted(verts)}
json.dump(res, open(out, "w"))
top = sorted(res.items(), key=lambda kv: -kv[1]["pairs"])[:5]
for k, v in top: print("TOP", k, v["pairs"], v["zones"])
