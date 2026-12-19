import bpy, collections, json
off = json.load(open(r"C:\Users\Linus\GrappleMap-Neon-Lab\stage4-continuation-20261218\v6\exp_i\offsets_i3.json"))
out = collections.Counter(); ex = {}
for sc in bpy.data.scenes:
    for p in (1, 2):
        m = next((o for o in sc.objects if o.name.endswith(f"_P{p}_Mesh") and o.name.startswith("SK_L")), None)
        if not m: continue
        pre = m.name[:-5]; gname = {g.index: g.name[len(pre)-3:] for g in m.vertex_groups}
        rest = [(e.vertices[0], e.vertices[1], (m.data.vertices[e.vertices[0]].co - m.data.vertices[e.vertices[1]].co).length) for e in m.data.edges]
        vl = sc.view_layers[0]
        for f in range(sc.frame_start, sc.frame_end + 1):
            with bpy.context.temp_override(scene=sc, view_layer=vl):
                sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
                em = m.evaluated_get(dg); me = em.to_mesh(); co = [v.co.copy() for v in me.vertices]; em.to_mesh_clear()
            for a, b, rl in rest:
                r = (co[a] - co[b]).length / rl
                if r < 0.18 or r > 3.25:
                    k = (p, a, b); out[k] += 1
                    if k not in ex or abs(r - 1) > abs(ex[k][0] - 1): ex[k] = (round(r, 3), round(rl * 1000, 1), sc.name[10:16], f)
for (p, a, b), n in out.most_common(15):
    v = bpy.data.objects[f"SK_L4607_P{p}_Mesh"].data.vertices
    dom = lambda i: max(v[i].groups, key=lambda g: g.weight).group
    names = {g.index: g.name.replace(f"SK_L4607_P{p}_", "") for g in bpy.data.objects[f"SK_L4607_P{p}_Mesh"].vertex_groups}
    oa = off[f"P{p}"].get(str(a)); ob = off[f"P{p}"].get(str(b))
    print(f"P{p} edge {a}-{b} frames {n} worst {ex[(p,a,b)]} bones {names[dom(a)]}/{names[dom(b)]} off_a {oa} off_b {ob}")
print("TOTAL_EDGES", len(out))
