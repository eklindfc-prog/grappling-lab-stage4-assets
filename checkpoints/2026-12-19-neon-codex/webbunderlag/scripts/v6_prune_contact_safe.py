import bpy, sys, collections
argv = sys.argv[sys.argv.index("--")+1:]; out, thr = argv[0], float(argv[1]) / 1000.0
saved = collections.defaultdict(dict)  # (mesh, key) -> {vi: co}
for o in bpy.data.objects:
    if o.type != "MESH" or not o.data.shape_keys: continue
    kb = o.data.shape_keys.key_blocks; basis = kb[0].data
    for k in kb:
        if "_Contact_" not in k.name: continue
        for i, d in enumerate(k.data):
            dl = (d.co - basis[i].co).length
            if 0 < dl < thr:
                saved[(o.name, k.name)][i] = d.co.copy(); d.co = basis[i].co.copy()
def violators():
    bad = collections.defaultdict(set)
    for sc in bpy.data.scenes:
        ms = [o for o in sc.objects if o.type == "MESH" and o.name.startswith("SK_L") and o.name.endswith("_Mesh")]
        if not ms: continue
        rest = {m.name: [(e.vertices[0], e.vertices[1], (m.data.vertices[e.vertices[0]].co - m.data.vertices[e.vertices[1]].co).length) for e in m.data.edges] for m in ms}
        vl = sc.view_layers[0]
        for f in range(sc.frame_start, sc.frame_end + 1):
            with bpy.context.temp_override(scene=sc, view_layer=vl):
                sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
                for m in ms:
                    em = m.evaluated_get(dg); me = em.to_mesh(); co = [v.co.copy() for v in me.vertices]; em.to_mesh_clear()
                    for a, b, rl in rest[m.name]:
                        if rl > 1e-6:
                            r = (co[a] - co[b]).length / rl
                            if r < 0.18 or r > 3.25: bad[m.name].update((a, b))
    return bad
restored = 0
for rnd in range(6):
    bad = violators()
    print("ROUND", rnd, {k: sorted(v) for k, v in bad.items()}, flush=True)
    if not bad: break
    # restore on every clip of the same player (keeps branch identical)
    for (mname, kname), d in saved.items():
        pl = mname.split("_")[2]
        verts = set().union(*[v for k, v in bad.items() if k.split("_")[2] == pl])
        k = bpy.data.objects[mname].data.shape_keys.key_blocks[kname]
        for vi in list(d):
            if vi in verts: k.data[vi].co = d.pop(vi); restored += 1
    for o in bpy.data.objects:
        if o.type == "MESH": o.data.update()
bpy.ops.wm.save_as_mainfile(filepath=out)
print("PRUNE_SAFE restored", restored)
