import bpy, collections
for sc in bpy.data.scenes:
    ms = [o for o in sc.objects if o.type=="MESH" and o.name.startswith("SK_L") and o.name.endswith("_Mesh")]
    if not ms: continue
    m = ms[0]; kb = m.data.shape_keys.key_blocks
    be = collections.Counter(len(e.link_faces) if False else 0 for e in [])
    import bmesh; bm = bmesh.new(); bm.from_mesh(m.data); bnd = sum(1 for e in bm.edges if not e.is_manifold); bm.free()
    print("KEYS", sc.name, m.name, [k.name for k in kb], "frame_end", sc.frame_end, "nonmanifold_edges", bnd, "anim", bool(m.data.shape_keys.animation_data and m.data.shape_keys.animation_data.action))
    vl = sc.view_layers[0]
    for f in range(1, sc.frame_end + 1, 6):
        with bpy.context.temp_override(scene=sc, view_layer=vl):
            sc.frame_set(f)
        print("  F", f, {k.name: round(k.value, 3) for k in list(kb)[1:] if abs(k.value) > 1e-4})
