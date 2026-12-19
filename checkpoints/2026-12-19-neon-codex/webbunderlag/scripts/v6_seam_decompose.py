import bpy
for l in (4607, 4626, 4679):
    sc = next(s for s in bpy.data.scenes if f"SK_L{l}_P1_Mesh" in s.objects); vl = sc.view_layers[0]
    for p in (1, 2):
        m = bpy.data.objects[f"SK_L{l}_P{p}_Mesh"]
        r0 = (m.data.vertices[491].co - m.data.vertices[311].co).length
        kb = m.data.shape_keys.key_blocks if m.data.shape_keys else []
        mx = max(((k.data[491].co - kb[0].data[491].co).length, (k.data[311].co - kb[0].data[311].co).length) for k in list(kb)[1:]) if kb else None
        res = {}
        for mode in ("full", "no_morph", "morph_only"):
            arm = [md for md in m.modifiers if md.type == "ARMATURE"][0]
            arm.show_viewport = mode != "morph_only"
            if m.data.shape_keys:
                for k in list(kb)[1:]: k.mute = mode == "no_morph"
            with bpy.context.temp_override(scene=sc, view_layer=vl):
                sc.frame_set(1); dg = bpy.context.evaluated_depsgraph_get()
                em = m.evaluated_get(dg); me = em.to_mesh(); r = (me.vertices[491].co - me.vertices[311].co).length; em.to_mesh_clear()
            res[mode] = round(r / r0, 2)
            arm.show_viewport = True
            for k in list(kb)[1:]: k.mute = False
        print("SEAM", l, p, "rest_mm", round(r0*1000,2), "maxkey_mm", [round(x*1000,1) for x in mx] if mx else None, res, flush=True)
