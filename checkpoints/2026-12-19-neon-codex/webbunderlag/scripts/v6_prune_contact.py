import bpy, sys
argv = sys.argv[sys.argv.index("--")+1:]; out, thr = argv[0], float(argv[1]) / 1000.0
tot = kept = 0
for o in bpy.data.objects:
    if o.type != "MESH" or not o.data.shape_keys: continue
    kb = o.data.shape_keys.key_blocks; basis = kb[0].data
    for k in kb:
        if "_Contact_" not in k.name: continue
        for i, d in enumerate(k.data):
            dl = (d.co - basis[i].co).length
            if dl > 0:
                tot += 1
                if dl < thr: d.co = basis[i].co.copy()
                else: kept += 1
bpy.ops.wm.save_as_mainfile(filepath=out)
print("PRUNED", tot, "kept", kept)
