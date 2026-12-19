import bpy, sys
out = sys.argv[sys.argv.index("--")+1]
want = {"4607": [3, 4], "4626": [14, 15]}
for sc in bpy.data.scenes:
    line = next((k for k in want if f"SK_L{k}_P2_Mesh" in sc.objects), None)
    if not line: continue
    m = sc.objects[f"SK_L{line}_P2_Mesh"]; vl = sc.view_layers[0]
    for f in want[line]:
        with bpy.context.temp_override(scene=sc, view_layer=vl):
            sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
            em = m.evaluated_get(dg); me = em.to_mesh(); mw = em.matrix_world
            with open(f"{out}/posed_i2_{line}_f{f}_P2.obj", "w") as fh:
                fh.write(f"# i2 P2 posed clip {line} frame {f}, Blender world Z up metres, vertex order = mesh index\n")
                for v in me.vertices: c = mw @ v.co; fh.write(f"v {c.x:.5f} {c.y:.5f} {c.z:.5f}\n")
                for pl in me.polygons: fh.write("f " + " ".join(str(i + 1) for i in pl.vertices) + "\n")
            em.to_mesh_clear()
print("EXPORTED")
