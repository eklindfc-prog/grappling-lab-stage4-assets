import bpy, collections
for o in bpy.data.objects:
    if o.type == "MESH" and o.name.startswith("SK_L4626"):
        c = collections.Counter(p.material_index for p in o.data.polygons)
        print("MAT", o.name, [ (i, s.material.name if s.material else None, tuple(round(x,2) for x in s.material.diffuse_color) if s.material else None) for i, s in enumerate(o.material_slots)], dict(c), "polys", len(o.data.polygons), "uv", len(o.data.uv_layers), "attrs", [a.name for a in o.data.attributes if a.domain in ("POINT","CORNER")][:12])
