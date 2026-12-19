import bpy, sys, collections, json
out = sys.argv[sys.argv.index("--")+1]
RASH = {"spine_01","spine_02","spine_03","clavicle_L","clavicle_R","shoulder_bi_L","shoulder_bi_R","upper_arm_L","upper_arm_R","elbow_bi_L","elbow_bi_R"}
SHORTS = {"pelvis","hip_bi_L","hip_bi_R","thigh_L","thigh_R"}
LOOK = {
 1: {"rash": (0.030, 0.105, 0.420), "shorts": (0.018, 0.022, 0.035), "skin": (0.62, 0.42, 0.31)},
 2: {"rash": (0.520, 0.045, 0.040), "shorts": (0.022, 0.020, 0.022), "skin": (0.50, 0.33, 0.24)},
}
def style(mat, col, rough, sheen=0.0, sss=0.0):
    mat.use_nodes = True; mat.diffuse_color = (*col, 1.0); mat.roughness = rough
    nt = mat.node_tree; bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bs.inputs["Base Color"].default_value = (*col, 1.0); bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = 0.0
    if "Sheen Weight" in bs.inputs: bs.inputs["Sheen Weight"].default_value = sheen
    if "Subsurface Weight" in bs.inputs: bs.inputs["Subsurface Weight"].default_value = sss
    if "Specular IOR Level" in bs.inputs: bs.inputs["Specular IOR Level"].default_value = 0.35 if sss else 0.45
stats = {}
for o in bpy.data.objects:
    if o.type != "MESH" or not o.name.startswith("SK_L") or not o.name.endswith("_Mesh"): continue
    p = int(o.name.split("_")[2][1]); pre = o.name[:-len("Mesh")]
    gname = {g.index: g.name[len(pre):] for g in o.vertex_groups}
    arm = next(md.object for md in o.modifiers if md.type == "ARMATURE")
    bones = arm.data.bones; amw = arm.matrix_world; mw = o.matrix_world
    neck_z = (amw @ bones[pre + "neck"].head_local).z
    cls = []
    for v in o.data.vertices:
        wm = {gname[g.group]: g.weight for g in v.groups}
        pw = mw @ v.co
        rash = sum(wm.get(b, 0) for b in RASH) + (wm.get("neck", 0) if pw.z < neck_z - 0.01 else 0)
        shorts = sum(wm.get(b, 0) for b in ("pelvis", "hip_bi_L", "hip_bi_R"))
        for side in ("L", "R"):
            wt = wm.get("thigh_" + side, 0)
            if wt:
                bh, bt = amw @ bones[pre + "thigh_" + side].head_local, amw @ bones[pre + "thigh_" + side].tail_local
                ax = bt - bh; s = max(0.0, min(1.0, (pw - bh).dot(ax) / ax.length_squared))
                shorts += wt if s < 0.45 else 0
        cls.append(1 if rash >= 0.5 and rash >= shorts else 2 if shorts >= 0.5 else 0)
    vote = []
    for poly in o.data.polygons:
        c = collections.Counter(cls[vi] for vi in poly.vertices); vote.append(c.most_common(1)[0][0])
    nbr = collections.defaultdict(set); ef = collections.defaultdict(list)
    for poly in o.data.polygons:
        for ek in poly.edge_keys: ef[ek].append(poly.index)
    for fs in ef.values():
        for a in fs:
            nbr[a].update(x for x in fs if x != a)
    for _ in range(2):
        nv = list(vote)
        for i, n in nbr.items():
            c = collections.Counter(vote[j] for j in n)
            top, k = c.most_common(1)[0]
            if top != vote[i] and k >= max(2, len(n) - 1): nv[i] = top
        vote = nv
    cnt = collections.Counter()
    for poly, idx in zip(o.data.polygons, vote):
        poly.material_index = idx; cnt[idx] += 1
    slots = {s.material.name.rsplit("_", 1)[-1].split(".")[0]: s.material for s in o.material_slots}
    L = LOOK[p]
    style(slots["rashguard"], L["rash"], 0.42, sheen=0.25)
    style(slots["shorts"], L["shorts"], 0.68, sheen=0.15)
    style(slots["skin"], L["skin"], 0.48, sss=0.12)
    for poly in o.data.polygons: poly.use_smooth = True
    stats[o.name] = dict(cnt)
bpy.ops.wm.save_as_mainfile(filepath=out)
print("MATS", json.dumps(stats))
