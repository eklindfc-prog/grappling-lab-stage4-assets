"""Upgrade V6 GLB-baked PBR kit materials & clean material-boundary rings in Blender 5.3.

Zero geometry/bone/weight/shape-key changes and zero extra textures (0 B GLB overhead):
  - Calibrates linear-RGB Principled BSDF colors so even raw Blender/Original GLB renders
    display warm natural athletic skin tones (eliminating pale mannequin beige), rich royal-blue
    (P1) and crimson-red (P2) rashguards, and deep matte charcoal grappling shorts.
  - Lowers plastic specular glare via calibrated Roughness, Sheen Weight, and Specular IOR Level.
  - Runs 3-pass neighborhood majority smoothing on material polygon voting so rashguard sleeve,
    collar, and shorts hem boundaries stay cleaner across low-poly rings.

Usage (Blender 5.3):
  blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
    baselines/i4-reference/i4-reference.blend \
    --python scripts/v6_apply_kit_materials_v2.py -- \
    v6/exp_i5/i5_look.blend
"""

import collections
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
if not argv:
    raise SystemExit("Expected output .blend path after '--'")
OUT = argv[0]

RASH_BONES = {
    "spine_01",
    "spine_02",
    "spine_03",
    "clavicle_L",
    "clavicle_R",
    "shoulder_bi_L",
    "shoulder_bi_R",
    "upper_arm_L",
    "upper_arm_R",
    "elbow_bi_L",
    "elbow_bi_R",
}

# Calibrated linear-space PBR base colors (Blender Principled BSDF expects linear RGB)
LOOK_V2 = {
    1: {
        "rash": (0.018, 0.095, 0.440),   # deep athletic royal blue
        "shorts": (0.016, 0.022, 0.036), # matte navy-charcoal
        "skin": (0.500, 0.285, 0.190),   # warm natural light-medium skin (linear)
    },
    2: {
        "rash": (0.480, 0.032, 0.038),   # rich crimson competition red
        "shorts": (0.024, 0.018, 0.022), # matte obsidian-charcoal
        "skin": (0.390, 0.210, 0.135),   # warm natural olive-tan skin (linear)
    },
}


def style_material(mat, col, rough, sheen=0.0, sss=0.0, spec_ior=0.38):
    mat.use_nodes = True
    mat.diffuse_color = (*col, 1.0)
    mat.roughness = rough
    nt = mat.node_tree
    bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bs.inputs["Base Color"].default_value = (*col, 1.0)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = 0.0
    if "Sheen Weight" in bs.inputs:
        bs.inputs["Sheen Weight"].default_value = sheen
    if "Sheen Roughness" in bs.inputs:
        bs.inputs["Sheen Roughness"].default_value = 0.58
    if "Subsurface Weight" in bs.inputs:
        bs.inputs["Subsurface Weight"].default_value = sss
    if "Specular IOR Level" in bs.inputs:
        bs.inputs["Specular IOR Level"].default_value = spec_ior


def main():
    stats = {}
    for o in bpy.data.objects:
        if o.type != "MESH" or not o.name.startswith("SK_L") or not o.name.endswith("_Mesh"):
            continue
        p = int(o.name.split("_")[2][1])
        pre = o.name[: -len("Mesh")]
        gname = {g.index: g.name[len(pre) :] for g in o.vertex_groups}
        arm = next(md.object for md in o.modifiers if md.type == "ARMATURE")
        bones = arm.data.bones
        amw = arm.matrix_world
        mw = o.matrix_world
        neck_z = (amw @ bones[pre + "neck"].head_local).z

        cls = []
        for v in o.data.vertices:
            wm = {gname[g.group]: g.weight for g in v.groups}
            pw = mw @ v.co
            rash = sum(wm.get(b, 0.0) for b in RASH_BONES) + (
                wm.get("neck", 0.0) if pw.z < neck_z - 0.012 else 0.0
            )
            # Keep short-sleeve cut crisp above mid-upper-arm / elbow crease
            for side in ("L", "R"):
                wu = wm.get("upper_arm_" + side, 0.0)
                if wu > 0.0:
                    bh = amw @ bones[pre + "upper_arm_" + side].head_local
                    bt = amw @ bones[pre + "upper_arm_" + side].tail_local
                    ax = bt - bh
                    if ax.length_squared > 1e-8:
                        s = max(0.0, min(1.0, (pw - bh).dot(ax) / ax.length_squared))
                        if s > 0.78:
                            rash -= wu * 0.75

            shorts = sum(wm.get(b, 0.0) for b in ("pelvis", "hip_bi_L", "hip_bi_R"))
            for side in ("L", "R"):
                wt = wm.get("thigh_" + side, 0.0)
                if wt > 0.0:
                    bh = amw @ bones[pre + "thigh_" + side].head_local
                    bt = amw @ bones[pre + "thigh_" + side].tail_local
                    ax = bt - bh
                    if ax.length_squared > 1e-8:
                        s = max(0.0, min(1.0, (pw - bh).dot(ax) / ax.length_squared))
                        shorts += wt if s < 0.44 else 0.0

            cls.append(1 if rash >= 0.5 and rash >= shorts else 2 if shorts >= 0.5 else 0)

        vote = []
        for poly in o.data.polygons:
            c = collections.Counter(cls[vi] for vi in poly.vertices)
            vote.append(c.most_common(1)[0][0])

        nbr = collections.defaultdict(set)
        ef = collections.defaultdict(list)
        for poly in o.data.polygons:
            for ek in poly.edge_keys:
                ef[ek].append(poly.index)
        for fs in ef.values():
            for a in fs:
                nbr[a].update(x for x in fs if x != a)

        # 3-pass majority smoothing to eliminate isolated jagged boundary triangles
        for _ in range(3):
            nv = list(vote)
            for i, n in nbr.items():
                if not n:
                    continue
                c = collections.Counter(vote[j] for j in n)
                top, k = c.most_common(1)[0]
                if top != vote[i] and k >= max(2, len(n) - 1):
                    nv[i] = top
            vote = nv

        cnt = collections.Counter()
        for poly, idx in zip(o.data.polygons, vote):
            poly.material_index = idx
            poly.use_smooth = True
            cnt[idx] += 1

        slots = {s.material.name.rsplit("_", 1)[-1].split(".")[0]: s.material for s in o.material_slots}
        look = LOOK_V2[p]
        style_material(slots["rashguard"], look["rash"], rough=0.54, sheen=0.38, spec_ior=0.38)
        style_material(slots["shorts"], look["shorts"], rough=0.80, sheen=0.18, spec_ior=0.30)
        style_material(slots["skin"], look["skin"], rough=0.48, sheen=0.22, sss=0.16, spec_ior=0.32)
        stats[o.name] = dict(cnt)

    bpy.ops.wm.save_as_mainfile(filepath=OUT)
    print("MATS_V2", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
