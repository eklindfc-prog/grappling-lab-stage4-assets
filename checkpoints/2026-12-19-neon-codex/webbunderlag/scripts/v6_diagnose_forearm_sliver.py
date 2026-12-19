"""Diagnose folded / dark-sliver triangles on V6 posed meshes (e.g., raised forearm / elbow crease).

Read-only diagnostic script for Blender 5.3: evaluates all 69 frames across clips 4607, 4626, 4679
and reports triangles exhibiting extreme shading folds:
  - Dihedral fold angle > --dihedral-deg (default 115 deg) with an adjacent triangle
  - Sharp aspect ratio (longest edge / altitude > --aspect-limit, default 10.0)
  - Inverted or grazing vertex normal vs triangle face normal (dot < 0.25)

Outputs a concise JSON summary grouped by (player, dominant_bone, face_verts) so the exact
root vertices causing the dark forearm sliver are measured before any geometry or weight edit.

Usage (Blender 5.3):
  blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
    baselines/i4-reference/i4-reference.blend \
    --python scripts/v6_diagnose_forearm_sliver.py -- \
    --report v6/exp_i4/sliver-diagnostics.json
"""

import collections
import json
import math
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def opt(name, default=None, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


REPORT = opt("--report")
DIHEDRAL_DEG = opt("--dihedral-deg", 115.0, float)
ASPECT_LIMIT = opt("--aspect-limit", 10.0, float)
NORMAL_DOT_MIN = opt("--normal-dot-min", 0.25, float)
CLIPS = [4607, 4626, 4679]


def scene_of(line):
    return next(s for s in bpy.data.scenes if f"SK_L{line}_P1_Mesh" in s.objects)


def frame_eval(sc, f):
    vl = sc.view_layers[0]
    with bpy.context.temp_override(scene=sc, view_layer=vl):
        sc.frame_set(f)
        vl.update()
        return bpy.context.evaluated_depsgraph_get()


def dominant_bones(m):
    pre = m.name[: -len("Mesh")]
    gname = {g.index: g.name[len(pre) :] for g in m.vertex_groups}
    out = {}
    for v in m.data.vertices:
        if not v.groups:
            out[v.index] = "unassigned"
        else:
            best = max(v.groups, key=lambda g: g.weight)
            out[v.index] = gname.get(best.group, "unknown")
    return out


def tri_metrics(co, tri):
    a, b, c = co[tri[0]], co[tri[1]], co[tri[2]]
    ab = b - a
    ac = c - a
    bc = c - b
    cross = ab.cross(ac)
    area = 0.5 * cross.length
    nrm = cross.normalized() if cross.length > 1e-12 else None
    max_e = max(ab.length, ac.length, bc.length)
    alt = (2.0 * area / max_e) if max_e > 1e-12 else 0.0
    aspect = (max_e / alt) if alt > 1e-12 else 999.0
    return area, nrm, aspect


def main():
    findings = []
    grouped = collections.defaultdict(
        lambda: {
            "hits": 0,
            "max_dihedral_deg": 0.0,
            "max_aspect": 0.0,
            "min_vnorm_dot": 1.0,
            "worst_at": None,
            "bones": [],
        }
    )

    for line in CLIPS:
        sc = scene_of(line)
        for p in (1, 2):
            m = sc.objects[f"SK_L{line}_P{p}_Mesh"]
            dbone = dominant_bones(m)
            for f in range(1, sc.frame_end + 1):
                dg = frame_eval(sc, f)
                em = m.evaluated_get(dg)
                me = em.to_mesh()
                mw = em.matrix_world
                mw3 = mw.to_3x3()
                co = [mw @ v.co for v in me.vertices]
                vn = [(mw3 @ v.normal).normalized() for v in me.vertices]
                me.calc_loop_triangles()
                tris = [tuple(t.vertices) for t in me.loop_triangles]
                em.to_mesh_clear()

                edge_tris = collections.defaultdict(list)
                t_nrm = []
                t_aspect = []
                t_area = []
                for ti, tri in enumerate(tris):
                    area, nrm, aspect = tri_metrics(co, tri)
                    t_area.append(area)
                    t_nrm.append(nrm)
                    t_aspect.append(aspect)
                    for i in range(3):
                        u, v = tri[i], tri[(i + 1) % 3]
                        edge_tris[(min(u, v), max(u, v))].append(ti)

                for ti, tri in enumerate(tris):
                    nrm = t_nrm[ti]
                    if nrm is None:
                        continue
                    max_dih = 0.0
                    for i in range(3):
                        u, v = tri[i], tri[(i + 1) % 3]
                        for nb in edge_tris[(min(u, v), max(u, v))]:
                            if nb != ti and t_nrm[nb] is not None:
                                dot = max(-1.0, min(1.0, nrm.dot(t_nrm[nb])))
                                deg = math.degrees(math.acos(dot))
                                if deg > max_dih:
                                    max_dih = deg
                    min_vdot = min(nrm.dot(vn[vi]) for vi in tri)
                    aspect = t_aspect[ti]

                    if max_dih >= DIHEDRAL_DEG or aspect >= ASPECT_LIMIT or min_vdot <= NORMAL_DOT_MIN:
                        bones = sorted({dbone[vi] for vi in tri})
                        key = f"P{p}:{tri[0]}-{tri[1]}-{tri[2]}"
                        rec = grouped[key]
                        rec["hits"] += 1
                        rec["bones"] = bones
                        if max_dih > rec["max_dihedral_deg"]:
                            rec["max_dihedral_deg"] = round(max_dih, 1)
                            rec["worst_at"] = f"{line}_f{f}"
                        if aspect > rec["max_aspect"]:
                            rec["max_aspect"] = round(aspect, 2)
                        if min_vdot < rec["min_vnorm_dot"]:
                            rec["min_vnorm_dot"] = round(min_vdot, 3)

                        if any(
                            b.startswith(("forearm", "elbow", "upper_arm")) for b in bones
                        ) and (max_dih >= DIHEDRAL_DEG or min_vdot <= NORMAL_DOT_MIN):
                            findings.append(
                                {
                                    "clip": line,
                                    "frame": f,
                                    "player": f"P{p}",
                                    "verts": list(tri),
                                    "bones": bones,
                                    "dihedral_deg": round(max_dih, 1),
                                    "aspect": round(aspect, 2),
                                    "min_vnorm_dot": round(min_vdot, 3),
                                    "area_mm2": round(t_area[ti] * 1e6, 2),
                                }
                            )

    top_all = sorted(
        [{"tri": k, **v} for k, v in grouped.items()],
        key=lambda x: (-x["max_dihedral_deg"], -x["hits"]),
    )[:30]
    top_arm = sorted(
        findings,
        key=lambda x: (-x["dihedral_deg"], x["min_vnorm_dot"]),
    )[:25]

    payload = {
        "thresholds": {
            "dihedral_deg": DIHEDRAL_DEG,
            "aspect_limit": ASPECT_LIMIT,
            "normal_dot_min": NORMAL_DOT_MIN,
        },
        "arm_sliver_hits_total": len(findings),
        "top_arm_slivers": top_arm,
        "top_all_creases": top_all,
    }
    print(
        "[sliver-diag]",
        json.dumps(
            {
                "arm_sliver_hits_total": len(findings),
                "worst_arm_3": top_arm[:3],
            }
        ),
        flush=True,
    )
    if REPORT:
        with open(REPORT, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)


if __name__ == "__main__":
    main()
