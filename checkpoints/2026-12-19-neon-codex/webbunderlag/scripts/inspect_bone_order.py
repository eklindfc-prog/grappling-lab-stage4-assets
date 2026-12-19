import bpy, sys, json, re
sys.path.insert(0, r"C:\Users\Linus\GrappleMap-Neon-Lab\stage4-skinned-review\diagnostics")
src = open(r"C:\Users\Linus\GrappleMap-Neon-Lab\stage4-skinned-review\diagnostics\07_candidate_comparison_and_quality_gate.py", encoding="utf-8").read()
ns = {"Tuple": tuple, "Optional": None}
blk = src[src.index("BONE_HIERARCHY:"):src.index("PARENTS_42")]
exec("from typing import Tuple, Optional\n" + blk.replace("BONE_HIERARCHY: Tuple[Tuple[str, Optional[str]], ...] =", "BONE_HIERARCHY ="), ns)
exp = list(ns["BONES_42"])
out = {}
for a in [o for o in bpy.data.objects if o.type == "ARMATURE"]:
    pre = a.name.replace("Armature", "")
    names = [b.name for b in a.data.bones]
    stripped = [n[len(pre):] if n.startswith(pre) else n for n in names]
    diff = [(i, s, e) for i, (s, e) in enumerate(zip(stripped, exp)) if s != e]
    out[a.name] = {"count": len(names), "same_set": sorted(stripped) == sorted(exp), "first_diffs": diff[:6]}
print("BONEDUMP " + json.dumps(out))
