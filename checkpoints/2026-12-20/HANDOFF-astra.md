# Handoff – Grappling Lab 3D, Stage 4 (2026-12-18)

> **OWNER DIRECTIVE (2026-12-19) – READ FIRST:**
> **STOP all m-series patching (`m22+`) immediately.** Keep `j10` as the frozen verified baseline.
>
> The owner explicitly approves relaxing the old geometry constraints because the problem is over-constrained and burning quota with no net progress:
> 1. You may replace/retopologize the 1,053-vertex base mesh to a cleaner athletic male mesh (keep the 42-bone V6 rig and animation intact; drop the 0.1 mm old-vertex displacement lock and old edge-list precondition).
> 2. You may raise the morph/offset ceiling where needed on the shoulder/collar and allow small local clavicle/shoulder pose corrections on the worst frames (e.g. `4626 f19`) to eliminate the wedge collapse and >20 mm interpenetration.
> 3. **Hard quota stop:** run ONE clean prototype, render `4626 f19` + `4607 f3` side-by-side against `j10`, and report the measured numbers. Do NOT iterate past 1 attempt without asking the owner first.

Repo: `eklindfc-prog/grappling-lab-3d` (private), branch `main`. Local folder:
`C:\Users\Linus\GrappleMap-Neon-Lab\stage4-continuation-20261218`. `.blend` files are local only (see `.gitignore`).
Full history and measurements: `PROGRESS-20261218.md`. Nothing here is production; originals live outside the repo, untouched.

## Current best candidate: `v6/exp_i4/i4.blend` (local)
= `v6/exp_h/h5.blend` + rest-space offsets `v6/exp_i/offsets_i4.json`. Gate geometry reference re-baselined to i4
(owner-approved): `baselines/i4-reference/i4-reference.blend`, SHA-256 in `baselines/i4-reference/BASELINE.json`.

| Check | i4 |
|---|---|
| Quality gate (`scripts/07b_quality_gate_reference_bone_order.py`) | 18/18 |
| 480 Hz full-mesh audit (1,059 frames) | PASS |
| Edge ratios (limit 0.18–3.25) | 0.1875–3.228 |
| Self-intersection pairs P1 / P2 (limits 505 / 522) | 483 / 512 |
| Cross-athlete pairs, worst frame (limit 659) | 475 |
| Penetration: verts inside other athlete / frame, max depth | 72.8, 54.1 mm |
| Skin landmarks rms / max / pair (exporter v3 = Three.js r187) | 13.93 / 40.96 / 16.26 mm |
| Morph single / combined (limit 22 mm) | 21.8 / 21.8 mm |
| Combined GLB (budget 2,097,152 B) | 1,905,684 B |

## Hard rules (never relax)
42-bone V6 hierarchy, rest matrices, animation and the 69 GrappleMap frames (commit 032c8f9) exact; shared branch pose
(4607 last = 4626 first = 4679 first) bit-identical; ≤4 normalized weights; anchor vertices from `anchor-map.json`
untouched; thresholds above unchanged; never certify volume on self-intersecting meshes; never separate the athletes or
hide contact with camera/transparency; do not overwrite candidates or originals; no production changes.

## How to validate a candidate (Windows, Blender 5.3.1, Node)
```powershell
scripts\run_v6_checks.ps1 -X <new folder with anchor-map.json> -Blend <candidate.blend> -Tag <tag>
```
Runs exporter v3 (`scripts/stage4_export_skinned_glb_v3.py`, applies morph targets), Three.js r187 validator, gate 07b
against the i4 reference, runtime reference and the 480 Hz audit. Contact metric:
`blender -b <blend> --factory-startup -P scripts/v6_contact_morphs.py -- --measure --report <json>`.
Offsets from an external model: `scripts/apply_playground_offsets.py`; rest checks: `scripts/check_rest_offsets.py`.

## Known remaining defects (ranked)
1. Visible interpenetration between athletes (72.8 verts/frame, up to 54 mm). Surface morphs are at the 21.8 mm budget;
   further gains need base-shape/anatomy changes or better contact surfaces.
2. Folded triangles at P1 upper arm / armpit (verts 132,133,655 and 123,124,139,140; `v6/exp_i4/sliver-diagnostics.json`):
   dark sliver artefact.
3. P2 neck self-overlap (largest self-intersection zone, `v6/exp_i2/i2-p2-self-pairs.json`).
4. Mannequin head, mitten hands, block feet; 1,053 vertices per athlete limits detail; ~190 KB GLB headroom.

## Rejected attempts (do not repeat)
- i1, i3: offsets moved a vertex next to an unmoved one in elbow/neck creases → posed edge collapse.
- i5 (contact rebake on i4): no real gain, GLB over budget.
- Kit materials v2: paler colours, jagged sleeve boundary.
- Gemini Male1591 contact-proxy script as written: made intersections worse.

## App (React/Vite/Express, `npm run dev`)
Review viewer for candidates, gates, contact and renders; Three.js pinned to 0.187.0. Tests/typecheck not run by Claude.
