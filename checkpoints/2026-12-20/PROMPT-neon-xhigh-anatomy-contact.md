Grappling Lab – Stage 4E: Anatomy + contact-surface rebuild on the V6 42-bone rig

Act as a senior 3D character artist, Blender 5.3 Python engineer, biomechanics specialist and WebGL optimization engineer.
You cannot see my files or run Blender. Write code that I run locally, and never claim results you have not seen.
Mark every number you give as either MEASURED (copied from this prompt) or EXPECTED (your estimate).

## Environment
- Windows 11, Blender 5.3.1 (`C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`), Node + Three.js r187.
- Work folder: `C:\Users\Linus\GrappleMap-Neon-Lab\stage4-continuation-20261218` (scripts in `scripts\`).
- Input candidate (never overwrite): `v6\exp_h\h5.blend`. Write the new candidate to `v6\exp_i\`.
- Full check runner I will execute afterwards (do not rewrite it):
  `scripts\run_v6_checks.ps1 -X <folder> -Blend <blend> -Tag <tag>` → GLB export, Three.js r187, quality gate (07b), 480 Hz full-mesh audit.
- Source: GrappleMap commit 032c8f9, blob dd9cecb (verified). 3 clips: 4607 Back to pre-web (4 keyframes), 4626 To spider web (7), 4679 Trap far arm (3); 6 frames between keyframes; 69 frames total. 4607 last frame == 4626 first == 4679 first (shared branch pose, must stay bit-identical).

## Scene structure (MEASURED)
- Scenes `Skinned_L4607_Back_to_pre_web`, `Skinned_L4626_To_spider_web`, `Skinned_L4679_Trap_far_arm`.
- Per scene and athlete p∈{1,2}: `SK_L{line}_P{p}_Mesh` (1,053 vertices, 1,051 polygons, closed, 0 non-manifold edges, 4,204 tris per clip for both athletes), `SK_L{line}_P{p}_Armature` (42 deform bones). Same topology in all clips and both athletes.
- Vertex groups and bones are prefixed `SK_L{line}_P{p}_`. Bones: pelvis, spine_01-03, neck, head, clavicle/shoulder_bi/upper_arm/elbow_bi/forearm/forearm_twist/wrist_bi/hand/thumb_01/thumb_02/fingers _L/_R, hip_bi/thigh/knee_bi/shin/ankle_bi/foot/toe _L/_R. Blender storage order: left arm, left leg, right arm, right leg after spine/head (matches reference).
- Shape keys: Basis, 8 correctives `..._exp_e_Corr_0..7` (SVD basis, weights baked on every frame), sparse contact keys `..._Contact_k` (one per keyframe, hat-weighted, linear).
- Materials per mesh: slot 0 skin, 1 rashguard (P1 blue, P2 red), 2 shorts (dark, mid-thigh). Face assignment by dominant bone.
- `anchor-map.json`: `scenes[scene]["players"]["player_p"][joint]["skin_correspondence"]{vertex_indices, weights}` for 23 joints; 200 anchor vertices per athlete. Skin landmarks are weighted vertex averages compared with GrappleMap joints.

## Current measured state of h5 (MEASURED)
- Gate 16/18. Pass: 42-bone hierarchy and rest matrices, normalized ≤4 weights, all 69 frames, 644 source/bone/skin anchors, 176 close pairs, branch continuity exact, temporal continuity, edge ratios 0 violations (0.1875–3.228), volume 0.751–0.814 (not certifiable: meshes self-intersect), morph single/combined 21.8 mm, Three.js PASS, 480 Hz audit PASS (1,059 frames).
- Fail 1: self-intersection max pairs P1 483 / P2 561 vs reference baseline 505 / 522.
- Fail 2: Blender exporter skin verify rms 17.96 / max 54.92 mm (Three.js gives 13.93 / 40.96 mm for the same GLB; pre-existing discrepancy).
- Cross-athlete triangle pairs: max 514 per frame (baseline 659), 24,215 summed over 69 frames.
- Penetration (3-ray parity): 90.1 vertices inside the other athlete per frame, mean depth 10.3 mm, max 63.7 mm (keyframes reach 40–76 mm before contact morphs).
- GLB: 1,915,092 B for 3 clips (budget 2,097,152 B).
- Visual: mannequin heads, mitten hands, block feet, thick generic limbs; dark sliver triangle at a raised forearm.

## Root causes already established (MEASURED)
- Existing correctives already use up to 21.8 mm at many contact vertices; 132 vertices have no contact room.
- Overlaps of 40–76 mm come from body volume around fixed skeleton poses: the base mesh is too thick and lacks anatomical contact surfaces (forearm, inner thigh, chest, shoulder).
- Weight edits near anchor vertices move skin landmarks (an earlier attempt pushed skin max to 65 mm).

## Task
Write ONE modular Blender 5.3 Python script `scripts/v6_anatomy_rebuild.py` that builds an EXPERIMENTAL candidate `v6\exp_i\skinned-exp_i.blend` with a new, more anatomical base mesh on the unchanged 42-bone rig:

1. Anatomy (same vertex count and topology preferred; if you change topology, state it and transfer everything):
   - Athletic adult male proportions; slimmer limbs where the measured overlaps occur; defined deltoid/pectoral/latissimus, forearm taper, knee and elbow volume preservation.
   - Distinct silhouettes: P1 slightly leaner, P2 slightly heavier, both realistic.
   - Hands with a readable gripping shape (thumb separation, curled fingers) and feet with heel/arch/toe definition, within the mobile budget.
   - Rest-space edits only, bounded and smooth (report max/mean displacement per region).
2. Keep exactly: bones, rest matrices, animation, frame range, materials/slots, shared branch pose, anchor vertex indices.
3. Re-derive weights for moved vertices by nearest-surface transfer from the h5 mesh, normalize, keep ≤4 influences and all 42 groups active. Do NOT change anchor vertex weights.
4. Rebuild the correctives: re-fit per frame so posed joint landmarks and the 644 source checks stay within current gates (skin rms ≤20 mm, max ≤50 mm, pair ≤20 mm); single key and combined morph ≤21.8 mm in world space on every frame; keep ≤8 corrective keys plus sparse contact keys.
5. Re-run contact flattening (same rules as h5: inward along own normal, 0.5·depth+1 mm, smoothed, repair edges and new self-pairs).
6. Built-in self-checks before saving (fail closed, exit code 2): edge ratio 0.18–3.25 on all 69 frames, morph limits, weight invariants, branch pose identical, closed manifold, self-pairs per frame ≤ h5 for each athlete, cross pairs ≤ h5, GLB budget estimate.
7. Write `v6\exp_i\exp_i-report.json` with before/after metrics per clip/frame and region, and print one summary line.

## Gate note
The quality gate requires the base mesh to equal the original reference exactly, so this candidate will fail that gate by design. Do not edit the gate. Add a separate script `scripts/make_reference_exp_i.py` that saves a reference blend from exp_i for an owner-approved re-baseline, and state clearly that it must not be used until I approve it. Never relax any threshold.

## Rules
- Do not overwrite originals, do not move bones or athletes apart, do not hide problems with camera or materials.
- Do not invent APIs: use only Blender 5.3 Python API calls you are sure of; for shape key fcurves handle layered actions (action.layers → strips → channelbag(slot).fcurves) as well as legacy action.fcurves.
- Keep the 4 influences, Three.js compatibility and mobile WebGL2 budget.

## Output format
1. Short plan (max 10 lines) with which measured defect each step addresses.
2. Complete `v6_anatomy_rebuild.py` (runnable as `blender -b v6\exp_h\h5.blend --factory-startup -P scripts\v6_anatomy_rebuild.py -- --out v6\exp_i\skinned-exp_i.blend --report v6\exp_i\exp_i-report.json --anchor-map v6\exp_h\anchor-map.json`).
3. Complete `make_reference_exp_i.py`.
4. Exact PowerShell commands to run it and then `run_v6_checks.ps1`.
5. Table: what is MEASURED vs EXPECTED vs NOT TESTED.
