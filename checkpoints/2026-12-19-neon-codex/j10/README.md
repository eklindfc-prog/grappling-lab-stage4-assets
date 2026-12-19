# j10 • review candidate from j9

MEASURED in Blender 5.3.1 using run_v6_checks.ps1 against the unchanged i4 reference and v6_contact_morphs.py --measure. All rows passed 18/18 and the 480 Hz audit with 1,059 samples and zero violations. Skin RMS/max 13.93/40.96 mm. GLB budget 2,097,152 B. Contact cross pairs use evaluated triangles. The gate uses rest triangulation.

| Candidate | Inside/frame | Depth max/mean mm | Cross max/sum | Gate cross | Self P1/P2 | GLB bytes | Fold degrees 4607 f3 / 4626 f19 / 4626 f2 |
|---|---:|---:|---:|---:|---:|---:|---|
|j4|66.9|51.36/8.10|462/19841|471|488/514|1905836|146.89/179.80/112.54|
|j5|67.1|51.36/8.14|462/19893|471|489/514|1905836|116.45/83.57/112.54|
|j6 rejected|67.1|51.36/8.14|462/19900|471|489/514|1905836|116.45/83.57/112.54|
|j7|67.1|51.36/8.14|462/19893|471|489/507|1906112|116.45/83.57/112.54|
|j8|67.1|51.36/8.14|462/19893|471|489/503|1906112|116.45/83.57/112.54|
|j9|60.6|46.75/7.08|447/19029|451|491/503|1966724|116.45/83.57/112.54|
|j10|60.6|44.18/7.07|447/19021|451|491/503|1969756|116.45/83.57/112.54|

MEASURED fixed j4 triangle pairs. The new evaluated diagonal at 4607 f3 measures 24.59°. The sheet shows both athletes and P1 alone for inspection. Sharp neighboring folds, self-overlap, clipping and mannequin anatomy remain. No volume certification. j6 had no P2 peak improvement and was discarded. j7 was an intermediate checkpoint. j8 resumed from j5.

COMPUTED local corrective changes in pulses.json. Existing channels apply small bounded displacements near the torso, pelvis and scalp contact sites. No skeleton or animation changes. EXPECTED scalp displacement cap 1.95 mm in local morph space. No claim of physiological realism.

Rebuild chain from local j4 using j5, j8, j9 then j10 fit.py scripts. Each receives its fresh absolute output folder after -- with a copy of the anchor map. Run the exp_j1/check.ps1 wrapper from repo root with the tag in a fresh workspace without prior exports. Use exp_j5/views.py and fixed.py with tag then absolute output directory. The exported GLBs are included.
