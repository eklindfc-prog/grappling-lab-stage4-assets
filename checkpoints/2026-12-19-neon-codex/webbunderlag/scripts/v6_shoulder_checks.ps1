param([string]$work,[string]$tag)
$ErrorActionPreference='Stop'
$x="$work\$tag"
$blend="$x\$tag.blend"
$target="$PWD\v6\exp_$tag"
if(Test-Path "$x/glb"){throw 'Existing GLBs'}
& ./scripts/run_v6_checks.ps1 -X $x -Blend $blend -Tag $tag *> "$x/checks.log"
Copy-Item "$x/$tag-gate.json" $target
function Invoke-ModelCheck {
 & 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe' -b --factory-startup --disable-autoexec --python-exit-code 1 $blend @args
}
Invoke-ModelCheck -P scripts/v6_surface_reference.py '--' $x $blend
if(!(Test-Path "$x/runtime-reference.json")){throw 'reference'}
& ./scripts/v6_m_opt.ps1 $work -Surface -Only $tag
Invoke-ModelCheck -P scripts/v6_surface_binary.py
Invoke-ModelCheck -P scripts/07b_quality_gate_reference_bone_order.py '--' --input-blend $blend --reference-blend "$PWD/baselines/i4-reference/i4-reference.blend" --anchor-map "$x/anchor-map.json" --source-json "$PWD/../technical-ready-v3/source-frames.json" --baseline-report "$PWD/../stage4-skinned-review/skinned-refined-labeled-exp/report.json" --glb-report "$target/optimized-binary.json" --threejs-report "$target/optimized-three.json" --report-out "$target/optimized-gate.json"
node scripts/v6_dense_contact.mjs $x
if($LASTEXITCODE){throw 'dense sampler'}
Invoke-ModelCheck -P scripts/v6_dense_contact.py '--' $x
if(!(Test-Path "$target/contact-480.json")){throw 'dense'}
