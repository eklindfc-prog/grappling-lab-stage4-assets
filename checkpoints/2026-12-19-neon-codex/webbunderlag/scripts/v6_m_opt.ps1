param([string]$work,[switch]$Surface,[ValidatePattern("^m(1[4-9]|2[01])$")][string]$Only)
$ErrorActionPreference='Stop'
$rev=(Resolve-Path ../stage4-skinned-review).Path
$src=(Resolve-Path ../technical-ready-v3/source-frames.json).Path
$tags=if($Surface){'m10','m11','m12','m13'}else{'m6','m7','m8','m9'}
if($Only){if(!$Surface){throw "Use -Surface"};$tags=@($Only)}
foreach($tag in $tags){
 $x="$work\$tag"
 $target="v6/exp_$tag"
 $opt="$x/opt"
 New-Item -ItemType Directory "$opt/glb" | Out-Null
 Copy-Item "$x/runtime-reference.json" $opt
 if($Surface -or $tag -eq 'm6'){
    node "$rev/stage4_runtime_native_480hz_volume_audit.mjs" $x
 }
 Copy-Item "$x/glb/*.json" $target
 foreach($file in Get-ChildItem "$x/glb/*.glb"){
   python scripts/glb_optimize.py $file.FullName "$opt/glb/$($file.Name)" "$target/$($file.BaseName)-opt.json" | Select-String 'Bytes:|SELF-TEST'
   if($LASTEXITCODE){throw 'optimizer failed'}
 }
 node "$rev/stage4_validate_threejs_skinned_v2.mjs" --source-json $src --glb-dir "$opt/glb" --anchor-map "$x/anchor-map.json" --report-out "$target/optimized-three.json" | Select-Object -Last 2
 "$tag optimized Three.js exit $LASTEXITCODE"
 node "$rev/stage4_runtime_native_480hz_volume_audit.mjs" $opt
 Copy-Item "$opt/glb/runtime-native-480hz-volume-audit.json" "$target/optimized-480.json"
}
