param([string]$work,[switch]$Surface,[switch]$Patches,[switch]$Shoulders)
Add-Type -AssemblyName System.Drawing
$font=[Drawing.Font]::new('Arial',15)
$tags='j10','m6','m7','m8','m9'
if($Surface){$tags='j10','m10','m11','m12','m13'}
if($Patches){$tags='j10','m14','m15','m16','m17'}
if($Shoulders){$tags='j10','m18','m19','m20','m21'}
$folder="exp_"+$tags[-1]
$frames=@{4607=3;4626=19;4679=13}
foreach($clip in 4607,4626,4679){
 foreach($kind in 'correct','mobile'){
  $w,$h=if($kind -eq 'mobile'){390,844}else{500,400}
  $canvas=[Drawing.Bitmap]::new(($w*5),($h*6+40))
  $g=[Drawing.Graphics]::FromImage($canvas)
  $g.Clear([Drawing.Color]::Black)
  $x=0
  foreach($tag in $tags){
   $label=if($tag -eq 'j10'){'reference'}else{'rejected'}
   $g.DrawString("$tag    $clip   f$($frames[$clip])    $label",$font,[Drawing.Brushes]::White,$x+12,6)
   $y=40
   foreach($v in 'both','P1','P2','head','hand','foot'){
    $im=[Drawing.Image]::FromFile("$work\$kind-$tag-$clip-$v.png")
    if($im.Width -ne $w -or $im.Height -ne $h){throw 'Dimensions'}
    $g.DrawImageUnscaled($im,$x,$y)
    $im.Dispose()
    $y+=$h
   }
   $x+=$w
  }
  $canvas.Save("$PWD\v6\$folder\$kind-$clip.png",[Drawing.Imaging.ImageFormat]::Png)
  $canvas.GetThumbnailImage(600,[int](600*$canvas.Height/$canvas.Width),$null,[IntPtr]::Zero).Save("$work\preview-$kind-$clip.png")
  $g.Dispose();$canvas.Dispose()
 }
}
$font.Dispose()
