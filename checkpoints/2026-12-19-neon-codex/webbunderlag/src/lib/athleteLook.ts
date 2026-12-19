import * as THREE from 'three';

export type AthleteId = 'P1' | 'P2';
export type AthleteMaterialSlot = 'skin' | 'rashguard' | 'shorts';

export interface ClassifiedMaterialSlot {
  athlete: AthleteId;
  slot: AthleteMaterialSlot;
  slotIndex: 0 | 1 | 2;
}

export interface AthleteLookBundle {
  materials: Record<AthleteId, Record<AthleteMaterialSlot, THREE.Material>>;
  heatmapMaterial: THREE.MeshStandardMaterial;
  microTexture: THREE.DataTexture;
  textureBytes: number;
  dispose: () => void;
}

export interface GlbObjVertexMapResult {
  map: Int32Array;
  matched: number;
  total: number;
  maxErrMm: number;
  uniqueObjIndices: number;
}

/**
 * Known material names in v6/exp_i4/glb/*.glb & v6/exp_h/glb/*.glb (and exp_g2/g/f variants):
 *   Slot 0: SK_L{clip}_P{1|2}_Mat_skin.001
 *   Slot 1: SK_L{clip}_P{1|2}_Mat_rashguard.001
 *   Slot 2: SK_L{clip}_P{1|2}_Mat_shorts.001
 */
export function classifyAthleteMaterialSlot(
  materialName: string,
  meshName: string,
  fallbackSlotIndex: number,
  parentName = '',
): ClassifiedMaterialSlot | null {
  const combined = `${materialName} ${meshName} ${parentName}`;
  let athlete: AthleteId | null = null;
  if (/(?:^|[_.\-\s])P1(?:$|[_.\-\s])/i.test(combined) || /blue/i.test(combined)) {
    athlete = 'P1';
  } else if (/(?:^|[_.\-\s])P2(?:$|[_.\-\s])/i.test(combined) || /red/i.test(combined)) {
    athlete = 'P2';
  }
  if (!athlete) return null;

  const matLower = materialName.toLowerCase();
  if (matLower.includes('skin')) {
    return { athlete, slot: 'skin', slotIndex: 0 };
  }
  if (matLower.includes('rashguard') || matLower.includes('shirt') || matLower.includes('top')) {
    return { athlete, slot: 'rashguard', slotIndex: 1 };
  }
  if (matLower.includes('shorts') || matLower.includes('pants') || matLower.includes('trunk')) {
    return { athlete, slot: 'shorts', slotIndex: 2 };
  }

  // Fallback by material slot index (0 skin, 1 rashguard, 2 shorts)
  const clamped = ((fallbackSlotIndex % 3) + 3) % 3;
  if (clamped === 0) return { athlete, slot: 'skin', slotIndex: 0 };
  if (clamped === 1) return { athlete, slot: 'rashguard', slotIndex: 1 };
  return { athlete, slot: 'shorts', slotIndex: 2 };
}

/**
 * Generates a compact 64x64 RGBA procedural fabric/skin/hair micro-detail texture (16,384 bytes RAM,
 * 0 external network bytes — well below the 60 KB texture budget):
 *   R: fine 2-way athletic lycra knit weave height (rashguard roughness + micro-normal)
 *   G: matte ripstop / twill cross-grain height (grappling shorts roughness + micro-normal)
 *   B: subtle organic dermis / skin grain (skin roughness + low-poly facet softening)
 *   A: matte cropped hair fiber grain (scalp / fade zone on head)
 */
export function createMicroDetailTexture(size = 64): {
  texture: THREE.DataTexture;
  bytes: number;
} {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const u = (x / size) * Math.PI * 2;
      const v = (y / size) * Math.PI * 2;

      // R: Fine 2-way athletic lycra knit weave (smooth periodic, mipmap-safe)
      const knit =
        0.5 +
        0.18 * Math.sin(u * 8) * Math.cos(v * 8) +
        0.10 * Math.sin((u + v) * 4) +
        0.06 * Math.cos((u - v) * 6);

      // G: Matte grappling shorts ripstop cross-hatch (clean soft grid)
      const gridX = Math.pow(0.5 + 0.5 * Math.cos(u * 6), 8);
      const gridY = Math.pow(0.5 + 0.5 * Math.cos(v * 6), 8);
      const ripstop =
        0.44 +
        0.24 * Math.max(gridX, gridY) +
        0.08 * Math.sin(u * 8 + v * 8);

      // B: Soft, low-frequency organic dermis roughness variation (zero harsh pixel noise)
      const skinGrain =
        0.5 +
        0.12 * Math.sin(u * 3 + 0.7) * Math.cos(v * 3 - 0.4) +
        0.08 * Math.sin(u * 5 - v * 4 + 1.3);

      // A: Soft directional cropped-hair sheen modulation
      const hairFiber =
        0.5 +
        0.14 * Math.sin(u * 8 + 0.4 * Math.sin(v * 3)) +
        0.08 * Math.cos(v * 6 - u * 3 + 0.9);

      data[idx] = Math.round(Math.max(0, Math.min(1, knit)) * 255);
      data[idx + 1] = Math.round(Math.max(0, Math.min(1, ripstop)) * 255);
      data[idx + 2] = Math.round(Math.max(0, Math.min(1, skinGrain)) * 255);
      data[idx + 3] = Math.round(Math.max(0, Math.min(1, hairFiber)) * 255);
    }
  }

  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.anisotropy = 4;
  texture.needsUpdate = true;

  return { texture, bytes: data.byteLength };
}

/**
 * Shared GLSL snippet for UV-free derivative fabric micro-normal relief (WebGL2 dFdx/dFdy).
 * Normalizes the surface gradient by det and clamps tilt so 2x2 quad derivatives never alias.
 */
const GLSL_MICRO_BUMP_HELPER = `
vec3 applyMicroBump(vec3 baseNormal, vec3 viewPos, float heightSample, float strength) {
  vec3 dPosX = dFdx(viewPos);
  vec3 dPosY = dFdy(viewPos);
  float dHdx = dFdx(heightSample);
  float dHdy = dFdy(heightSample);
  vec3 r1 = cross(dPosY, baseNormal);
  vec3 r2 = cross(baseNormal, dPosX);
  float det = dot(dPosX, r1);
  if (abs(det) < 1e-7) return baseNormal;
  vec3 surfGrad = (dHdx * r1 + dHdy * r2) / det;
  float gradLen = length(surfGrad);
  if (gradLen > 8.0) surfGrad *= (8.0 / gradLen);
  return normalize(baseNormal - strength * surfGrad);
}
`;

/**
 * Injects bind-pose anatomical skin realism (no TEXCOORD_0 required) into a skin
 * MeshPhysicalMaterial:
 * - Cropped athletic buzzcut/hairline + subtle brow/jaw contour on head (y in 1.62..1.84 m)
 *   to eliminate the bald mannequin-egg read from every grappling angle.
 * - Subtle vascular warmth on hands/knuckles, knees, elbows, and feet/ankles.
 * - Gentle micro-roughness & UV-free derivative micro-normal softening.
 * Single draw call, zero extra render passes.
 */
function configureSkinShader(
  mat: THREE.MeshPhysicalMaterial,
  microTexture: THREE.DataTexture,
  hairColor: THREE.Color,
  warmJointTint: THREE.Color,
  creaseShadowTint: THREE.Color,
  headBaseY: number,
  cacheKey: string,
): void {
  mat.customProgramCacheKey = () => cacheKey;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uMicroTex = { value: microTexture };
    shader.uniforms.uHairColor = { value: hairColor };
    shader.uniforms.uWarmJointTint = { value: warmJointTint };
    shader.uniforms.uCreaseShadowTint = { value: creaseShadowTint };
    shader.uniforms.uHeadBaseY = { value: headBaseY };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vBindPos;
varying vec3 vBindNorm;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vBindPos = position;
vBindNorm = normalize(normal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform sampler2D uMicroTex;
uniform vec3 uHairColor;
uniform vec3 uWarmJointTint;
uniform vec3 uCreaseShadowTint;
uniform float uHeadBaseY;
varying vec3 vBindPos;
varying vec3 vBindNorm;`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
vec3 skinTriW = abs(vBindNorm);
skinTriW = skinTriW / max(skinTriW.x + skinTriW.y + skinTriW.z, 0.0001);
float skinGrain = (
  texture2D(uMicroTex, vBindPos.xy * 7.0).b * skinTriW.z +
  texture2D(uMicroTex, vBindPos.zy * 7.0).b * skinTriW.x +
  texture2D(uMicroTex, vBindPos.xz * 7.0).b * skinTriW.y
);
float hairGrain = (
  texture2D(uMicroTex, vBindPos.xy * 11.0).a * skinTriW.z +
  texture2D(uMicroTex, vBindPos.zy * 11.0).a * skinTriW.x +
  texture2D(uMicroTex, vBindPos.xz * 11.0).a * skinTriW.y
);

// Subtle natural skin pigmentation variation (smooth, zero stipple)
diffuseColor.rgb *= (0.97 + 0.06 * skinGrain);

// Anatomical joint warmth: hands/wrists (|x| > 0.50), knees (y ~ 0.47..0.56), feet/ankles (y < 0.09)
float ax = abs(vBindPos.x);
float handWarm = smoothstep(0.49, 0.60, ax);
float kneeWarm = (smoothstep(0.44, 0.49, vBindPos.y) - smoothstep(0.54, 0.59, vBindPos.y))
  * smoothstep(0.02, 0.06, vBindPos.z);
float footWarm = 1.0 - smoothstep(0.04, 0.11, vBindPos.y);
float elbowWarm = (smoothstep(0.34, 0.39, ax) - smoothstep(0.43, 0.48, ax))
  * smoothstep(1.22, 1.29, vBindPos.y);
float jointMask = clamp(handWarm * 0.55 + kneeWarm * 0.40 + footWarm * 0.45 + elbowWarm * 0.35, 0.0, 0.65);
diffuseColor.rgb = mix(diffuseColor.rgb, uWarmJointTint, jointMask * 0.30);

// Subtle under-chin and neck-collar cavity grounding
float neckBaseShadow = (1.0 - smoothstep(uHeadBaseY - 0.055, uHeadBaseY + 0.015, vBindPos.y))
  * smoothstep(uHeadBaseY - 0.12, uHeadBaseY - 0.06, vBindPos.y)
  * (1.0 - smoothstep(0.08, 0.14, ax));
float underJawShadow = smoothstep(uHeadBaseY - 0.01, uHeadBaseY + 0.03, vBindPos.y)
  * (1.0 - smoothstep(uHeadBaseY + 0.05, uHeadBaseY + 0.085, vBindPos.y))
  * smoothstep(-0.02, 0.05, vBindPos.z)
  * smoothstep(0.15, -0.45, vBindNorm.y);
diffuseColor.rgb = mix(diffuseColor.rgb, uCreaseShadowTint, clamp(neckBaseShadow * 0.24 + underJawShadow * 0.30, 0.0, 0.38));

// Cropped athletic buzzcut with smooth barber skin-fade at nape & temples
float headMask = smoothstep(uHeadBaseY - 0.005, uHeadBaseY + 0.02, vBindPos.y)
  * (1.0 - smoothstep(0.085, 0.115, ax));
float hairlineY = uHeadBaseY + 0.128 + 0.056 * smoothstep(-0.01, 0.085, vBindPos.z)
  - 0.052 * smoothstep(0.00, 0.085, -vBindPos.z);
float hairCrown = smoothstep(hairlineY - 0.006, hairlineY + 0.022, vBindPos.y) * headMask;
// Smooth 3 cm skin-fade transition along temples and nape
float hairFade = smoothstep(hairlineY - 0.038, hairlineY + 0.004, vBindPos.y)
  * headMask * (1.0 - smoothstep(0.035, 0.082, vBindPos.z));
float hairMix = clamp(max(hairCrown * 0.94, hairFade * 0.58), 0.0, 0.95);
vec3 texturedHair = uHairColor * (0.90 + 0.18 * hairGrain);
diffuseColor.rgb = mix(diffuseColor.rgb, texturedHair, hairMix);`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
vec3 skinR_W = abs(vBindNorm);
skinR_W = skinR_W / max(skinR_W.x + skinR_W.y + skinR_W.z, 0.0001);
float skinMicroR = (
  texture2D(uMicroTex, vBindPos.xy * 7.0).b * skinR_W.z +
  texture2D(uMicroTex, vBindPos.zy * 7.0).b * skinR_W.x +
  texture2D(uMicroTex, vBindPos.xz * 7.0).b * skinR_W.y
);
float headRMask = smoothstep(uHeadBaseY - 0.005, uHeadBaseY + 0.02, vBindPos.y)
  * (1.0 - smoothstep(0.085, 0.115, abs(vBindPos.x)));
float hairLineR = uHeadBaseY + 0.128 + 0.056 * smoothstep(-0.01, 0.085, vBindPos.z)
  - 0.052 * smoothstep(0.00, 0.085, -vBindPos.z);
float hairRZone = smoothstep(hairLineR - 0.020, hairLineR + 0.018, vBindPos.y) * headRMask;
// Silky athletic skin (~0.44-0.56), matte cropped hair (~0.84)
roughnessFactor = clamp(roughnessFactor + (skinMicroR - 0.5) * 0.08, 0.42, 0.58);
roughnessFactor = mix(roughnessFactor, 0.84, hairRZone * 0.90);`,
      );
  };
}

/**
 * Injects bind-pose coordinate shading (no TEXCOORD_0 required) into a rashguard
 * MeshPhysicalMaterial:
 * - Competition raglan shoulder/sleeve color-blocking + crisp chest stripe & accent piping
 * - Sharp bind-pose collar ring, sleeve cuff trim, lower hem band, and flatlock seam lines
 * - Triplanar micro-knit roughness variation + UV-free derivative fabric micro-normal relief
 * Single draw call, zero extra render passes.
 */
function configureRashguardShader(
  mat: THREE.MeshPhysicalMaterial,
  microTexture: THREE.DataTexture,
  stripeColor: THREE.Color,
  accentColor: THREE.Color,
  panelDarkColor: THREE.Color,
  sleevePanelColor: THREE.Color,
  cacheKey: string,
): void {
  mat.customProgramCacheKey = () => cacheKey;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uMicroTex = { value: microTexture };
    shader.uniforms.uStripeColor = { value: stripeColor };
    shader.uniforms.uAccentColor = { value: accentColor };
    shader.uniforms.uPanelDark = { value: panelDarkColor };
    shader.uniforms.uSleevePanel = { value: sleevePanelColor };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vBindPos;
varying vec3 vBindNorm;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vBindPos = position;
vBindNorm = normalize(normal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform sampler2D uMicroTex;
uniform vec3 uStripeColor;
uniform vec3 uAccentColor;
uniform vec3 uPanelDark;
uniform vec3 uSleevePanel;
varying vec3 vBindPos;
varying vec3 vBindNorm;
${GLSL_MICRO_BUMP_HELPER}`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
// Bind-pose coordinates (glTF Y-up metres): torso y=1.05..1.55, |x|<0.20, sleeves |x|>0.20
float ax = abs(vBindPos.x);
float torsoMask = 1.0 - smoothstep(0.165, 0.215, ax);

// Athletic raglan shoulder/sleeve panel (darker contrast sleeves & deltoid cap)
float raglanDiag = (ax - 0.105) * 1.15 + (vBindPos.y - 1.44) * 0.72;
float sleevePanelMask = smoothstep(0.065, 0.088, raglanDiag) * smoothstep(1.20, 1.28, vBindPos.y);
// Crisp flatlock raglan seam line along shoulder diagonal
float raglanSeam = (smoothstep(0.056, 0.064, raglanDiag) - smoothstep(0.068, 0.076, raglanDiag))
  * smoothstep(1.28, 1.34, vBindPos.y) * (1.0 - smoothstep(1.53, 1.56, vBindPos.y));

// Competition chest band + crisp double accent piping (reads clearly at 390x844)
float chestBand = (smoothstep(1.365, 1.375, vBindPos.y) - smoothstep(1.418, 1.428, vBindPos.y)) * torsoMask;
float chestPiping = (
  (smoothstep(1.353, 1.359, vBindPos.y) - smoothstep(1.361, 1.367, vBindPos.y)) +
  (smoothstep(1.426, 1.432, vBindPos.y) - smoothstep(1.434, 1.440, vBindPos.y))
) * torsoMask;

// Contrasting athletic sleeve stripes + clean sleeve cuff band
float sleeveMask = smoothstep(0.205, 0.245, ax) * smoothstep(1.22, 1.28, vBindPos.y);
float sleeveBand = (smoothstep(0.305, 0.315, ax) - smoothstep(0.336, 0.346, ax)) * sleeveMask;
float sleeveCuff = smoothstep(0.365, 0.382, ax) * sleeveMask;

// Darker compression side-rib panels + vertical flatlock seam
float sidePanel = smoothstep(0.115, 0.145, ax) * (1.0 - smoothstep(0.185, 0.225, ax))
  * (1.0 - smoothstep(1.35, 1.40, vBindPos.y))
  * (1.0 - smoothstep(0.060, 0.105, abs(vBindPos.z)));
float sideSeam = (smoothstep(0.112, 0.118, ax) - smoothstep(0.120, 0.126, ax))
  * (1.0 - smoothstep(1.36, 1.40, vBindPos.y)) * torsoMask;

// Collar trim ring + lower waist hem band
float collarTrim = smoothstep(1.525, 1.545, vBindPos.y) * (1.0 - smoothstep(0.088, 0.128, ax));
float lowerHem = (1.0 - smoothstep(1.072, 1.095, vBindPos.y)) * torsoMask;

// Subtle athletic torso cavity shading under armpits & lower back to emphasize form
float armpitAo = smoothstep(0.12, 0.19, ax) * (1.0 - smoothstep(0.24, 0.30, ax))
  * (smoothstep(1.30, 1.36, vBindPos.y) - smoothstep(1.42, 1.47, vBindPos.y));

diffuseColor.rgb = mix(diffuseColor.rgb, uSleevePanel, sleevePanelMask * 0.72);
diffuseColor.rgb = mix(diffuseColor.rgb, uPanelDark, clamp(sidePanel * 0.56 + sleeveCuff * 0.65 + lowerHem * 0.60, 0.0, 0.72));
diffuseColor.rgb = mix(diffuseColor.rgb, uStripeColor, clamp(chestBand + sleeveBand, 0.0, 1.0) * 0.94);
diffuseColor.rgb = mix(diffuseColor.rgb, uAccentColor, clamp(chestPiping + collarTrim * 0.72 + raglanSeam * 0.55 + sideSeam * 0.45, 0.0, 1.0) * 0.88);
diffuseColor.rgb *= (1.0 - armpitAo * 0.18);`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
// Triplanar bind-pose micro-knit roughness variation (no UV attribute needed)
vec3 triW = abs(vBindNorm);
triW = triW / max(triW.x + triW.y + triW.z, 0.0001);
float knitXY = texture2D(uMicroTex, vBindPos.xy * 20.0).r;
float knitZY = texture2D(uMicroTex, vBindPos.zy * 20.0).r;
float knitXZ = texture2D(uMicroTex, vBindPos.xz * 20.0).r;
float knitVal = knitXY * triW.z + knitZY * triW.x + knitXZ * triW.y;
roughnessFactor = clamp(roughnessFactor + (knitVal - 0.5) * 0.18, 0.42, 0.82);`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
vec3 rgN_W = abs(vBindNorm);
rgN_W = rgN_W / max(rgN_W.x + rgN_W.y + rgN_W.z, 0.0001);
float rgH = (
  texture2D(uMicroTex, vBindPos.xy * 14.0).r * rgN_W.z +
  texture2D(uMicroTex, vBindPos.zy * 14.0).r * rgN_W.x +
  texture2D(uMicroTex, vBindPos.xz * 14.0).r * rgN_W.y
);
normal = applyMicroBump(normal, vViewPosition, rgH, 0.014);`,
      );
  };
}

/**
 * Injects bind-pose ripstop micro-normal/roughness, team waistband, outer-thigh stripe,
 * and lower hem trim into grappling shorts.
 */
function configureShortsShader(
  mat: THREE.MeshStandardMaterial,
  microTexture: THREE.DataTexture,
  waistPipingColor: THREE.Color,
  sideStripeColor: THREE.Color,
  cacheKey: string,
): void {
  mat.customProgramCacheKey = () => cacheKey;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uMicroTex = { value: microTexture };
    shader.uniforms.uWaistPiping = { value: waistPipingColor };
    shader.uniforms.uSideStripe = { value: sideStripeColor };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vBindPos;
varying vec3 vBindNorm;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
vBindPos = position;
vBindNorm = normalize(normal);`,
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
uniform sampler2D uMicroTex;
uniform vec3 uWaistPiping;
uniform vec3 uSideStripe;
varying vec3 vBindPos;
varying vec3 vBindNorm;
${GLSL_MICRO_BUMP_HELPER}`,
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
float ax = abs(vBindPos.x);
// Elastic grappling waistband + team accent piping near y ~ 1.01..1.06 m
float waistBand = smoothstep(0.995, 1.010, vBindPos.y);
float waistTrim = smoothstep(1.022, 1.030, vBindPos.y) - smoothstep(1.046, 1.054, vBindPos.y);

// Outer-thigh team side stripe (helps distinguish hips/legs in entangled guard positions)
float outerSide = smoothstep(0.142, 0.165, ax)
  * (1.0 - smoothstep(0.022, 0.042, abs(vBindPos.z)))
  * (1.0 - smoothstep(0.975, 0.995, vBindPos.y))
  * smoothstep(0.60, 0.63, vBindPos.y);

// Subtle darker inner-thigh flex panel & hem binding
float innerFlex = (1.0 - smoothstep(0.055, 0.088, ax)) * (1.0 - smoothstep(0.86, 0.92, vBindPos.y));
float shortsHem = 1.0 - smoothstep(0.61, 0.635, vBindPos.y);

diffuseColor.rgb *= (1.0 - waistBand * 0.18 - innerFlex * 0.14 - shortsHem * 0.15);
diffuseColor.rgb = mix(diffuseColor.rgb, uSideStripe, clamp(outerSide, 0.0, 1.0) * 0.78);
diffuseColor.rgb = mix(diffuseColor.rgb, uWaistPiping, clamp(waistTrim, 0.0, 1.0) * 0.82);`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
vec3 triW = abs(vBindNorm);
triW = triW / max(triW.x + triW.y + triW.z, 0.0001);
float ripXY = texture2D(uMicroTex, vBindPos.xy * 16.0).g;
float ripZY = texture2D(uMicroTex, vBindPos.zy * 16.0).g;
float ripVal = ripXY * triW.z + ripZY * triW.x + 0.5 * triW.y;
roughnessFactor = clamp(roughnessFactor + (ripVal - 0.5) * 0.14, 0.74, 0.96);`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
vec3 shN_W = abs(vBindNorm);
shN_W = shN_W / max(shN_W.x + shN_W.y + shN_W.z, 0.0001);
float shH = (
  texture2D(uMicroTex, vBindPos.xy * 12.0).g * shN_W.z +
  texture2D(uMicroTex, vBindPos.zy * 12.0).g * shN_W.x +
  0.5 * shN_W.y
);
normal = applyMicroBump(normal, vViewPosition, shH, 0.018);`,
      );
  };
}

/**
 * Creates the shared Three.js r187 Athlete Look v2 material set (1 material per athlete & slot:
 * 6 materials total, 1 draw call per primitive, zero extra render passes, 16 KB procedural texture).
 */
export function createAthleteLookBundle(): AthleteLookBundle {
  const { texture: microTexture, bytes: textureBytes } = createMicroDetailTexture(64);

  // Slot 0: Skin — MeshPhysicalMaterial, smooth calibrated roughness ~0.46-0.50, warm subsurface
  // approximation via sheen + subtle emissive (zero transmission passes on mobile WebGL2),
  // plus bind-pose hair cap & anatomical joint warmth.
  const p1Skin = new THREE.MeshPhysicalMaterial({
    name: 'AthleteLook_P1_Skin',
    color: new THREE.Color(0xb87e5f),
    roughness: 0.48,
    metalness: 0.0,
    sheen: 0.24,
    sheenRoughness: 0.65,
    sheenColor: new THREE.Color(0xd68462),
    emissive: new THREE.Color(0x280c06),
    emissiveIntensity: 0.055,
    envMapIntensity: 0.24,
  });
  configureSkinShader(
    p1Skin,
    microTexture,
    new THREE.Color(0x261b15),
    new THREE.Color(0xa66048),
    new THREE.Color(0x633a29),
    1.629,
    'athlete-skin-p1-v2-r187',
  );

  const p2Skin = new THREE.MeshPhysicalMaterial({
    name: 'AthleteLook_P2_Skin',
    color: new THREE.Color(0x9e6649),
    roughness: 0.46,
    metalness: 0.0,
    sheen: 0.26,
    sheenRoughness: 0.64,
    sheenColor: new THREE.Color(0xc47250),
    emissive: new THREE.Color(0x280c06),
    emissiveIntensity: 0.06,
    envMapIntensity: 0.24,
  });
  configureSkinShader(
    p2Skin,
    microTexture,
    new THREE.Color(0x181312),
    new THREE.Color(0x8d4e38),
    new THREE.Color(0x522e20),
    1.618,
    'athlete-skin-p2-v2-r187',
  );

  // Slot 1: Rashguard — MeshPhysicalMaterial with fabric sheen, raglan sleeves, team stripe,
  // flatlock seams, and subtle triplanar lycra micro-normal + roughness variation
  const p1Rashguard = new THREE.MeshPhysicalMaterial({
    name: 'AthleteLook_P1_Rashguard',
    color: new THREE.Color(0x1649ad),
    roughness: 0.60,
    metalness: 0.0,
    sheen: 0.42,
    sheenRoughness: 0.56,
    sheenColor: new THREE.Color(0x7cc4ff),
    envMapIntensity: 0.26,
  });
  configureRashguardShader(
    p1Rashguard,
    microTexture,
    new THREE.Color(0xedf4ff),
    new THREE.Color(0x60a5fa),
    new THREE.Color(0x0a1c42),
    new THREE.Color(0x0f2d6e),
    'athlete-rashguard-p1-v2-r187',
  );

  const p2Rashguard = new THREE.MeshPhysicalMaterial({
    name: 'AthleteLook_P2_Rashguard',
    color: new THREE.Color(0xa61b28),
    roughness: 0.60,
    metalness: 0.0,
    sheen: 0.42,
    sheenRoughness: 0.56,
    sheenColor: new THREE.Color(0xff8c91),
    envMapIntensity: 0.26,
  });
  configureRashguardShader(
    p2Rashguard,
    microTexture,
    new THREE.Color(0xf8f4f2),
    new THREE.Color(0xf87171),
    new THREE.Color(0x3f0a11),
    new THREE.Color(0x69111b),
    'athlete-rashguard-p2-v2-r187',
  );

  // Slot 2: Shorts — dark matte MeshStandardMaterial with ripstop micro-normal, waistband piping,
  // and team outer-thigh stripe for crisp hip/leg legibility
  const p1Shorts = new THREE.MeshStandardMaterial({
    name: 'AthleteLook_P1_Shorts',
    color: new THREE.Color(0x181f2b),
    roughness: 0.85,
    metalness: 0.0,
    envMapIntensity: 0.22,
  });
  configureShortsShader(
    p1Shorts,
    microTexture,
    new THREE.Color(0x3b82f6),
    new THREE.Color(0x2563eb),
    'athlete-shorts-p1-v2-r187',
  );

  const p2Shorts = new THREE.MeshStandardMaterial({
    name: 'AthleteLook_P2_Shorts',
    color: new THREE.Color(0x20191e),
    roughness: 0.85,
    metalness: 0.0,
    envMapIntensity: 0.22,
  });
  configureShortsShader(
    p2Shorts,
    microTexture,
    new THREE.Color(0xef4444),
    new THREE.Color(0xdc2626),
    'athlete-shorts-p2-v2-r187',
  );

  // Penetration heatmap material (vertexColors: true, neutral matte so depth colors stay readable)
  const heatmapMaterial = new THREE.MeshStandardMaterial({
    name: 'AthleteLook_PenetrationHeatmap',
    color: new THREE.Color(0xffffff),
    vertexColors: true,
    roughness: 0.68,
    metalness: 0.0,
    envMapIntensity: 0.24,
  });

  const allMaterials: THREE.Material[] = [
    p1Skin,
    p2Skin,
    p1Rashguard,
    p2Rashguard,
    p1Shorts,
    p2Shorts,
    heatmapMaterial,
  ];

  return {
    materials: {
      P1: { skin: p1Skin, rashguard: p1Rashguard, shorts: p1Shorts },
      P2: { skin: p2Skin, rashguard: p2Rashguard, shorts: p2Shorts },
    },
    heatmapMaterial,
    microTexture,
    textureBytes,
    dispose: () => {
      for (const m of allMaterials) {
        m.dispose();
      }
      microTexture.dispose();
    },
  };
}

/**
 * Converts a Blender world-space rest offset in millimetres (Z-up) to glTF local metres (Y-up).
 */
export function blenderOffsetMmToGltfM(
  offsetMm: readonly [number, number, number],
): [number, number, number] {
  return [offsetMm[0] / 1000, offsetMm[2] / 1000, -offsetMm[1] / 1000];
}

/**
 * Maps each GLB primitive vertex (1,129 total across 3 material primitives per athlete) to its
 * exact playground-pack OBJ vertex index (0..1052) by rest-pose coordinate matching.
 */
export function mapGlbVerticesToObj(
  glbPositions: ArrayLike<number>,
  objGltfCoords: ReadonlyArray<readonly [number, number, number]>,
  maxDistM = 0.006,
): GlbObjVertexMapResult {
  const total = Math.floor(glbPositions.length / 3);
  const map = new Int32Array(total).fill(-1);
  if (total === 0 || objGltfCoords.length === 0) {
    return { map, matched: 0, total, maxErrMm: 0, uniqueObjIndices: 0 };
  }

  const maxDistSq = maxDistM * maxDistM;
  let matched = 0;
  let maxErrSq = 0;
  const seen = new Set<number>();

  for (let i = 0; i < total; i++) {
    const gx = glbPositions[i * 3];
    const gy = glbPositions[i * 3 + 1];
    const gz = glbPositions[i * 3 + 2];

    let bestIdx = -1;
    let bestD2 = maxDistSq;
    for (let j = 0; j < objGltfCoords.length; j++) {
      const oc = objGltfCoords[j];
      const dx = gx - oc[0];
      const dy = gy - oc[1];
      const dz = gz - oc[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= bestD2) {
        bestD2 = d2;
        bestIdx = j;
      }
    }

    if (bestIdx !== -1) {
      map[i] = bestIdx;
      matched += 1;
      seen.add(bestIdx);
      if (bestD2 > maxErrSq) maxErrSq = bestD2;
    }
  }

  return {
    map,
    matched,
    total,
    maxErrMm: Math.sqrt(maxErrSq) * 1000,
    uniqueObjIndices: seen.size,
  };
}

/**
 * Builds rest-pose preview positions by adding mapped offsets.json displacements (converted to glTF
 * metres) to the original GLB base position buffer.
 */
export function buildOffsetPreviewPositions(
  basePositions: Float32Array,
  objMap: Int32Array,
  offsetsMm: Record<string, [number, number, number]>,
): Float32Array {
  const out = new Float32Array(basePositions);
  const count = objMap.length;
  for (let i = 0; i < count; i++) {
    const objIdx = objMap[i];
    if (objIdx < 0) continue;
    const off = offsetsMm[String(objIdx)];
    if (!off) continue;
    const [dx, dy, dz] = blenderOffsetMmToGltfM(off);
    out[i * 3] += dx;
    out[i * 3 + 1] += dy;
    out[i * 3 + 2] += dz;
  }
  return out;
}

function srgbChannelToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/**
 * Maps penetration depth (pen_max_mm) to linear RGB vertex color:
 *   0 mm      -> neutral light slate (#808c9e)
 *   0..11 mm  -> warm amber (#f5b841 -> #f97316)
 *   11..22 mm -> orange-red -> saturated red (#ef232a)
 *   >= 22 mm  -> saturated red (#ef232a)
 */
export function penMmToHeatmapRgb(penMm: number): [number, number, number] {
  if (!Number.isFinite(penMm) || penMm <= 0.05) {
    return [
      srgbChannelToLinear(0.50),
      srgbChannelToLinear(0.55),
      srgbChannelToLinear(0.62),
    ];
  }

  const t = Math.max(0, Math.min(1, penMm / 22));
  let sr: number;
  let sg: number;
  let sb: number;

  if (t < 0.5) {
    const u = t / 0.5;
    // Soft pale yellow (#f7e47d) -> vivid amber-orange (#f97316)
    sr = 0.96 + (0.98 - 0.96) * u;
    sg = 0.88 + (0.48 - 0.88) * u;
    sb = 0.45 + (0.12 - 0.45) * u;
  } else {
    const u = (t - 0.5) / 0.5;
    // Vivid amber-orange (#f97316) -> saturated red (#ef232a)
    sr = 0.98 + (0.94 - 0.98) * u;
    sg = 0.48 + (0.14 - 0.48) * u;
    sb = 0.12 + (0.16 - 0.12) * u;
  }

  return [
    srgbChannelToLinear(sr),
    srgbChannelToLinear(sg),
    srgbChannelToLinear(sb),
  ];
}

/**
 * Builds an RGB Float32Array vertex-color buffer for a GLB primitive using its GLB->OBJ vertex map
 * and the athlete's pen_max_mm array from P1/P2_vertices.json.
 */
export function buildPenetrationColorArray(
  objMap: Int32Array,
  penMaxMm: ReadonlyArray<number>,
): Float32Array {
  const colors = new Float32Array(objMap.length * 3);
  for (let i = 0; i < objMap.length; i++) {
    const objIdx = objMap[i];
    const pen = objIdx >= 0 && objIdx < penMaxMm.length ? penMaxMm[objIdx] : 0;
    const [r, g, b] = penMmToHeatmapRgb(pen);
    colors[i * 3] = r;
    colors[i * 3 + 1] = g;
    colors[i * 3 + 2] = b;
  }
  return colors;
}
