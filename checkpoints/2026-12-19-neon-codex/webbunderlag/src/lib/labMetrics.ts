import type {
  ClipId,
  ContactReportRaw,
  ContactSummary,
  FrameContactEntry,
  GateReportRaw,
  VertexAthleteSummary,
  VertexRegionHotspot,
} from './types';

export interface GateBreakdown {
  passed: number;
  failed: number;
  total: number;
  items: Array<{
    key: string;
    label: string;
    passed: boolean;
  }>;
}

export interface ContactDeltaSummary {
  meanVertsDelta: number;
  meanVertsPct: number;
  maxDepthDeltaMm: number;
  maxDepthPct: number;
  meanDepthDeltaMm: number;
  sumTriPairsDelta: number;
  sumTriPairsPct: number;
}

export interface RawVertexRecord {
  i: number;
  w: Array<[string, number]>;
  anchor: boolean;
  corr_max_mm: number;
  headroom_mm: number;
  pen_max_mm: number;
  pen_at: string | null;
  material: string;
}

const GATE_LABELS: Record<string, string> = {
  original_geometry_and_vertices_exact: 'Original geometry & vertices exact',
  all_42_bones_and_hierarchy_exact: '42-bone hierarchy & rest matrices exact',
  weights_normalized_max_4_and_42_active: 'Weights normalized (≤ 4 influences, 42 active)',
  morph_combined_rest_delta_le_22mm: 'Combined morph rest delta ≤ 22 mm',
  all_69_frames_30fps_evaluated: 'All 69 frames evaluated at 30 fps',
  source_positions_3174: 'Source positions match GrappleMap (3,174)',
  edge_ratios_0_18_to_3_25_zero_viol: 'Edge ratios within 0.18–3.25 (0 violations)',
  volume_ratios_0_70_to_1_35_zero_viol: 'Volume ratios within 0.70–1.35',
  nonfinite_vertices_zero: 'Zero non-finite vertices',
  skeletal_bone_anchors_644: 'Skeletal bone anchors (644 checkpoints)',
  deformed_skin_landmarks_644: 'Deformed skin landmarks (644 checkpoints)',
  close_pairs_176_bone_and_skin: 'Close-contact pairs (176 bone & skin)',
  branch_continuity_exact: 'Shared branch pose continuity exact',
  temporal_continuity_and_no_antipodal_flips: 'Temporal continuity & no antipodal flips',
  no_new_self_or_cross_intersections: 'No new self or cross-athlete intersections',
  mobile_triangles_le_8000: 'Mobile triangle budget (≤ 8,000 tris/clip)',
  glb_export_mandatory_pass: 'Blender GLB exporter skin verification',
  threejs_r187_mandatory_pass: 'Three.js r187 runtime validation',
};

export function formatGateLabel(key: string): string {
  if (GATE_LABELS[key]) return GATE_LABELS[key];
  return key
    .split('_')
    .map((part) => (part.length > 0 ? part[0].toUpperCase() + part.slice(1) : part))
    .join(' ');
}

export function summarizeGateReport(report: GateReportRaw | null): GateBreakdown {
  if (!report || !report.gates) {
    return { passed: 0, failed: 0, total: 0, items: [] };
  }
  const items = Object.entries(report.gates).map(([key, passed]) => ({
    key,
    label: formatGateLabel(key),
    passed: Boolean(passed),
  }));
  const passed = items.filter((item) => item.passed).length;
  const total = items.length;
  return {
    passed,
    failed: total - passed,
    total,
    items,
  };
}

export function computeContactDelta(
  baseline: ContactSummary,
  candidate: ContactSummary,
): ContactDeltaSummary {
  const meanVertsDelta = Number((candidate.mean_penetrating_verts - baseline.mean_penetrating_verts).toFixed(2));
  const meanVertsPct =
    baseline.mean_penetrating_verts > 0
      ? Number(((meanVertsDelta / baseline.mean_penetrating_verts) * 100).toFixed(1))
      : 0;

  const maxDepthDeltaMm = Number((candidate.max_depth_mm - baseline.max_depth_mm).toFixed(2));
  const maxDepthPct =
    baseline.max_depth_mm > 0
      ? Number(((maxDepthDeltaMm / baseline.max_depth_mm) * 100).toFixed(1))
      : 0;

  const meanDepthDeltaMm = Number((candidate.mean_depth_mm - baseline.mean_depth_mm).toFixed(2));
  const sumTriPairsDelta = candidate.sum_tri_pairs - baseline.sum_tri_pairs;
  const sumTriPairsPct =
    baseline.sum_tri_pairs > 0
      ? Number(((sumTriPairsDelta / baseline.sum_tri_pairs) * 100).toFixed(1))
      : 0;

  return {
    meanVertsDelta,
    meanVertsPct,
    maxDepthDeltaMm,
    maxDepthPct,
    meanDepthDeltaMm,
    sumTriPairsDelta,
    sumTriPairsPct,
  };
}

export function getFrameContact(
  report: ContactReportRaw | null,
  clipId: ClipId,
  frame: number,
): FrameContactEntry | null {
  if (!report || !report.before_detail) return null;
  const frames = report.before_detail[clipId];
  if (!frames || frames.length === 0) return null;
  const exact = frames.find((entry) => entry.frame === frame);
  if (exact) return exact;
  const clampedIdx = Math.max(0, Math.min(frames.length - 1, Math.round(frame) - 1));
  return frames[clampedIdx] ?? null;
}

export function clampFrame(frame: number, totalFrames: number): number {
  if (totalFrames <= 1) return 1;
  return Math.max(1, Math.min(totalFrames, Math.round(frame)));
}

export function frameToTimeSeconds(frame: number, totalFrames: number, clipDurationSec: number): number {
  if (totalFrames <= 1 || clipDurationSec <= 0) return 0;
  const clamped = clampFrame(frame, totalFrames);
  return ((clamped - 1) / (totalFrames - 1)) * clipDurationSec;
}

export function timeSecondsToFrame(timeSec: number, totalFrames: number, clipDurationSec: number): number {
  if (totalFrames <= 1 || clipDurationSec <= 0) return 1;
  const ratio = Math.max(0, Math.min(1, timeSec / clipDurationSec));
  return clampFrame(1 + ratio * (totalFrames - 1), totalFrames);
}

export function findNextKeyframe(currentFrame: number, keyframes: number[], direction: 1 | -1): number {
  if (keyframes.length === 0) return currentFrame;
  const sorted = [...keyframes].sort((a, b) => a - b);
  if (direction === 1) {
    const next = sorted.find((kf) => kf > currentFrame);
    return next ?? sorted[0];
  }
  const prev = [...sorted].reverse().find((kf) => kf < currentFrame);
  return prev ?? sorted[sorted.length - 1];
}

export function formatBytesMiB(bytes: number): string {
  if (bytes <= 0) return '0.00 MiB';
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

export function summarizeVertexRecords(
  athlete: 'P1' | 'P2',
  records: RawVertexRecord[],
  topCount = 8,
): VertexAthleteSummary {
  let anchorVertices = 0;
  let penetratingVertices = 0;
  let deepOver22mm = 0;
  let lowHeadroomUnder05mm = 0;
  let maxPenMm = 0;

  const boneMap = new Map<
    string,
    {
      penetratingVerts: number;
      zeroHeadroomVerts: number;
      maxPenMm: number;
      penSumMm: number;
    }
  >();

  for (const v of records) {
    if (v.anchor) anchorVertices += 1;
    if (v.headroom_mm < 0.5) lowHeadroomUnder05mm += 1;
    if (v.pen_max_mm > 0) {
      penetratingVertices += 1;
      if (v.pen_max_mm > 22) deepOver22mm += 1;
      if (v.pen_max_mm > maxPenMm) maxPenMm = v.pen_max_mm;

      const dominantBone = v.w && v.w.length > 0 ? v.w[0][0] : 'unassigned';
      const bucket = boneMap.get(dominantBone) ?? {
        penetratingVerts: 0,
        zeroHeadroomVerts: 0,
        maxPenMm: 0,
        penSumMm: 0,
      };
      bucket.penetratingVerts += 1;
      if (v.headroom_mm < 0.5) bucket.zeroHeadroomVerts += 1;
      if (v.pen_max_mm > bucket.maxPenMm) bucket.maxPenMm = v.pen_max_mm;
      bucket.penSumMm += v.pen_max_mm;
      boneMap.set(dominantBone, bucket);
    }
  }

  const topRegions: VertexRegionHotspot[] = [...boneMap.entries()]
    .map(([bone, stats]) => ({
      bone,
      penetratingVerts: stats.penetratingVerts,
      zeroHeadroomVerts: stats.zeroHeadroomVerts,
      maxPenMm: Number(stats.maxPenMm.toFixed(1)),
      meanPenMm: Number((stats.penSumMm / stats.penetratingVerts).toFixed(1)),
    }))
    .sort((a, b) => b.maxPenMm - a.maxPenMm || b.penetratingVerts - a.penetratingVerts)
    .slice(0, topCount);

  return {
    athlete,
    totalVertices: records.length,
    anchorVertices,
    penetratingVertices,
    deepOver22mm,
    lowHeadroomUnder05mm,
    maxPenMm: Number(maxPenMm.toFixed(1)),
    topRegions,
  };
}
