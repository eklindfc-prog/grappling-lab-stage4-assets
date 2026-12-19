import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clampFrame,
  computeContactDelta,
  findNextKeyframe,
  formatBytesMiB,
  frameToTimeSeconds,
  getFrameContact,
  summarizeGateReport,
  summarizeVertexRecords,
  timeSecondsToFrame,
  type RawVertexRecord,
} from './labMetrics';
import type { ContactReportRaw, GateReportRaw } from './types';

test('summarizeGateReport counts passed and failed gates accurately', () => {
  const sampleReport = {
    script: '07b_quality_gate_reference_bone_order.py',
    generated_utc: '2026-12-18T11:03:54Z',
    verdict: 'NEEDS_CHANGES',
    gates: {
      edge_ratios_0_18_to_3_25_zero_viol: true,
      no_new_self_or_cross_intersections: false,
      glb_export_mandatory_pass: false,
      threejs_r187_mandatory_pass: true,
    },
    metrics: {
      frames_evaluated: 69,
      max_influences_per_vert: 4,
      max_single_shape_key_mm: 21.8,
      max_combined_frame_morph_world_mm: 21.8,
      bone_rms_mm: 0.837,
      bone_max_mm: 9.477,
      skin_rms_mm: 13.926,
      skin_max_mm: 40.957,
      skin_pair_max_mm: 16.259,
      edge_ratio_range: [0.1875, 3.228],
      volume_ratio_range: [0.7336, 0.8076],
      tris_per_clip: 4204,
      self_intersection_max_pairs: { '1': 483, '2': 561 },
      baseline_self_intersection_max_pairs: { '1': 505, '2': 522 },
      cross_player_max_pairs: 514,
      baseline_cross_player_max_pairs: 659,
    },
  } satisfies GateReportRaw;

  const summary = summarizeGateReport(sampleReport);
  assert.equal(summary.total, 4);
  assert.equal(summary.passed, 2);
  assert.equal(summary.failed, 2);
  assert.equal(summary.items[0].label, 'Edge ratios within 0.18–3.25 (0 violations)');
});

test('computeContactDelta computes measured h5 reduction over g2 baseline', () => {
  const delta = computeContactDelta(
    {
      frames: 69,
      mean_penetrating_verts: 99.6,
      max_depth_mm: 76.3,
      mean_depth_mm: 11.79,
      max_tri_pairs: 534,
      sum_tri_pairs: 25545,
    },
    {
      frames: 69,
      mean_penetrating_verts: 90.1,
      max_depth_mm: 63.72,
      mean_depth_mm: 10.29,
      max_tri_pairs: 510,
      sum_tri_pairs: 24215,
    },
  );

  assert.equal(delta.meanVertsDelta, -9.5);
  assert.equal(delta.meanVertsPct, -9.5);
  assert.equal(delta.maxDepthDeltaMm, -12.58);
  assert.equal(delta.sumTriPairsDelta, -1330);
  assert.equal(delta.sumTriPairsPct, -5.2);
});

test('frame/time conversion and keyframe stepping round-trip cleanly', () => {
  assert.equal(clampFrame(0, 37), 1);
  assert.equal(clampFrame(99, 37), 37);

  const t = frameToTimeSeconds(19, 37, 1.2);
  assert.ok(Math.abs(t - 0.6) < 1e-6);
  assert.equal(timeSecondsToFrame(t, 37, 1.2), 19);

  const kfs = [1, 7, 13, 19, 25, 31, 37];
  assert.equal(findNextKeyframe(7, kfs, 1), 13);
  assert.equal(findNextKeyframe(37, kfs, 1), 1);
  assert.equal(findNextKeyframe(13, kfs, -1), 7);
  assert.equal(findNextKeyframe(1, kfs, -1), 37);
});

test('getFrameContact resolves exact frame and falls back to clamped index', () => {
  const report = {
    before: {
      frames: 2,
      mean_penetrating_verts: 50,
      max_depth_mm: 40,
      mean_depth_mm: 10,
      max_tri_pairs: 300,
      sum_tri_pairs: 600,
    },
    params: { budget_mm: 21.8, share: 0.5, margin_mm: 1.0, iters: 3 },
    before_detail: {
      '4607': [
        {
          frame: 1,
          kf: true,
          P1_in_P2: { verts: 66, max_mm: 30.95, mean_mm: 6.97 },
          P2_in_P1: { verts: 69, max_mm: 36.44, mean_mm: 11.69 },
          tri_pairs: 487,
        },
        {
          frame: 2,
          kf: false,
          P1_in_P2: { verts: 62, max_mm: 17.55, mean_mm: 6.65 },
          P2_in_P1: { verts: 65, max_mm: 37.95, mean_mm: 11.41 },
          tri_pairs: 438,
        },
      ],
      '4626': [],
      '4679': [],
    },
  } satisfies ContactReportRaw;

  assert.equal(getFrameContact(report, '4607', 2)?.tri_pairs, 438);
  assert.equal(getFrameContact(report, '4607', 99)?.frame, 2);
});

test('summarizeVertexRecords aggregates bone hotspots and headroom constraints', () => {
  const records: RawVertexRecord[] = [
    {
      i: 0,
      w: [['forearm_R', 0.8], ['hand_R', 0.2]],
      anchor: true,
      corr_max_mm: 21.8,
      headroom_mm: 0.0,
      pen_max_mm: 42.5,
      pen_at: '4626/f19',
      material: 'skin',
    },
    {
      i: 1,
      w: [['forearm_R', 0.7]],
      anchor: false,
      corr_max_mm: 10.0,
      headroom_mm: 11.8,
      pen_max_mm: 18.5,
      pen_at: '4626/f19',
      material: 'skin',
    },
    {
      i: 2,
      w: [['thigh_L', 0.9]],
      anchor: false,
      corr_max_mm: 21.6,
      headroom_mm: 0.2,
      pen_max_mm: 0.0,
      pen_at: null,
      material: 'shorts',
    },
  ];

  const summary = summarizeVertexRecords('P1', records);
  assert.equal(summary.totalVertices, 3);
  assert.equal(summary.anchorVertices, 1);
  assert.equal(summary.penetratingVertices, 2);
  assert.equal(summary.deepOver22mm, 1);
  assert.equal(summary.lowHeadroomUnder05mm, 2);
  assert.equal(summary.topRegions[0].bone, 'forearm_R');
  assert.equal(summary.topRegions[0].maxPenMm, 42.5);
  assert.equal(summary.topRegions[0].meanPenMm, 30.5);
  assert.equal(formatBytesMiB(1915092), '1.83 MiB');
});
