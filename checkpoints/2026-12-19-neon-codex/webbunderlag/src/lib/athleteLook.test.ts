import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  blenderOffsetMmToGltfM,
  buildOffsetPreviewPositions,
  buildPenetrationColorArray,
  classifyAthleteMaterialSlot,
  createAthleteLookBundle,
  createMicroDetailTexture,
  mapGlbVerticesToObj,
  penMmToHeatmapRgb,
} from './athleteLook.ts';
import { computeContactDelta, summarizeGateReport } from './labMetrics.ts';
import type { ContactReportRaw, GateReportRaw } from './types.ts';

describe('athleteLook material slot classification', () => {
  it('matches exact v6/exp_h and v6/exp_i4 GLB material names by slot', () => {
    assert.deepEqual(
      classifyAthleteMaterialSlot('SK_L4626_P1_Mat_skin.001', 'SK_L4626_P1_Mesh', 0),
      { athlete: 'P1', slot: 'skin', slotIndex: 0 },
    );
    assert.deepEqual(
      classifyAthleteMaterialSlot('SK_L4626_P1_Mat_rashguard.001', 'SK_L4626_P1_Mesh_1', 1),
      { athlete: 'P1', slot: 'rashguard', slotIndex: 1 },
    );
    assert.deepEqual(
      classifyAthleteMaterialSlot('SK_L4626_P2_Mat_shorts.001', 'SK_L4626_P2_Mesh_2', 2),
      { athlete: 'P2', slot: 'shorts', slotIndex: 2 },
    );
  });

  it('falls back to slot index when material name is generic', () => {
    assert.deepEqual(classifyAthleteMaterialSlot('Material.001', 'SK_L4607_P2_Mesh', 1), {
      athlete: 'P2',
      slot: 'rashguard',
      slotIndex: 1,
    });
    assert.equal(classifyAthleteMaterialSlot('UnknownMat', 'MatFloor', 0), null);
  });

  it('keeps procedural micro-detail texture strictly <= 60 KB', () => {
    const { texture, bytes } = createMicroDetailTexture(64);
    assert.equal(bytes, 64 * 64 * 4);
    assert.ok(bytes <= 60 * 1024, `texture ${bytes} B exceeds 60 KB budget`);
    texture.dispose();
  });

  it('creates Athlete Look v2 bundle with 6 distinct shaded materials within texture budget', () => {
    const bundle = createAthleteLookBundle();
    assert.ok(bundle.textureBytes <= 60 * 1024);
    const cacheKeys = new Set<string>();
    for (const athlete of ['P1', 'P2'] as const) {
      for (const slot of ['skin', 'rashguard', 'shorts'] as const) {
        const mat = bundle.materials[athlete][slot];
        assert.ok(mat, `missing ${athlete}.${slot} material`);
        const key = mat.customProgramCacheKey();
        assert.ok(key.includes('v2-r187'), `expected v2 shader key on ${athlete}.${slot}, got ${key}`);
        cacheKeys.add(key);
      }
    }
    assert.equal(cacheKeys.size, 6);
    bundle.dispose();
  });
});

describe('GLB-to-OBJ vertex mapping & offset preview', () => {
  it('converts Blender mm (Z-up) offsets to glTF metres (Y-up)', () => {
    const [gx, gy, gz] = blenderOffsetMmToGltfM([10, -20, 30]);
    assert.ok(Math.abs(gx - 0.01) < 1e-9);
    assert.ok(Math.abs(gy - 0.03) < 1e-9);
    assert.ok(Math.abs(gz - 0.02) < 1e-9);
  });

  it('maps GLB primitive vertices onto playground-pack OBJ vertices and applies offsets', () => {
    const objCoords: Array<[number, number, number]> = [
      [0.1, 1.2, -0.05],
      [-0.2, 0.8, 0.04],
      [0.0, 1.75, 0.0],
    ];
    // Simulate duplicated seam vertex in GLB (4 GLB verts -> 3 OBJ verts)
    const glbPos = new Float32Array([
      -0.2, 0.8, 0.04,
      0.1, 1.2, -0.05,
      0.1, 1.2, -0.05,
      0.0, 1.75, 0.0,
    ]);

    const res = mapGlbVerticesToObj(glbPos, objCoords);
    assert.equal(res.matched, 4);
    assert.equal(res.total, 4);
    assert.equal(res.uniqueObjIndices, 3);
    assert.deepEqual(Array.from(res.map), [1, 0, 0, 2]);

    const preview = buildOffsetPreviewPositions(glbPos, res.map, {
      '0': [10.0, -5.0, 20.0],
    });
    // Both GLB vertices mapped to OBJ 0 must move identically so seams stay welded
    assert.ok(Math.abs(preview[3] - (0.1 + 0.01)) < 1e-6);
    assert.ok(Math.abs(preview[4] - (1.2 + 0.02)) < 1e-6);
    assert.ok(Math.abs(preview[5] - (-0.05 + 0.005)) < 1e-6);
    assert.equal(preview[6], preview[3]);
    assert.equal(preview[7], preview[4]);
    assert.equal(preview[8], preview[5]);
  });
});

describe('penetration heatmap colorization', () => {
  it('maps 0 mm to neutral slate and >=22 mm to saturated red', () => {
    const neutral = penMmToHeatmapRgb(0);
    const mid = penMmToHeatmapRgb(11);
    const deep = penMmToHeatmapRgb(22);
    const extreme = penMmToHeatmapRgb(63.7);

    // Neutral has balanced channels (cool light slate)
    assert.ok(neutral[2] > neutral[0]);
    // Saturated red at >= 22 mm has strong red and very low green/blue
    assert.ok(deep[0] > 0.8);
    assert.ok(deep[1] < 0.05);
    assert.ok(deep[2] < 0.05);
    // Clamped beyond 22 mm
    assert.deepEqual(deep, extreme);
    // Mid-depth is warmer/brighter green than deep red
    assert.ok(mid[1] > deep[1]);

    const colors = buildPenetrationColorArray(new Int32Array([0, 1]), [0, 25]);
    assert.equal(colors.length, 6);
    assert.ok(colors[3] > 0.8 && colors[4] < 0.05);
  });
});

describe('v6/exp_i/offsets_i4.json & exp_i4 verified artifacts', () => {
  it('keeps every anchor at 0 mm, stays <= 40 mm, and uses 1 decimal place', () => {
    const offsetsPath = path.resolve(process.cwd(), 'v6/exp_i/offsets_i4.json');
    const offsets = JSON.parse(fs.readFileSync(offsetsPath, 'utf-8')) as Record<
      'P1' | 'P2',
      Record<string, [number, number, number]>
    >;

    for (const pk of ['P1', 'P2'] as const) {
      const vertsPath = path.resolve(process.cwd(), `playground-pack/${pk}_vertices.json`);
      const vmeta = JSON.parse(fs.readFileSync(vertsPath, 'utf-8')) as Array<{
        i: number;
        anchor: boolean;
      }>;
      const anchorSet = new Set(vmeta.filter((v) => v.anchor).map((v) => v.i));
      const entries = Object.entries(offsets[pk]);
      assert.ok(entries.length > 0, `${pk} should have non-zero offsets`);

      for (const [k, vec] of entries) {
        const idx = Number(k);
        assert.ok(Number.isInteger(idx) && idx >= 0 && idx < vmeta.length);
        assert.ok(!anchorSet.has(idx), `${pk} anchor vertex ${idx} must not move`);
        assert.equal(vec.length, 3);
        const mag = Math.hypot(vec[0], vec[1], vec[2]);
        assert.ok(mag > 0 && mag <= 40.0 + 1e-6, `${pk}[${k}] mag ${mag} out of (0, 40]`);
        for (const c of vec) {
          assert.ok(Math.abs(Math.round(c * 10) - c * 10) < 1e-6, `${pk}[${k}] not 1 decimal`);
        }
      }
    }
  });

  it('reads measured exp_i4 18/18 gate pass and contact reduction vs exp_h5', () => {
    const gateRaw = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), 'v6/exp_i4/i4v3-gate.json'), 'utf-8'),
    ) as GateReportRaw;
    const gateSummary = summarizeGateReport(gateRaw);
    assert.equal(gateSummary.total, 18);
    assert.equal(gateSummary.passed, 18);
    assert.equal(gateSummary.failed, 0);

    const h5Contact = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), 'v6/exp_h/contact-h5.json'), 'utf-8'),
    ) as ContactReportRaw;
    const i4Contact = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), 'v6/exp_i4/contact-i4.json'), 'utf-8'),
    ) as ContactReportRaw;
    const delta = computeContactDelta(h5Contact.before, i4Contact.before);
    assert.ok(delta.meanVertsDelta < 0, 'exp_i4 must reduce mean penetrating vertices vs exp_h5');
    assert.ok(delta.maxDepthDeltaMm < 0, 'exp_i4 must reduce max depth vs exp_h5');
  });
});

describe('j10 review assets', () => {
  it('ships the verified clips and measured contact report', () => {
    const dir = path.resolve('v6/exp_j10');
    const read = (file: string) => JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'));
    const gate = summarizeGateReport(read('j10-gate.json'));
    assert.equal(gate.total, 18);
    assert.equal(gate.passed, gate.total);
    const audit = read('glb/runtime-native-480hz-volume-audit.json');
    assert.equal(audit.status, 'FULLMESH_AUDIT_PASS');
    const clips = fs.readdirSync(path.join(dir, 'glb')).filter(name => name.endsWith('.glb'));
    assert.equal(clips.length, 3);
    const bytes = clips.reduce((sum, name) => sum + fs.statSync(path.join(dir, 'glb', name)).size, 0);
    assert.ok(bytes <= 2097152);
    const contact = read('contact.json');
    assert.ok(contact.before.max_depth_mm < 45 && contact.before.mean_depth_mm < 7.5);
    for (const [clip, frames] of Object.entries(contact.before_detail)) {
      assert.ok(clips.some(name => name.startsWith('skinned_pilot_' + clip + '_')));
      assert.ok(Array.isArray(frames) && frames.length > 0);
    }
  });
});
