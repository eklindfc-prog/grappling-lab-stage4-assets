import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type {
  Audit480HzRaw,
  CandidateAssetBundle,
  CandidateId,
  ClipId,
  ContactReportRaw,
  GateReportRaw,
  GlbClipAsset,
  LabDataResponse,
  Male1591AssetEntry,
  Male1591FixReportRaw,
  RenderSheetEntry,
  ThreeJsValidationRaw,
} from './src/lib/types.ts';
import { summarizeVertexRecords, type RawVertexRecord } from './src/lib/labMetrics.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = __dirname;
const CHECKPOINT_DIR = path.resolve(ROOT_DIR, '..');
const PORT = Number(process.env.PORT ?? 3000);
const IS_PROD =
  process.argv.includes('--production') || process.env.NODE_ENV === 'production';
if (IS_PROD) {
  process.env.NODE_ENV = 'production';
}

const ALLOWED_REPO_ROOTS = new Set(['v6', 'male1591', 'playground-pack', 'renders', 'reports']);
const ALLOWED_CHECKPOINT_ROOTS = new Set(['j10', 'diagnostik']);

function resolveAssetBase(rootDir: string): string | null {
  if (ALLOWED_CHECKPOINT_ROOTS.has(rootDir)) {
    return path.resolve(CHECKPOINT_DIR, rootDir);
  }
  if (ALLOWED_REPO_ROOTS.has(rootDir)) {
    return path.resolve(ROOT_DIR, rootDir);
  }
  return null;
}

function resolveRelPath(relPath: string): string {
  const firstSegment = relPath.split('/')[0];
  const base = ALLOWED_CHECKPOINT_ROOTS.has(firstSegment) ? CHECKPOINT_DIR : ROOT_DIR;
  return path.join(base, relPath);
}

function existsSafe(relPath: string): boolean {
  try {
    return fs.existsSync(resolveRelPath(relPath));
  } catch {
    return false;
  }
}

function readJsonSafe<T>(relPath: string): T | null {
  const absPath = resolveRelPath(relPath);
  try {
    if (!fs.existsSync(absPath)) return null;
    const raw = fs.readFileSync(absPath, 'utf-8');
    return JSON.parse(raw) as T;
  } catch {
    return null;
  }
}

function fileSizeSafe(relPath: string): number {
  const absPath = resolveRelPath(relPath);
  try {
    return fs.statSync(absPath).size;
  } catch {
    return 0;
  }
}

const CLIP_META: Record<
  ClipId,
  {
    label: string;
    fileName: string;
    keyframes: number[];
    totalFrames: number;
  }
> = {
  '4607': {
    label: '4607 · Back to pre-web',
    fileName: 'skinned_pilot_4607_back_to_pre_web.glb',
    keyframes: [1, 7, 13, 19],
    totalFrames: 19,
  },
  '4626': {
    label: '4626 · To spider web',
    fileName: 'skinned_pilot_4626_to_spider_web.glb',
    keyframes: [1, 7, 13, 19, 25, 31, 37],
    totalFrames: 37,
  },
  '4679': {
    label: '4679 · Trap far arm',
    fileName: 'skinned_pilot_4679_trap_far_arm.glb',
    keyframes: [1, 7, 13],
    totalFrames: 13,
  },
};

function buildCandidateBundle(
  id: CandidateId,
  label: string,
  summary: string,
  glbDirRel: string,
  gateRel: string | null,
  auditRel: string | null,
  threejsRel: string | null,
): CandidateAssetBundle {
  const clips = {} as Record<ClipId, GlbClipAsset>;
  let totalBytes = 0;

  for (const clipId of ['4607', '4626', '4679'] as ClipId[]) {
    const meta = CLIP_META[clipId];
    const relPath = `${glbDirRel}/${meta.fileName}`;
    const bytes = fileSizeSafe(relPath);
    totalBytes += bytes;
    clips[clipId] = {
      clipId,
      label: meta.label,
      keyframes: meta.keyframes,
      totalFrames: meta.totalFrames,
      url: `/repo-assets/${relPath}`,
      bytes,
    };
  }

  return {
    id,
    label,
    summary,
    clips,
    totalBytes,
    gateReport: gateRel ? readJsonSafe<GateReportRaw>(gateRel) : null,
    audit480Hz: auditRel ? readJsonSafe<Audit480HzRaw>(auditRel) : null,
    threejsReport: threejsRel ? readJsonSafe<ThreeJsValidationRaw>(threejsRel) : null,
  };
}

let cachedLabData: LabDataResponse | null = null;

function buildLabData(): LabDataResponse {
  if (cachedLabData) return cachedLabData;

  const hasV6J10 = existsSafe('v6/exp_j10/glb/skinned_pilot_4626_to_spider_web.glb');
  const j10GlbDir = hasV6J10 ? 'v6/exp_j10/glb' : 'j10/glb';
  const j10Gate = existsSafe('v6/exp_j10/j10-gate.json')
    ? 'v6/exp_j10/j10-gate.json'
    : 'j10/j10-kontroll-gate.json';
  const j10Contact = existsSafe('v6/exp_j10/contact.json')
    ? 'v6/exp_j10/contact.json'
    : 'j10/contact.json';

  const candidates: Record<CandidateId, CandidateAssetBundle> = {
    exp_j10: buildCandidateBundle(
      'exp_j10',
      'V6 exp_j10 (18/18 Verified)',
      'Measured contact after shoulder and neck corrections · 60.6 vertices/frame, 44.18 mm peak, 7.07 mm mean.',
      j10GlbDir,
      j10Gate,
      'v6/exp_j10/glb/runtime-native-480hz-volume-audit.json',
      'v6/exp_j10/glb/threejs_validation_report.json',
    ),
    exp_i4: buildCandidateBundle(
      'exp_i4',
      'V6 exp_i4 (18/18 Verified)',
      '18/18 quality gate PASS & 480 Hz audit PASS: limb/torso rest-space taper cuts cross-penetration to 72.8 verts/frame (54.1 mm max) and P2 self-pairs to 512.',
      'v6/exp_i4/glb',
      'v6/exp_i4/i4v3-gate.json',
      'v6/exp_i4/glb/runtime-native-480hz-volume-audit.json',
      'v6/exp_i4/glb/threejs_validation_report.json',
    ),
    exp_h5: buildCandidateBundle(
      'exp_h5',
      'V6 exp_h5 (Contact Morphs)',
      '14 sparse contact shape keys per athlete, 0 edge violations across 1,059 480 Hz frames, -10% penetrating vertices vs exp_g2.',
      'v6/exp_h/glb',
      'v6/exp_h/h5-gate.json',
      'v6/exp_h/glb/runtime-native-480hz-volume-audit.json',
      'v6/exp_h/glb/threejs_validation_report.json',
    ),
    exp_g2: buildCandidateBundle(
      'exp_g2',
      'V6 exp_g2 (Seam & Kit)',
      'Locked 200 skin-anchor vertices, P2-to-P1 crotch seam transplant, blue/red rashguard & grappling shorts materials.',
      'v6/exp_g2/glb',
      'v6/exp_g2/quality-gate-report-exp-g2.json',
      'v6/exp_g2/glb/runtime-native-480hz-volume-audit.json',
      'v6/exp_g2/glb/threejs_validation_report.json',
    ),
    exp_g: buildCandidateBundle(
      'exp_g',
      'V6 exp_g (Anchor Lock)',
      'First anchor-locked seam weight pass eliminating all 514 exp_e edge violations while preserving skin landmarks.',
      'v6/exp_g/glb-export',
      'v6/exp_g/quality-gate-report-exp-g.json',
      null,
      'v6/exp_g/glb-export/threejs_validation_report.json',
    ),
    exp_f: buildCandidateBundle(
      'exp_f',
      'V6 exp_f (Rejected Seam)',
      'Initial seam-weight experiment without skin-anchor lock (pushed skin max landmark drift to 65 mm).',
      'v6/exp_f/glb-export',
      null,
      null,
      'v6/exp_f/glb-export/threejs_validation_report.json',
    ),
  };

  const hasMale1591 = existsSafe('male1591/pareto/blue/male1591_improve_contact_proxy.glb');
  const male1591: Male1591AssetEntry[] = hasMale1591
    ? [
        {
          id: 'pareto_blue',
          label: 'Male1591 Pareto · Blue',
          variant: 'pareto',
          color: 'blue',
          url: '/repo-assets/male1591/pareto/blue/male1591_improve_contact_proxy.glb',
          bytes: fileSizeSafe('male1591/pareto/blue/male1591_improve_contact_proxy.glb'),
          report: readJsonSafe<Male1591FixReportRaw>('male1591/pareto/blue/contact_proxy_fix_report.json'),
        },
        {
          id: 'pareto_red',
          label: 'Male1591 Pareto · Red',
          variant: 'pareto',
          color: 'red',
          url: '/repo-assets/male1591/pareto/red/male1591_improve_contact_proxy.glb',
          bytes: fileSizeSafe('male1591/pareto/red/male1591_improve_contact_proxy.glb'),
          report: readJsonSafe<Male1591FixReportRaw>('male1591/pareto/red/contact_proxy_fix_report.json'),
        },
        {
          id: 'fixed_blue',
          label: 'Male1591 Lexicographic · Blue',
          variant: 'fixed',
          color: 'blue',
          url: '/repo-assets/male1591/fixed/blue/male1591_improve_contact_proxy.glb',
          bytes: fileSizeSafe('male1591/fixed/blue/male1591_improve_contact_proxy.glb'),
          report: readJsonSafe<Male1591FixReportRaw>('male1591/fixed/blue/contact_proxy_fix_report.json'),
        },
        {
          id: 'fixed_red',
          label: 'Male1591 Lexicographic · Red',
          variant: 'fixed',
          color: 'red',
          url: '/repo-assets/male1591/fixed/red/male1591_improve_contact_proxy.glb',
          bytes: fileSizeSafe('male1591/fixed/red/male1591_improve_contact_proxy.glb'),
          report: readJsonSafe<Male1591FixReportRaw>('male1591/fixed/red/contact_proxy_fix_report.json'),
        },
        {
          id: 'input_blue',
          label: 'Male1591 Baseline · Blue',
          variant: 'input',
          color: 'blue',
          url: '/repo-assets/male1591/input/blue/male1591_improve_candidate.glb',
          bytes: fileSizeSafe('male1591/input/blue/male1591_improve_candidate.glb'),
          report: null,
        },
        {
          id: 'input_red',
          label: 'Male1591 Baseline · Red',
          variant: 'input',
          color: 'red',
          url: '/repo-assets/male1591/input/red/male1591_improve_candidate.glb',
          bytes: fileSizeSafe('male1591/input/red/male1591_improve_candidate.glb'),
          report: null,
        },
      ]
    : [
        {
          id: 'pareto_blue',
          label: 'Neck v32 Reduced (diag) · Blue',
          variant: 'pareto',
          color: 'blue',
          url: '/repo-assets/diagnostik/blue-neck-v32-reduced.glb',
          bytes: fileSizeSafe('diagnostik/blue-neck-v32-reduced.glb'),
          report: null,
        },
        {
          id: 'pareto_red',
          label: 'Neck v32 Reduced (diag) · Red',
          variant: 'pareto',
          color: 'red',
          url: '/repo-assets/diagnostik/red-neck-v32-reduced.glb',
          bytes: fileSizeSafe('diagnostik/red-neck-v32-reduced.glb'),
          report: null,
        },
        {
          id: 'fixed_blue',
          label: 'Neck v31 Reduced (diag) · Blue',
          variant: 'fixed',
          color: 'blue',
          url: '/repo-assets/diagnostik/blue-neck-v31-reduced.glb',
          bytes: fileSizeSafe('diagnostik/blue-neck-v31-reduced.glb'),
          report: null,
        },
        {
          id: 'fixed_red',
          label: 'Neck v31 Reduced (diag) · Red',
          variant: 'fixed',
          color: 'red',
          url: '/repo-assets/diagnostik/red-neck-v31-reduced.glb',
          bytes: fileSizeSafe('diagnostik/red-neck-v31-reduced.glb'),
          report: null,
        },
        {
          id: 'input_blue',
          label: 'Neck v30 Reduced (diag) · Blue',
          variant: 'input',
          color: 'blue',
          url: '/repo-assets/diagnostik/blue-neck-v30-reduced.glb',
          bytes: fileSizeSafe('diagnostik/blue-neck-v30-reduced.glb'),
          report: null,
        },
        {
          id: 'input_red',
          label: 'Neck v30 Reduced (diag) · Red',
          variant: 'input',
          color: 'red',
          url: '/repo-assets/diagnostik/red-neck-v30-reduced.glb',
          bytes: fileSizeSafe('diagnostik/red-neck-v30-reduced.glb'),
          report: null,
        },
      ];

  const p1Raw = readJsonSafe<RawVertexRecord[]>('playground-pack/P1_vertices.json');
  const p2Raw = readJsonSafe<RawVertexRecord[]>('playground-pack/P2_vertices.json');

  const renderSheets: RenderSheetEntry[] = [
    {
      id: 'retarget_v32_frame19',
      title: 'v32 Retarget Diagnostic (4626 · Frame 19)',
      subtitle: 'Chromium Three.js r187 parity verification frame (~0.022 mm blue, ~0.032 mm red vs Blender)',
      category: 'V6 Comparison',
      url: '/repo-assets/diagnostik/retarget-browser-clean-frame19.png',
      bytes: fileSizeSafe('diagnostik/retarget-browser-clean-frame19.png'),
    },
    {
      id: 'v6_j10',
      title: 'V6 exp_j10 shoulder review',
      subtitle: '4626 frame 19 above and 4607 frame 3 below. Right column isolates P1.',
      category: 'V6 Comparison',
      url: '/repo-assets/v6/exp_j10/review.png',
      bytes: fileSizeSafe('v6/exp_j10/review.png'),
    },
    {
      id: 'v6_h5_vs_i4',
      title: 'V6 exp_h5 vs exp_i4 Anatomy & Contact Pass',
      subtitle: 'Top row: exp_h5 contact morphs · Bottom row: exp_i4 (18/18 gate PASS, 72.8 verts/frame, 54.1 mm max depth)',
      category: 'V6 Comparison',
      url: '/repo-assets/renders/v6_h5_vs_i4_sheet.png',
      bytes: fileSizeSafe('renders/v6_h5_vs_i4_sheet.png'),
    },
    {
      id: 'v6_g2_vs_h5',
      title: 'V6 exp_g2 vs exp_h5 Contact Pass',
      subtitle: 'Top row: exp_g2 baseline · Bottom row: exp_h5 with 14 sparse contact shape keys per athlete',
      category: 'V6 Comparison',
      url: '/repo-assets/renders/v6_g2_vs_h5_sheet.png',
      bytes: fileSizeSafe('renders/v6_g2_vs_h5_sheet.png'),
    },
    {
      id: 'v6_exp_g2',
      title: 'V6 exp_g2 Kit & Seam Material Pass',
      subtitle: 'Blue (P1) and Red (P2) short-sleeve rashguards, dark grappling shorts, zero edge-ratio violations',
      category: 'V6 Comparison',
      url: '/repo-assets/renders/v6_exp_g2_sheet.png',
      bytes: fileSizeSafe('renders/v6_exp_g2_sheet.png'),
    },
    {
      id: 'v6_exp_e_vs_g',
      title: 'V6 exp_e Baseline vs exp_g Anchor Lock',
      subtitle: 'Before and after eliminating 514 crotch/shoulder edge stretch violations across 69 frames',
      category: 'V6 Comparison',
      url: '/repo-assets/renders/v6_exp_e_vs_exp_g_sheet.png',
      bytes: fileSizeSafe('renders/v6_exp_e_vs_exp_g_sheet.png'),
    },
    {
      id: 'm1591_blue_pareto',
      title: 'Male1591 Blue Pareto Contact Proxy',
      subtitle: '88/96 proxy vertices adjusted (6.0 mm cap), reducing intersecting poses from 15/27 to 11/27',
      category: 'Male1591 Review',
      url: '/repo-assets/renders/m1591_blue_pareto_sheet.png',
      bytes: fileSizeSafe('renders/m1591_blue_pareto_sheet.png'),
    },
    {
      id: 'h5_spiderweb',
      title: 'Spider Web Keyframe Review (4626)',
      subtitle: 'Playground pack visual reference showing deep leg/torso entanglement in exp_h5',
      category: 'Contact Close-up',
      url: '/repo-assets/playground-pack/render_h5_spiderweb.png',
      bytes: fileSizeSafe('playground-pack/render_h5_spiderweb.png'),
    },
    {
      id: 'h5_closeup',
      title: 'Contact Surface Close-Up (h5)',
      subtitle: 'Close-range inspection of forearm, shoulder, and inner-thigh interpenetration limits',
      category: 'Contact Close-up',
      url: '/repo-assets/playground-pack/render_h5_closeup.png',
      bytes: fileSizeSafe('playground-pack/render_h5_closeup.png'),
    },
  ];

  cachedLabData = {
    candidates,
    male1591,
    contactBaseline: readJsonSafe<ContactReportRaw>('v6/exp_h/contact-baseline.json'),
    contactH5: readJsonSafe<ContactReportRaw>('v6/exp_h/contact-h5.json'),
    contactJ10: readJsonSafe<ContactReportRaw>(j10Contact),
    contactI4: readJsonSafe<ContactReportRaw>('v6/exp_i4/contact-i4.json'),
    vertexSummaries: {
      P1: p1Raw ? summarizeVertexRecords('P1', p1Raw, 8) : null,
      P2: p2Raw ? summarizeVertexRecords('P2', p2Raw, 8) : null,
    },
    renderSheets: renderSheets.filter((sheet) => sheet.bytes > 0),
  };

  return cachedLabData;
}

interface AthleteOverlayPayload {
  P1: {
    restGltfCoords: Array<[number, number, number]>;
    penMaxMm: number[];
    offsetsMm: Record<string, [number, number, number]>;
  };
  P2: {
    restGltfCoords: Array<[number, number, number]>;
    penMaxMm: number[];
    offsetsMm: Record<string, [number, number, number]>;
  };
  offsetsAvailable: boolean;
  offsetsSource: string;
}

let cachedOverlayData: AthleteOverlayPayload | null = null;

function parseObjToGltfCoords(relPath: string): Array<[number, number, number]> {
  const absPath = path.join(ROOT_DIR, relPath);
  if (!fs.existsSync(absPath)) return [];
  const raw = fs.readFileSync(absPath, 'utf-8');
  const coords: Array<[number, number, number]> = [];
  for (const line of raw.split(/\r?\n/)) {
    if (line.startsWith('v ')) {
      const parts = line.trim().split(/\s+/);
      if (parts.length >= 4) {
        const bx = Number(parts[1]);
        const by = Number(parts[2]);
        const bz = Number(parts[3]);
        // Blender (Z-up) -> glTF (Y-up): (x, z, -y)
        coords.push([bx, bz, -by]);
      }
    }
  }
  return coords;
}

function buildAthleteOverlayData(): AthleteOverlayPayload {
  if (cachedOverlayData) return cachedOverlayData;
  const p1Raw = readJsonSafe<RawVertexRecord[]>('playground-pack/P1_vertices.json') ?? [];
  const p2Raw = readJsonSafe<RawVertexRecord[]>('playground-pack/P2_vertices.json') ?? [];
  const preferredOffsetsRel = 'v6/exp_i/offsets_i4.json';
  const fallbackOffsetsRel = 'v6/exp_i/offsets.json';
  const offsetsI4 = readJsonSafe<{
    P1?: Record<string, [number, number, number]>;
    P2?: Record<string, [number, number, number]>;
  }>(preferredOffsetsRel);
  const offsetsRaw =
    offsetsI4 ??
    readJsonSafe<{
      P1?: Record<string, [number, number, number]>;
      P2?: Record<string, [number, number, number]>;
    }>(fallbackOffsetsRel);
  const offsetsSource = offsetsI4 ? preferredOffsetsRel : fallbackOffsetsRel;

  cachedOverlayData = {
    P1: {
      restGltfCoords: parseObjToGltfCoords('playground-pack/P1_rest.obj'),
      penMaxMm: p1Raw.map((v) => v.pen_max_mm),
      offsetsMm: offsetsRaw?.P1 ?? {},
    },
    P2: {
      restGltfCoords: parseObjToGltfCoords('playground-pack/P2_rest.obj'),
      penMaxMm: p2Raw.map((v) => v.pen_max_mm),
      offsetsMm: offsetsRaw?.P2 ?? {},
    },
    offsetsAvailable: Boolean(offsetsRaw && (offsetsRaw.P1 || offsetsRaw.P2)),
    offsetsSource,
  };
  return cachedOverlayData;
}

async function startServer(): Promise<void> {
  const app = express();

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, mode: IS_PROD ? 'production' : 'development' });
  });

  app.get('/api/lab-data', (_req, res) => {
    res.json(buildLabData());
  });

  app.get('/api/athlete-overlay', (_req, res) => {
    res.json(buildAthleteOverlayData());
  });

  app.use('/repo-assets/:rootDir', (req, res) => {
    const rootDir = req.params.rootDir;
    const baseDir = resolveAssetBase(rootDir);
    if (!baseDir) {
      res.status(403).json({ error: 'Forbidden asset directory' });
      return;
    }

    const wildcardPath = decodeURIComponent(req.path.replace(/^\/+/, ''));
    const resolvedTarget = path.resolve(baseDir, wildcardPath);

    if (!resolvedTarget.startsWith(baseDir + path.sep)) {
      res.status(403).json({ error: 'Invalid asset path' });
      return;
    }

    if (!fs.existsSync(resolvedTarget) || !fs.statSync(resolvedTarget).isFile()) {
      res.status(404).json({ error: 'Asset not found' });
      return;
    }

    if (resolvedTarget.endsWith('.glb')) {
      res.type('model/gltf-binary');
    } else if (resolvedTarget.endsWith('.png')) {
      res.type('image/png');
    } else if (resolvedTarget.endsWith('.json')) {
      res.type('application/json');
    }

    res.setHeader('Cache-Control', 'public, max-age=3600');
    res.sendFile(resolvedTarget);
  });

  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false, allowedHosts: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Grappling Lab 3D server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((error) => {
  console.error('Failed to start Grappling Lab 3D server:', error);
  process.exit(1);
});
