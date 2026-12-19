export type ClipId = '4607' | '4626' | '4679';
export type CandidateId = 'exp_j10' | 'exp_i4' | 'exp_h5' | 'exp_g2' | 'exp_g' | 'exp_f';
export type Male1591VariantId =
  | 'pareto_blue'
  | 'pareto_red'
  | 'fixed_blue'
  | 'fixed_red'
  | 'input_blue'
  | 'input_red';

export interface GateReportRaw {
  script: string;
  generated_utc: string;
  verdict: string;
  gates: Record<string, boolean>;
  baseline_comparison?: {
    weight_v3_edge_violations: number;
    morph_v3_edge_violations: number;
    candidate_edge_violations_total: number;
    delta_vs_weight_v3: number;
    delta_vs_morph_v3: number;
    strictly_improves_both_baselines: boolean;
  };
  metrics: {
    frames_evaluated: number;
    max_influences_per_vert: number;
    max_single_shape_key_mm: number;
    max_combined_frame_morph_world_mm: number;
    bone_rms_mm: number;
    bone_max_mm: number;
    skin_rms_mm: number;
    skin_max_mm: number;
    skin_pair_max_mm: number;
    edge_ratio_range: [number, number];
    volume_ratio_range: [number, number];
    tris_per_clip: number;
    self_intersection_max_pairs: Record<string, number>;
    baseline_self_intersection_max_pairs: Record<string, number>;
    cross_player_max_pairs: number;
    baseline_cross_player_max_pairs: number;
  };
  external_checks?: {
    glb?: Record<string, boolean>;
    threejs_r187?: Record<string, boolean>;
  };
}

export interface FrameContactEntry {
  frame: number;
  kf: boolean;
  P1_in_P2: {
    verts: number;
    max_mm: number;
    mean_mm: number;
  };
  P2_in_P1: {
    verts: number;
    max_mm: number;
    mean_mm: number;
  };
  tri_pairs: number;
}

export interface ContactSummary {
  frames: number;
  mean_penetrating_verts: number;
  max_depth_mm: number;
  mean_depth_mm: number;
  max_tri_pairs: number;
  sum_tri_pairs: number;
}

export interface ContactReportRaw {
  before: ContactSummary;
  params: {
    budget_mm: number;
    share: number;
    margin_mm: number;
    iters: number;
  };
  before_detail: Record<ClipId, FrameContactEntry[]>;
}

export interface Audit480HzRaw {
  frames: number;
  vertices: number;
  maxBlenderErrorM: number;
  maxRestMorphM: number;
  maxWorldMorphM: number;
  originalViolations: number;
  conditionedViolations: number;
  edgeRange: [number, number];
  volumeRange: [number, number];
  volumeViolations: number;
  bytes: number;
  status: string;
}

export interface ThreeJsValidationRaw {
  verified_utc: string;
  three_revision: string;
  overall_verdict: string;
  combined_bytes: number;
  combined_mib: number;
  within_2_mib_budget: boolean;
  accuracy: {
    srcPts: number;
    boneRms: number;
    maxBoneErr: number;
    deformedSkinRms: number;
    deformedSkinMaxErr: number;
    deformedSkinPairDelta: number;
  };
}

export interface Male1591SuiteSummary {
  poses: number;
  poses_with_intersections: number;
  poses_with_edge_failures: number;
  total_intersections: number;
  total_local_joint_crease_hits: number;
  total_same_limb_deep_flexion_hits: number;
  total_distal_cross_body_hits: number;
  total_edge_failures: number;
}

export interface Male1591FixReportRaw {
  status: string;
  pose_count: number;
  optimization: {
    moved_vertices: number;
    max_surface_deviation_vs_orig_proxy_mm: number;
    max_vertex_shift_vs_orig_proxy_mm: number;
  };
  suite_summary_before: {
    anatomical_plausible: Male1591SuiteSummary;
    extreme_or_non_anatomical_stress: Male1591SuiteSummary;
  };
  suite_summary_after: {
    anatomical_plausible: Male1591SuiteSummary;
    extreme_or_non_anatomical_stress: Male1591SuiteSummary;
  };
  glb_export?: {
    contact_proxy_glb_bytes: number;
  };
}

export interface VertexRegionHotspot {
  bone: string;
  penetratingVerts: number;
  zeroHeadroomVerts: number;
  maxPenMm: number;
  meanPenMm: number;
}

export interface VertexAthleteSummary {
  athlete: 'P1' | 'P2';
  totalVertices: number;
  anchorVertices: number;
  penetratingVertices: number;
  deepOver22mm: number;
  lowHeadroomUnder05mm: number;
  maxPenMm: number;
  topRegions: VertexRegionHotspot[];
}

export interface GlbClipAsset {
  clipId: ClipId;
  label: string;
  keyframes: number[];
  totalFrames: number;
  url: string;
  bytes: number;
}

export interface CandidateAssetBundle {
  id: CandidateId;
  label: string;
  summary: string;
  clips: Record<ClipId, GlbClipAsset>;
  totalBytes: number;
  gateReport: GateReportRaw | null;
  audit480Hz: Audit480HzRaw | null;
  threejsReport: ThreeJsValidationRaw | null;
}

export interface Male1591AssetEntry {
  id: Male1591VariantId;
  label: string;
  variant: 'pareto' | 'fixed' | 'input';
  color: 'blue' | 'red';
  url: string;
  bytes: number;
  report: Male1591FixReportRaw | null;
}

export interface RenderSheetEntry {
  id: string;
  title: string;
  subtitle: string;
  category: 'V6 Comparison' | 'Male1591 Review' | 'Contact Close-up';
  url: string;
  bytes: number;
}

export interface LabDataResponse {
  candidates: Record<CandidateId, CandidateAssetBundle>;
  male1591: Male1591AssetEntry[];
  contactBaseline: ContactReportRaw | null;
  contactH5: ContactReportRaw | null;
  contactJ10: ContactReportRaw | null;
  contactI4: ContactReportRaw | null;
  vertexSummaries: {
    P1: VertexAthleteSummary | null;
    P2: VertexAthleteSummary | null;
  };
  renderSheets: RenderSheetEntry[];
}

export interface AthleteOverlayEntry {
  restGltfCoords: Array<[number, number, number]>;
  penMaxMm: number[];
  offsetsMm: Record<string, [number, number, number]>;
}

export interface AthleteOverlayPayload {
  P1: AthleteOverlayEntry;
  P2: AthleteOverlayEntry;
  offsetsAvailable: boolean;
  offsetsSource: string;
}
