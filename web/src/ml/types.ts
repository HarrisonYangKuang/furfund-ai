export const ATTR_NAMES = [
  'Subject Focus',
  'Eyes',
  'Face',
  'Near',
  'Action',
  'Accessory',
  'Group',
  'Collage',
  'Human',
  'Occlusion',
  'Info',
  'Blur',
] as const;

export type AttrName = (typeof ATTR_NAMES)[number];

export interface VisionPrediction {
  pawpularity: number;
  interval80: [number, number];
  attrProbs: Record<AttrName, number>;
  attrArray: number[];
  embedding: number[]; // 128-dim L2 normalized
  cam7x7: number[]; // 49 floats in [0, 1]
  latencyMs: number;
}

export interface CropCandidate {
  id: string;
  label: string;
  x: number;
  y: number;
  w: number;
  h: number;
  prediction: VisionPrediction;
  previewDataUrl: string;
}

export interface SmartCropResult {
  original: CropCandidate;
  best: CropCandidate;
  candidates: CropCandidate[];
  liftPts: number;
}

export interface LightGBMNode {
  split_feature?: number;
  threshold?: number;
  decision_type?: string;
  default_left?: boolean;
  left_child?: LightGBMNode;
  right_child?: LightGBMNode;
  leaf_value?: number;
}

export interface LightGBMModelJSON {
  objective: 'multiclass' | 'binary';
  num_class: number;
  num_trees: number;
  trees: LightGBMNode[]; // length = num_trees * num_class (interleaved by iteration then class for multiclass)
  init_score?: number | number[];
}

export interface AdoptionRiskBundleJSON {
  version: string;
  feature_names: string[];
  tabular_features: string[];
  text_lexical_features: string[];
  tfidf: {
    vocab: Record<string, number>;
    idf: number[];
    ngram_range: [number, number];
    sublinear_tf: boolean;
    lowercase: boolean;
    svd_components: number[][]; // shape [16][V]
  };
  vision_pca: {
    mean: number[]; // length 128
    components: number[][]; // shape [16][128]
    fallback_vision_features: number[]; // length 29 (1 pawp + 12 attrs + 16 pca)
  };
  state_freq_map: Record<string, number>;
  default_state_freq: number;
  mixed_breed_ids: number[];
  multiclass_model: LightGBMModelJSON;
  binary_longstay_model: LightGBMModelJSON;
  calibration: {
    temperature: number;
    bias: number;
    iso_x?: number[];
    iso_y?: number[];
  };
  class_midpoints_days: number[]; // e.g., [0.5, 4, 18, 60, 150]
  feature_importance: { feature: string; gain: number }[];
  counterfactual_benchmarks: {
    action: string;
    delta_p_longstay: number;
    delta_days: number;
    note: string;
  }[];
  vet_cost_schedule: {
    key: string;
    label: string;
    rm: number;
    usd: number;
    category: string;
    description: string;
  }[];
  qwk_thresholds?: number[];
}

export interface PetProfileInput {
  name: string;
  type: 1 | 2; // 1=Dog, 2=Cat
  ageMonths: number;
  breed1IsMixed: boolean;
  hasBreed2: boolean;
  gender: 1 | 2 | 3; // 1=Male, 2=Female, 3=Mixed
  color1IsBlack: boolean;
  numColors: number;
  maturitySize: 1 | 2 | 3 | 4;
  furLength: 1 | 2 | 3;
  vaccinated: 1 | 2 | 3; // 1=Yes, 2=No, 3=Not Sure
  dewormed: 1 | 2 | 3;
  sterilized: 1 | 2 | 3;
  health: 1 | 2 | 3; // 1=Healthy, 2=Minor Injury, 3=Serious Injury
  quantity: number;
  feeRM: number;
  stateId: number;
  photoAmt: number;
  videoAmt: number;
  description: string;
  hasPhoto: boolean;
}

export interface CareMilestone {
  key: string;
  title: string;
  category: 'Medical' | 'Prevention' | 'Nutrition' | 'Visibility';
  rm: number;
  usd: number;
  why: string;
  priority: 'Urgent' | 'High' | 'Recommended';
  digitalChannel: string;
}

export interface AdoptionRiskOutput {
  probs5: number[]; // 5 classes: Same Day, 1-7d, 8-30d, 31-90d, >100d
  predictedClass: number;
  expectedDays: number;
  longStayProbRaw: number;
  longStayProbCalibrated: number;
  riskTier: 'Low' | 'Moderate' | 'High' | 'Critical';
  topDrivers: { label: string; impact: 'increases_risk' | 'reduces_risk'; detail: string }[];
  milestones: CareMilestone[];
  totalCareRM: number;
  totalCareUSD: number;
  features: number[];
}

export interface ShelterTwin {
  id: string;
  name: string;
  species: 'Dog' | 'Cat';
  ageMonths: number;
  state: string;
  breedLabel: string;
  colorLabel: string;
  vaccinated: number;
  dewormed: number;
  sterilized: number;
  health: number;
  feeRM: number;
  quantity: number;
  photoAmt: number;
  description: string;
  imageFile: string;
  adoptionSpeed: number;
  predictedLongStay: number;
  expectedDays: number;
  pawpularity: number;
  embedding: number[]; // 128-dim L2 normalized
  milestonesRM: number;
  credit: string;
}

export interface AntiBotBundleJSON {
  version: string;
  feature_names: string[];
  model_type: 'lightgbm' | 'logreg';
  lgbm_model?: LightGBMModelJSON;
  logreg?: { coef: number[]; intercept: number; mean: number[]; scale: number[] };
  threshold_review: number; // e.g., 1% FPR threshold
  threshold_block: number;
  calibration?: { temperature: number; bias: number };
  metrics: {
    roc_auc_cv: number;
    pr_auc_cv: number;
    recall_at_1fpr: number;
    ood_recall: number;
    rm_saved_per_1k: number;
  };
}

export interface AntiBotTelemetry {
  mean_iki_ms: number;
  std_iki_ms: number;
  iki_entropy: number;
  min_iki_ms: number;
  pointer_path_ratio: number;
  pointer_vel_cv: number;
  zero_pointer_events: number;
  dwell_mean_ms: number;
  actions_per_min: number;
  dup_hash_ratio: number;
  honeypot_triggered: number;
  attention_check_acc: number;
  referral_burst_score: number;
  viewport_anomaly: number;
}

export interface AntiBotResult {
  botProbability: number;
  verdict: 'Verified Human' | 'Step-Up Check' | 'Blocked Bot';
  reasons: string[];
}

export interface ImpactLedgerEntry {
  id: string;
  timestamp: string;
  stream: 'PawStudio FurCard' | 'RescueBoost Milestone' | 'PawQuest Sponsor Match';
  label: string;
  grossRM: number;
  shelterRM: number;
  platformRM: number;
  gatewayRM: number;
  recipient: string;
}
