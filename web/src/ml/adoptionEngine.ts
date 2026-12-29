import { predictLightGBM, sigmoid } from './lgbmEval';
import type {
  AdoptionRiskBundleJSON,
  AdoptionRiskOutput,
  CareMilestone,
  PetProfileInput,
  VisionPrediction,
} from './types';

const MEDICAL_KW = ['vaccin', 'deworm', 'steril', 'neuter', 'spay', 'vet', 'clinic', 'medic', 'injur', 'sick', 'fungus', 'tick', 'flea', 'health', 'checkup', 'treatment'];
const URGENCY_KW = ['urgent', 'asap', 'immediately', 'abandon', 'stray', 'rescue', 'deadline', 'emergency', 'help', 'save', 'homeless', 'pound', 'shelter', 'critical'];
const WARMTH_KW = ['sweet', 'gentle', 'friendly', 'playful', 'loving', 'loyal', 'affection', 'cuddly', 'calm', 'cute', 'smart', 'obedient', 'happy', 'active', 'adorable', 'manja'];
const CONTACT_KW = ['whatsapp', 'call', 'sms', 'pm', 'message', 'contact', 'email', 'http', 'www', 'adopt', 'fee', 'view', 'meet', 'location', 'kl', 'selangor', 'penang'];

function countKeywordHits(textLower: string, words: string[]): number {
  let hits = 0;
  for (const w of words) {
    if (textLower.includes(w)) hits++;
  }
  return hits;
}

export function extractLexicalFeatures(description: string): number[] {
  const clean = (description || '').trim();
  const lower = clean.toLowerCase();
  const chars = clean.length;
  const words = clean.length > 0 ? clean.split(/\s+/).filter(Boolean) : [];
  const wordLen = words.length;
  const hasDesc = chars > 0 ? 1 : 0;
  const avgWordLen = wordLen > 0 ? words.reduce((a, w) => a + w.length, 0) / wordLen : 0;
  const excl = (clean.match(/!/g) || []).length;
  let upperCnt = 0;
  let alphaCnt = 0;
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (/[A-Za-z]/.test(ch)) {
      alphaCnt++;
      if (ch >= 'A' && ch <= 'Z') upperCnt++;
    }
  }
  const upperRatio = alphaCnt > 0 ? upperCnt / alphaCnt : 0;
  const medHits = countKeywordHits(lower, MEDICAL_KW);
  const urgHits = countKeywordHits(lower, URGENCY_KW);
  const warmHits = countKeywordHits(lower, WARMTH_KW);
  const ctaHits = countKeywordHits(lower, CONTACT_KW);

  return [
    chars,
    wordLen,
    hasDesc,
    avgWordLen,
    excl,
    upperRatio,
    medHits,
    urgHits,
    warmHits,
    ctaHits,
  ];
}

// Mirrors sklearn TfidfVectorizer(token_pattern=r"(?u)\b\w\w+\b", ngram_range=(1,2), sublinear_tf=True, norm='l2')
export function computeTfidfSvd(
  text: string,
  tfidf: AdoptionRiskBundleJSON['tfidf']
): number[] {
  const nComp = tfidf.svd_components.length;
  if (!text || !text.trim()) return new Array<number>(nComp).fill(0);

  const tokens = text.toLowerCase().match(/[a-z0-9_]{2,}/g) || [];
  const counts = new Map<number, number>();
  const vocab = tfidf.vocab;

  // Unigrams
  for (let i = 0; i < tokens.length; i++) {
    const idx = vocab[tokens[i]];
    if (idx !== undefined) counts.set(idx, (counts.get(idx) || 0) + 1);
    // Bigrams
    if (i + 1 < tokens.length) {
      const bi = `${tokens[i]} ${tokens[i + 1]}`;
      const bidx = vocab[bi];
      if (bidx !== undefined) counts.set(bidx, (counts.get(bidx) || 0) + 1);
    }
  }

  if (counts.size === 0) return new Array<number>(nComp).fill(0);

  let normSq = 0;
  const weighted = new Map<number, number>();
  for (const [idx, c] of counts.entries()) {
    const tf = tfidf.sublinear_tf ? 1 + Math.log(c) : c;
    const w = tf * (tfidf.idf[idx] ?? 1);
    weighted.set(idx, w);
    normSq += w * w;
  }
  const norm = Math.sqrt(normSq) || 1;

  const out = new Array<number>(nComp).fill(0);
  for (let k = 0; k < nComp; k++) {
    const row = tfidf.svd_components[k];
    let dot = 0;
    for (const [idx, w] of weighted.entries()) {
      dot += (w / norm) * (row[idx] ?? 0);
    }
    out[k] = dot;
  }
  return out;
}

export function buildAdoptionFeatures(
  input: PetProfileInput,
  bundle: AdoptionRiskBundleJSON,
  vision?: VisionPrediction | null
): number[] {
  const age = Math.max(0, Number(input.ageMonths) || 0);
  const qty = Math.max(1, Number(input.quantity) || 1);
  const fee = Math.max(0, Number(input.feeRM) || 0);
  const stateFreq = bundle.state_freq_map[String(input.stateId)] ?? bundle.default_state_freq;
  const medGaps =
    (input.vaccinated !== 1 ? 1 : 0) +
    (input.dewormed !== 1 ? 1 : 0) +
    (input.sterilized !== 1 ? 1 : 0) +
    (input.health !== 1 ? 1 : 0);

  // Must match exact Python TABULAR_FEATURES order (24 features)
  const tabular = [
    input.type,
    age,
    Math.log1p(age),
    age <= 3 ? 1 : 0,
    age >= 60 ? 1 : 0,
    input.breed1IsMixed ? 1 : 0,
    input.hasBreed2 ? 1 : 0,
    input.gender,
    input.color1IsBlack ? 1 : 0,
    Math.max(1, input.numColors),
    input.maturitySize,
    input.furLength,
    input.vaccinated,
    input.dewormed,
    input.sterilized,
    input.health,
    qty,
    Math.log1p(qty),
    fee,
    fee > 0 ? 1 : 0,
    stateFreq,
    Math.max(0, input.photoAmt),
    Math.max(0, input.videoAmt),
    medGaps,
  ];

  // Text (10 lexical + 16 SVD = 26 features)
  const lexical = extractLexicalFeatures(input.description);
  const svd = computeTfidfSvd(input.description, bundle.tfidf);

  // Vision (1 pawp + 12 attrs + 16 PCA = 29 features)
  let visFeatures: number[];
  if (vision && input.hasPhoto) {
    const centered = vision.embedding.map((v, i) => v - (bundle.vision_pca.mean[i] ?? 0));
    const pca = bundle.vision_pca.components.map((row) => {
      let s = 0;
      for (let i = 0; i < row.length; i++) s += row[i] * (centered[i] ?? 0);
      return s;
    });
    visFeatures = [vision.pawpularity, ...vision.attrArray, ...pca];
  } else {
    visFeatures = [...bundle.vision_pca.fallback_vision_features];
  }

  return [...tabular, ...lexical, ...svd, ...visFeatures];
}

function calibrateProb(rawProb: number, cal: AdoptionRiskBundleJSON['calibration']): number {
  const eps = 1e-6;
  const p = Math.min(1 - eps, Math.max(eps, rawProb));
  const logit = Math.log(p / (1 - p));
  return sigmoid(logit / (cal.temperature || 1) + (cal.bias || 0));
}

export function generateCareMilestones(
  input: PetProfileInput,
  longStayProb: number
): CareMilestone[] {
  const qty = Math.max(1, input.quantity);
  const isDog = input.type === 1;
  const milestones: CareMilestone[] = [];

  if (input.health !== 1) {
    const mult = input.health === 3 ? 2.2 : 1.0;
    const rm = Math.round(150 * mult);
    milestones.push({
      key: 'medical_triage',
      title: input.health === 3 ? 'Urgent Vet Stabilisation Voucher' : 'Minor Injury Vet Care Voucher',
      category: 'Medical',
      rm,
      usd: +(rm / 4.3).toFixed(2),
      why: 'Injured profiles face sharply higher long-stay risk without funded vet care.',
      priority: 'Urgent',
      digitalChannel: 'Direct partner clinic e-invoice (no cash to middlemen)',
    });
  }
  if (input.dewormed !== 1) {
    const rm = 25 * Math.min(qty, 4);
    milestones.push({
      key: 'deworming',
      title: `Deworming Course (${qty > 1 ? `×${Math.min(qty, 4)}` : '1 pet'})`,
      category: 'Prevention',
      rm,
      usd: +(rm / 4.3).toFixed(2),
      why: 'First-step baseline wellness check reassuring adopters of safe home intake.',
      priority: 'High',
      digitalChannel: 'Digital vet clinic voucher redeemable by verified rescuer',
    });
  }
  if (input.vaccinated !== 1) {
    const rm = 60 * Math.min(qty, 4);
    milestones.push({
      key: 'vaccination',
      title: `Core Vaccination Package (${qty > 1 ? `×${Math.min(qty, 4)}` : '1 pet'})`,
      category: 'Prevention',
      rm,
      usd: +(rm / 4.3).toFixed(2),
      why: 'Core vaccination lowers uncertainty for family adopters and reduces shelter outbreaks.',
      priority: 'Urgent',
      digitalChannel: 'Direct clinic e-voucher with digital stamp update',
    });
  }
  if (input.sterilized !== 1 && input.ageMonths >= 4) {
    const unit = isDog ? (input.maturitySize >= 3 ? 260 : 220) : 120;
    const rm = unit * Math.min(qty, 2);
    milestones.push({
      key: 'sterilization',
      title: `${isDog ? 'Dog' : 'Cat'} Spay / Neuter Subsidy`,
      category: 'Medical',
      rm,
      usd: +(rm / 4.3).toFixed(2),
      why: 'Unsterilized adults are penalized in adopter screening; sterilization is the highest-impact permanent welfare action.',
      priority: input.ageMonths >= 12 ? 'Urgent' : 'High',
      digitalChannel: 'Direct partner clinic surgical slot credit',
    });
  }
  if (longStayProb >= 0.25 || milestones.length === 0) {
    const rm = 45;
    milestones.push({
      key: 'food_credit',
      title: '30-Day Digital Food & Litter Credit',
      category: 'Nutrition',
      rm,
      usd: +(rm / 4.3).toFixed(2),
      why: 'Sustains day-to-day care during extended shelter stays without physical warehousing.',
      priority: 'Recommended',
      digitalChannel: 'E-voucher redeemable at partner Malaysian pet stores',
    });
  }
  return milestones;
}

export function predictAdoptionRisk(
  input: PetProfileInput,
  bundle: AdoptionRiskBundleJSON,
  vision?: VisionPrediction | null
): AdoptionRiskOutput {
  const features = buildAdoptionFeatures(input, bundle, vision);
  const probs5 = predictLightGBM(bundle.multiclass_model, features);
  const [longStayProbRaw] = predictLightGBM(bundle.binary_longstay_model, features);
  const longStayProbCalibrated = calibrateProb(longStayProbRaw, bundle.calibration);

  const midpoints = bundle.class_midpoints_days || [0.5, 4, 18, 60, 150];
  let expectedDays = 0;
  let predictedClass = 0;
  let bestP = -1;
  for (let i = 0; i < probs5.length; i++) {
    expectedDays += probs5[i] * (midpoints[i] ?? 30);
    if (probs5[i] > bestP) {
      bestP = probs5[i];
      predictedClass = i;
    }
  }

  let riskTier: AdoptionRiskOutput['riskTier'] = 'Low';
  if (longStayProbCalibrated >= 0.45) riskTier = 'Critical';
  else if (longStayProbCalibrated >= 0.32) riskTier = 'High';
  else if (longStayProbCalibrated >= 0.2) riskTier = 'Moderate';

  const topDrivers: AdoptionRiskOutput['topDrivers'] = [];
  if (input.ageMonths >= 24) {
    topDrivers.push({
      label: `Adult/Senior age (${input.ageMonths}m)`,
      impact: 'increases_risk',
      detail: 'Older animals wait significantly longer than puppies/kittens in PetFinder.my history.',
    });
  } else if (input.ageMonths <= 3) {
    topDrivers.push({
      label: `Juvenile (${input.ageMonths}m)`,
      impact: 'reduces_risk',
      detail: 'Puppies and kittens convert much faster on adoption portals.',
    });
  }
  if (input.vaccinated !== 1 || input.dewormed !== 1 || input.sterilized !== 1) {
    const missing = [
      input.vaccinated !== 1 ? 'Vaccination' : null,
      input.dewormed !== 1 ? 'Deworming' : null,
      input.sterilized !== 1 ? 'Sterilization' : null,
    ].filter(Boolean);
    topDrivers.push({
      label: `Care gaps: ${missing.join(', ')}`,
      impact: 'increases_risk',
      detail: 'Incomplete preventive care lowers adopter confidence and raises shelter cost.',
    });
  } else {
    topDrivers.push({
      label: 'Fully vaccinated, dewormed & sterilized',
      impact: 'reduces_risk',
      detail: 'Complete medical readiness accelerates adopter decisions.',
    });
  }
  if (vision && input.hasPhoto) {
    if (vision.pawpularity >= 45) {
      topDrivers.push({
        label: `Strong hero photo (${vision.pawpularity.toFixed(0)}/100)`,
        impact: 'reduces_risk',
        detail: 'High visual Pawpularity drives stronger initial page engagement.',
      });
    } else {
      topDrivers.push({
        label: `Low hero photo score (${vision.pawpularity.toFixed(0)}/100)`,
        impact: 'increases_risk',
        detail: 'Try AI Smart-Crop in PawStudio to improve framing & visual appeal.',
      });
    }
  }
  if (input.description.trim().length < 80) {
    topDrivers.push({
      label: 'Short listing description (<80 chars)',
      impact: 'increases_risk',
      detail: 'Clear temperament & health notes help adopters picture living with the pet.',
    });
  }
  if (input.breed1IsMixed) {
    topDrivers.push({
      label: 'Mixed / Kampung heritage',
      impact: 'increases_risk',
      detail: 'Mixed-breed strays historically face higher >100-day stay rates than purebred listings.',
    });
  }

  const milestones = generateCareMilestones(input, longStayProbCalibrated);
  const totalCareRM = milestones.reduce((a, m) => a + m.rm, 0);
  const totalCareUSD = +milestones.reduce((a, m) => a + m.usd, 0).toFixed(2);

  return {
    probs5,
    predictedClass,
    expectedDays,
    longStayProbRaw,
    longStayProbCalibrated,
    riskTier,
    topDrivers: topDrivers.slice(0, 5),
    milestones,
    totalCareRM,
    totalCareUSD,
    features,
  };
}
