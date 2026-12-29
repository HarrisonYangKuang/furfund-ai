import { predictLightGBM, sigmoid } from './lgbmEval';
import type { AntiBotBundleJSON, AntiBotResult, AntiBotTelemetry } from './types';

export const ANTIBOT_FEATURES: (keyof AntiBotTelemetry)[] = [
  'mean_iki_ms',
  'std_iki_ms',
  'iki_entropy',
  'min_iki_ms',
  'pointer_path_ratio',
  'pointer_vel_cv',
  'zero_pointer_events',
  'dwell_mean_ms',
  'actions_per_min',
  'dup_hash_ratio',
  'honeypot_triggered',
  'attention_check_acc',
  'referral_burst_score',
  'viewport_anomaly',
];

export function evaluateAntiBot(
  telemetry: AntiBotTelemetry,
  bundle: AntiBotBundleJSON
): AntiBotResult {
  const feats = ANTIBOT_FEATURES.map((k) => Number(telemetry[k] ?? 0));
  let prob = 0;

  if (bundle.model_type === 'lightgbm' && bundle.lgbm_model) {
    prob = predictLightGBM(bundle.lgbm_model, feats)[0];
  } else if (bundle.logreg) {
    const { coef, intercept, mean, scale } = bundle.logreg;
    let z = intercept;
    for (let i = 0; i < feats.length; i++) {
      const s = scale[i] || 1;
      z += ((feats[i] - (mean[i] || 0)) / s) * (coef[i] || 0);
    }
    prob = sigmoid(z);
  }

  const reasons: string[] = [];
  if (telemetry.honeypot_triggered > 0.5) reasons.push('Hidden honeypot field triggered');
  if (telemetry.zero_pointer_events > 0.5) reasons.push('Zero pointer trajectory events (headless pattern)');
  if (telemetry.mean_iki_ms < 450 || telemetry.actions_per_min > 45)
    reasons.push(`Superhuman cadence (${telemetry.actions_per_min.toFixed(0)} actions/min)`);
  if (telemetry.iki_entropy < 1.1) reasons.push('Low inter-click timing entropy (scripted rhythm)');
  if (telemetry.pointer_path_ratio < 1.03 && telemetry.zero_pointer_events < 0.5)
    reasons.push('Unnaturally straight pointer path');
  if (telemetry.dup_hash_ratio > 0.35) reasons.push('Elevated duplicate image hash ratio');
  if (telemetry.attention_check_acc < 0.65) reasons.push('Failed quality attention checks');
  if (telemetry.referral_burst_score > 0.6) reasons.push('Synchronized referral burst detected');

  let verdict: AntiBotResult['verdict'] = 'Verified Human';
  if (prob >= bundle.threshold_block || telemetry.honeypot_triggered > 0.5) {
    verdict = 'Blocked Bot';
  } else if (prob >= bundle.threshold_review) {
    verdict = 'Step-Up Check';
  }

  return { botProbability: prob, verdict, reasons };
}

export class SessionTelemetryCollector {
  private clickTimes: number[] = [];
  private dwellTimes: number[] = [];
  private pointerPts: { x: number; y: number; t: number }[] = [];
  private lastActionTs = Date.now();
  public honeypotTriggered = 0;
  public attentionPassed = 0;
  public attentionTotal = 0;
  public dupHashCount = 0;
  public totalUploads = 0;

  recordPointer(x: number, y: number) {
    const now = performance.now();
    const last = this.pointerPts[this.pointerPts.length - 1];
    if (!last || now - last.t > 24) {
      this.pointerPts.push({ x, y, t: now });
      if (this.pointerPts.length > 240) this.pointerPts.shift();
    }
  }

  recordAction(isAttentionCorrect?: boolean) {
    const now = Date.now();
    const delta = Math.max(40, now - this.lastActionTs);
    this.clickTimes.push(now);
    this.dwellTimes.push(Math.min(delta, 30000));
    this.lastActionTs = now;
    if (typeof isAttentionCorrect === 'boolean') {
      this.attentionTotal++;
      if (isAttentionCorrect) this.attentionPassed++;
    }
  }

  buildTelemetry(): AntiBotTelemetry {
    const ikis: number[] = [];
    for (let i = 1; i < this.clickTimes.length; i++) {
      ikis.push(Math.max(20, this.clickTimes[i] - this.clickTimes[i - 1]));
    }
    const meanIki =
      ikis.length > 0 ? ikis.reduce((a, b) => a + b, 0) / ikis.length : 3800;
    const varIki =
      ikis.length > 1
        ? ikis.reduce((a, b) => a + (b - meanIki) ** 2, 0) / ikis.length
        : 1200 ** 2;
    const stdIki = Math.sqrt(varIki);
    const minIki = ikis.length > 0 ? Math.min(...ikis) : 1400;

    // Shannon entropy over 8 log-spaced timing bins
    const bins = new Array<number>(8).fill(0);
    if (ikis.length > 0) {
      for (const v of ikis) {
        const b = Math.min(7, Math.max(0, Math.floor((Math.log10(v + 1) - 1.5) * 2.5)));
        bins[b]++;
      }
    }
    let entropy = 1.85;
    if (ikis.length >= 3) {
      entropy = 0;
      for (const c of bins) {
        if (c > 0) {
          const p = c / ikis.length;
          entropy -= p * Math.log2(p);
        }
      }
    }

    // Pointer curvature & velocity CV
    let pathLen = 0;
    let directLen = 0;
    const vels: number[] = [];
    if (this.pointerPts.length >= 4) {
      const first = this.pointerPts[0];
      const last = this.pointerPts[this.pointerPts.length - 1];
      directLen = Math.hypot(last.x - first.x, last.y - first.y);
      for (let i = 1; i < this.pointerPts.length; i++) {
        const a = this.pointerPts[i - 1];
        const b = this.pointerPts[i];
        const d = Math.hypot(b.x - a.x, b.y - a.y);
        const dt = Math.max(1, b.t - a.t);
        pathLen += d;
        vels.push(d / dt);
      }
    }
    const zeroPtr = this.pointerPts.length < 3 ? 1 : 0;
    const pathRatio = zeroPtr ? 1.0 : Math.min(4.5, Math.max(1.0, pathLen / Math.max(1, directLen)));
    const meanVel = vels.length ? vels.reduce((a, b) => a + b, 0) / vels.length : 0.8;
    const velStd =
      vels.length > 1
        ? Math.sqrt(vels.reduce((a, b) => a + (b - meanVel) ** 2, 0) / vels.length)
        : 0.45;
    const velCv = zeroPtr ? 0 : Math.min(3, velStd / Math.max(0.01, meanVel));

    const dwellMean =
      this.dwellTimes.length > 0
        ? this.dwellTimes.reduce((a, b) => a + b, 0) / this.dwellTimes.length
        : 3200;
    const elapsedMin = Math.max(
      0.25,
      this.clickTimes.length >= 2
        ? (this.clickTimes[this.clickTimes.length - 1] - this.clickTimes[0]) / 60000
        : 0.5
    );
    const apm = this.clickTimes.length > 0 ? this.clickTimes.length / elapsedMin : 10;

    return {
      mean_iki_ms: meanIki,
      std_iki_ms: stdIki,
      iki_entropy: entropy,
      min_iki_ms: minIki,
      pointer_path_ratio: pathRatio,
      pointer_vel_cv: velCv,
      zero_pointer_events: zeroPtr,
      dwell_mean_ms: dwellMean,
      actions_per_min: Math.min(180, apm),
      dup_hash_ratio: this.totalUploads > 0 ? this.dupHashCount / this.totalUploads : 0,
      honeypot_triggered: this.honeypotTriggered,
      attention_check_acc:
        this.attentionTotal > 0 ? this.attentionPassed / this.attentionTotal : 0.92,
      referral_burst_score: 0.08,
      viewport_anomaly: 0,
    };
  }
}

export const BOT_ATTACK_PRESETS: Record<string, { label: string; desc: string; telemetry: AntiBotTelemetry }> = {
  rapid_clicker: {
    label: 'Rapid Clicker Script',
    desc: 'Automated DOM clicker draining sponsor match pool at 140 actions/min',
    telemetry: {
      mean_iki_ms: 210,
      std_iki_ms: 35,
      iki_entropy: 0.42,
      min_iki_ms: 140,
      pointer_path_ratio: 1.0,
      pointer_vel_cv: 0.03,
      zero_pointer_events: 1,
      dwell_mean_ms: 180,
      actions_per_min: 142,
      dup_hash_ratio: 0.12,
      honeypot_triggered: 0,
      attention_check_acc: 0.45,
      referral_burst_score: 0.72,
      viewport_anomaly: 1,
    },
  },
  uniform_jitter: {
    label: 'Uniform-Jitter Bot',
    desc: 'Bot adding naive random sleep(1.1s..1.4s) to evade fixed-rate limits',
    telemetry: {
      mean_iki_ms: 1240,
      std_iki_ms: 92,
      iki_entropy: 0.88,
      min_iki_ms: 1080,
      pointer_path_ratio: 1.01,
      pointer_vel_cv: 0.08,
      zero_pointer_events: 0,
      dwell_mean_ms: 950,
      actions_per_min: 48,
      dup_hash_ratio: 0.25,
      honeypot_triggered: 0,
      attention_check_acc: 0.5,
      referral_burst_score: 0.55,
      viewport_anomaly: 0,
    },
  },
  stealth_ood: {
    label: 'Stealth OOD Bot',
    desc: 'Unseen 6th-archetype slow bot with synthetic linear-noise pointer motion',
    telemetry: {
      mean_iki_ms: 2600,
      std_iki_ms: 420,
      iki_entropy: 1.18,
      min_iki_ms: 1800,
      pointer_path_ratio: 1.04,
      pointer_vel_cv: 0.14,
      zero_pointer_events: 0,
      dwell_mean_ms: 2100,
      actions_per_min: 22,
      dup_hash_ratio: 0.48,
      honeypot_triggered: 0,
      attention_check_acc: 0.52,
      referral_burst_score: 0.68,
      viewport_anomaly: 1,
    },
  },
};
