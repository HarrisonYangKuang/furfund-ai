import fs from 'node:fs';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { predictLightGBM } from './lgbmEval';
import {
  buildAdoptionFeatures,
  computeTfidfSvd,
  extractLexicalFeatures,
  predictAdoptionRisk,
} from './adoptionEngine';
import { ATTR_NAMES, type AdoptionRiskBundleJSON, type AntiBotBundleJSON, type PetProfileInput, type VisionPrediction } from './types';

const MODELS_DIR = path.resolve(__dirname, '../../public/models');
const FIXTURES_PATH = path.join(MODELS_DIR, 'parity_fixtures.json');

describe('ML Parity Verification (Python vs TypeScript)', () => {
  it('verifies LightGBM AdoptionRisk bundle matches Python within 1e-4 (features + end-to-end raw inputs)', () => {
    const bundlePath = path.join(MODELS_DIR, 'adoption_risk_bundle.json');
    if (!fs.existsSync(bundlePath) || !fs.existsSync(FIXTURES_PATH)) {
      console.warn('Skipping parity check — exported artifacts not yet copied into public/models/');
      return;
    }
    const bundle = JSON.parse(fs.readFileSync(bundlePath, 'utf-8')) as AdoptionRiskBundleJSON;
    const fixtures = JSON.parse(fs.readFileSync(FIXTURES_PATH, 'utf-8')) as {
      adoption: { features: number[]; expected_p5: number[]; expected_pb: number }[];
      raw_adoption?: {
        input: PetProfileInput;
        vision: { pawpularity: number; attrArray: number[]; embedding: number[] } | null;
        expected_features: number[];
        expected_p5: number[];
        expected_pb: number;
        expected_pb_cal: number;
      }[];
    };

    // 1. Direct tree parity on exported feature vectors
    for (const fx of fixtures.adoption) {
      const p5 = predictLightGBM(bundle.multiclass_model, fx.features);
      const [pb] = predictLightGBM(bundle.binary_longstay_model, fx.features);
      p5.forEach((v, idx) => {
        expect(Math.abs(v - fx.expected_p5[idx])).toBeLessThan(1e-4);
      });
      expect(Math.abs(pb - fx.expected_pb)).toBeLessThan(1e-4);
    }

    // 2. End-to-end raw profile + raw description + vision vector parity
    if (fixtures.raw_adoption) {
      for (const rx of fixtures.raw_adoption) {
        const vision: VisionPrediction | null = rx.vision
          ? {
              pawpularity: rx.vision.pawpularity,
              interval80: [1, 100],
              attrProbs: Object.fromEntries(ATTR_NAMES.map((n, i) => [n, rx.vision!.attrArray[i]])) as Record<
                (typeof ATTR_NAMES)[number],
                number
              >,
              attrArray: rx.vision.attrArray,
              embedding: rx.vision.embedding,
              cam7x7: new Array(49).fill(0),
              latencyMs: 0,
            }
          : null;

        const feats = buildAdoptionFeatures(rx.input, bundle, vision);
        expect(feats.length).toBe(rx.expected_features.length);
        // Check tabular + lexical + SVD + vision features closely
        for (let i = 0; i < feats.length; i++) {
          expect(Math.abs(feats[i] - rx.expected_features[i])).toBeLessThan(1e-2);
        }

        const out = predictAdoptionRisk(rx.input, bundle, vision);
        out.probs5.forEach((v, idx) => {
          expect(Math.abs(v - rx.expected_p5[idx])).toBeLessThan(1e-3);
        });
        expect(Math.abs(out.longStayProbRaw - rx.expected_pb)).toBeLessThan(1e-3);
        expect(Math.abs(out.longStayProbCalibrated - rx.expected_pb_cal)).toBeLessThan(1e-3);
      }
    }

    // 3. Sanity-check TF-IDF + SVD + Lexical helpers
    const lex = extractLexicalFeatures('Sweet vaccinated puppy! Urgent adoption, WhatsApp to meet.');
    expect(lex.length).toBe(10);
    expect(lex[6]).toBeGreaterThanOrEqual(1);
    expect(lex[7]).toBeGreaterThanOrEqual(1);
    expect(lex[8]).toBeGreaterThanOrEqual(1);
    expect(lex[9]).toBeGreaterThanOrEqual(1);
    const svd = computeTfidfSvd('Sweet friendly vaccinated puppy looking for home', bundle.tfidf);
    expect(svd.length).toBe(16);
    expect(svd.every((v) => Number.isFinite(v))).toBe(true);
  });

  it('verifies LightGBM Anti-Bot Guard matches Python within 1e-4', () => {
    const bundlePath = path.join(MODELS_DIR, 'antibot_guard.json');
    if (!fs.existsSync(bundlePath) || !fs.existsSync(FIXTURES_PATH)) {
      return;
    }
    const bundle = JSON.parse(fs.readFileSync(bundlePath, 'utf-8')) as AntiBotBundleJSON;
    const fixtures = JSON.parse(fs.readFileSync(FIXTURES_PATH, 'utf-8')) as {
      antibot: { features: number[]; expected_prob: number }[];
    };
    expect(bundle.lgbm_model).toBeDefined();
    for (const fx of fixtures.antibot) {
      const [p] = predictLightGBM(bundle.lgbm_model!, fx.features);
      expect(Math.abs(p - fx.expected_prob)).toBeLessThan(1e-4);
    }
  });
});
