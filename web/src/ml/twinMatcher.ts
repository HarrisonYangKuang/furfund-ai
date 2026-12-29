import type { ShelterTwin } from './types';

export interface TwinMatch {
  twin: ShelterTwin;
  similarity: number; // 0..100 display pct
  rawCosine: number;
  rationale: string;
}

function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-9 ? dot / denom : 0;
}

export function matchShelterTwins(
  queryEmbedding: number[],
  twins: ShelterTwin[],
  topK = 3
): TwinMatch[] {
  const scored = twins.map((twin) => {
    const cos = cosineSimilarity(queryEmbedding, twin.embedding);
    // Rescale cosine similarity into intuitive 60-99% visual match range
    const pct = Math.round(Math.max(45, Math.min(99, 50 + cos * 50)));
    const gaps: string[] = [];
    if (twin.vaccinated !== 1) gaps.push('needs vaccine');
    if (twin.sterilized !== 1) gaps.push('needs sterilization');
    if (twin.health !== 1) gaps.push('medical care');
    const gapText = gaps.length ? gaps.join(', ') : 'extended shelter stay';
    const rationale = `${pct}% visual match via 128-d MobileNetV3 embedding · ${twin.species} in ${twin.state} · ${gapText}`;
    return { twin, similarity: pct, rawCosine: cos, rationale };
  });

  scored.sort((a, b) => b.rawCosine - a.rawCosine);
  return scored.slice(0, topK);
}
