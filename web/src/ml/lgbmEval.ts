import type { LightGBMModelJSON, LightGBMNode } from './types';

function evalTree(node: LightGBMNode, features: number[]): number {
  let cur: LightGBMNode = node;
  while (cur.leaf_value === undefined) {
    const featIdx = cur.split_feature ?? 0;
    const val = features[featIdx];
    const thr = cur.threshold ?? 0;
    const goLeft = Number.isNaN(val)
      ? Boolean(cur.default_left)
      : val <= thr;
    const next = goLeft ? cur.left_child : cur.right_child;
    if (!next) break;
    cur = next;
  }
  return cur.leaf_value ?? 0;
}

export function softmax(logits: number[]): number[] {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > max) max = logits[i];
  }
  const exps = logits.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

export function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

export function predictLightGBM(model: LightGBMModelJSON, features: number[]): number[] {
  const K = model.num_class;
  const scores = new Array<number>(K).fill(0);

  if (Array.isArray(model.init_score)) {
    for (let c = 0; c < K; c++) scores[c] = model.init_score[c] ?? 0;
  } else if (typeof model.init_score === 'number') {
    for (let c = 0; c < K; c++) scores[c] = model.init_score;
  }

  if (model.objective === 'multiclass') {
    for (let i = 0; i < model.trees.length; i++) {
      const c = i % K;
      scores[c] += evalTree(model.trees[i], features);
    }
    return softmax(scores);
  }

  // Binary
  for (let i = 0; i < model.trees.length; i++) {
    scores[0] += evalTree(model.trees[i], features);
  }
  return [sigmoid(scores[0])];
}
