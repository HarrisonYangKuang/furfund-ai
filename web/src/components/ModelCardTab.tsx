import { useMemo, useState } from 'react';
import {
  BarChart3,
  Cpu,
  ExternalLink,
  ShieldCheck,
  Wallet,
} from 'lucide-react';
import { KAGGLE_NB_URL, REPO_URL } from '../data/constants';
import type { ImpactLedgerEntry } from '../ml/types';

interface ModelCardTabProps {
  metricsSummary: Record<string, any> | null;
  unitEcon: Record<string, any> | null;
  ledger: ImpactLedgerEntry[];
}

export function ModelCardTab({ metricsSummary, unitEcon, ledger }: ModelCardTabProps) {
  const [mau, setMau] = useState(10000);
  const [cardConv, setCardConv] = useState(3.0);
  const [milestoneConv, setMilestoneConv] = useState(1.2);
  const [sponsorPoolPer1k, setSponsorPoolPer1k] = useState(40);
  const [useWorkersBackend, setUseWorkersBackend] = useState(false);

  const sim = useMemo(() => {
    const scale = mau / 1000;
    const cardGrossUSD = scale * (1000 * (cardConv / 100) * 2.8);
    const mileGrossUSD = scale * (1000 * (milestoneConv / 100) * 10.5);
    const sponsorUSD = scale * sponsorPoolPer1k;
    const grossTotalUSD = cardGrossUSD + mileGrossUSD + sponsorUSD;
    const gatewayFees = cardGrossUSD * 0.04 + mileGrossUSD * 0.03;
    const hostingPer1k = useWorkersBackend ? 0.08 : 0.0;
    const totalInfraUSD = hostingPer1k * scale;
    const netShelterUSD = Math.max(0, grossTotalUSD - gatewayFees - totalInfraUSD);
    const roiMultiple = totalInfraUSD > 0 ? netShelterUSD / totalInfraUSD : Infinity;
    return {
      cardGrossUSD,
      mileGrossUSD,
      sponsorUSD,
      grossTotalUSD,
      gatewayFees,
      hostingPer1k,
      totalInfraUSD,
      netShelterUSD,
      roiMultiple,
    };
  }, [mau, cardConv, milestoneConv, sponsorPoolPer1k, useWorkersBackend]);

  const totalSessionShelterRM = ledger.reduce((a, b) => a + b.shelterRM, 0);

  return (
    <div className="space-y-6">
      {/* Unit Economics Interactive Simulator */}
      <div className="glass-card rounded-3xl p-6">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-teal-600/15 px-3 py-1 text-xs font-bold text-teal-700">
              <Wallet className="h-3.5 w-3.5" />
              Budget Deployment · Near-Zero Operating Cost
            </div>
            <h2 className="mt-2 font-display text-3xl font-bold text-teal-950">
              Unit Economics &amp; Cost-per-1,000-MAU Simulator
            </h2>
            <p className="mt-1 text-sm text-ink-500">
              All 4 ML models execute client-side in WebAssembly/JS. Static CDN hosting costs <strong>$0.00 / 1,000 MAU</strong> (or optional Cloudflare Workers+D1 at <strong>$0.08 / 1,000 MAU</strong>).
            </p>
          </div>
          <button
            onClick={() => setUseWorkersBackend((v) => !v)}
            className={`rounded-2xl border px-4 py-2 text-xs font-bold transition ${
              useWorkersBackend
                ? 'border-teal-800 bg-teal-900 text-cream-50'
                : 'border-teal-900/15 bg-white text-teal-950'
            }`}
          >
            Mode: {useWorkersBackend ? 'Workers + D1 ($0.08/1k)' : 'Static Zero-Server ($0.00/1k)'}
          </button>
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-5">
            <div>
              <div className="flex justify-between text-xs font-bold">
                <span>Monthly Active Users (MAU)</span>
                <span className="font-mono text-teal-700">{mau.toLocaleString()}</span>
              </div>
              <input
                type="range"
                min={1000}
                max={100000}
                step={1000}
                value={mau}
                onChange={(e) => setMau(Number(e.target.value))}
                className="ff-slider mt-1.5 w-full"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs font-bold">
                <span>FurCard Conversion ($2.80 / RM12)</span>
                <span className="font-mono text-teal-700">{cardConv.toFixed(1)}%</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={8}
                step={0.1}
                value={cardConv}
                onChange={(e) => setCardConv(Number(e.target.value))}
                className="ff-slider mt-1.5 w-full"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs font-bold">
                <span>Care-Milestone Conv. ($10.50 / RM45)</span>
                <span className="font-mono text-teal-700">{milestoneConv.toFixed(1)}%</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={4}
                step={0.1}
                value={milestoneConv}
                onChange={(e) => setMilestoneConv(Number(e.target.value))}
                className="ff-slider mt-1.5 w-full"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs font-bold">
                <span>Sponsor-Match Pool / 1k MAU (USD)</span>
                <span className="font-mono text-teal-700">${sponsorPoolPer1k}</span>
              </div>
              <input
                type="range"
                min={0}
                max={150}
                step={5}
                value={sponsorPoolPer1k}
                onChange={(e) => setSponsorPoolPer1k(Number(e.target.value))}
                className="ff-slider mt-1.5 w-full"
              />
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2 lg:col-span-7">
            <div className="rounded-2xl bg-teal-900 p-5 text-cream-50">
              <div className="text-xs text-amber-400">Net Funds Raised / Month</div>
              <div className="mt-1 font-display text-4xl font-bold">
                ${sim.netShelterUSD.toLocaleString(undefined, { maximumFractionDigits: 0 })}
              </div>
              <div className="mt-1 text-xs text-cream-200/80">
                ~RM{(sim.netShelterUSD * 4.3).toLocaleString(undefined, { maximumFractionDigits: 0 })} / month net
              </div>
            </div>
            <div className="rounded-2xl bg-cream-200/70 p-5">
              <div className="text-xs font-semibold text-ink-500">Hosting + AI Inference Cost</div>
              <div className="mt-1 font-display text-4xl font-bold text-teal-950">
                ${sim.totalInfraUSD.toFixed(2)}
              </div>
              <div className="mt-1 text-xs font-semibold text-teal-700">
                ${sim.hostingPer1k.toFixed(2)} / 1k MAU ·{' '}
                {Number.isFinite(sim.roiMultiple) ? `${Math.round(sim.roiMultiple)}× return` : '∞ margin (zero cost)'}
              </div>
            </div>
            <div className="rounded-2xl border border-teal-900/10 bg-white p-4 text-xs sm:col-span-2">
              <div className="grid grid-cols-3 gap-2">
                <div>
                  <div className="text-ink-500">FurCards</div>
                  <div className="font-mono text-sm font-bold text-teal-950">${sim.cardGrossUSD.toFixed(0)}</div>
                </div>
                <div>
                  <div className="text-ink-500">Care Milestones</div>
                  <div className="font-mono text-sm font-bold text-teal-950">${sim.mileGrossUSD.toFixed(0)}</div>
                </div>
                <div>
                  <div className="text-ink-500">Sponsor Match</div>
                  <div className="font-mono text-sm font-bold text-teal-950">${sim.sponsorUSD.toFixed(0)}</div>
                </div>
              </div>
              {unitEcon?.scenarios && (
                <div className="mt-3 border-t border-teal-900/10 pt-2.5 text-[11px] text-ink-500">
                  <strong>Monte Carlo (10,000 trials / 1k MAU):</strong>{' '}
                  P10=${unitEcon.scenarios.p10_net_usd?.toFixed(0)} · P50=${unitEcon.scenarios.p50_net_usd?.toFixed(0)} · P90=${unitEcon.scenarios.p90_net_usd?.toFixed(0)}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* ML Validation Summary + Links */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="glass-card rounded-3xl p-6 lg:col-span-8">
          <div className="flex items-center gap-2 text-sm font-bold text-teal-950">
            <BarChart3 className="h-4 w-4 text-teal-700" />
            End-to-End Kaggle Validation Highlights (Zero Fake Metrics)
          </div>
          {metricsSummary ? (
            <div className="mt-4 grid gap-3 sm:grid-cols-2">
              <div className="rounded-2xl border border-teal-900/10 bg-white p-4 text-xs">
                <div className="font-bold text-teal-950">Model 1 · Vision Pawpularity (dHash GroupCV)</div>
                <div className="mt-2 space-y-1 font-mono text-[11px] text-ink-700">
                  <div>Baseline Mean RMSE: {metricsSummary.model1?.mean_rmse?.toFixed(2)}</div>
                  <div>Final Multi-Task RMSE: {metricsSummary.model1?.multitask_rmse?.toFixed(2)}</div>
                  <div>Spearman ρ: {metricsSummary.model1?.multitask_spearman?.toFixed(3)}</div>
                  <div>ONNX Parity MAE Diff: {metricsSummary.model1?.onnx_mae_diff?.toFixed(4)}</div>
                  <div>ONNX Size: {metricsSummary.model1?.onnx_size_mb?.toFixed(2)} MB</div>
                </div>
              </div>
              <div className="rounded-2xl border border-teal-900/10 bg-white p-4 text-xs">
                <div className="font-bold text-teal-950">Model 2 · Adoption Risk (RescuerID GroupKFold)</div>
                <div className="mt-2 space-y-1 font-mono text-[11px] text-ink-700">
                  <div>Tabular LGBM QWK: {metricsSummary.model2?.tab_qwk?.toFixed(4)}</div>
                  <div>Multi-Modal QWK: {metricsSummary.model2?.mm_qwk?.toFixed(4)}</div>
                  <div>Long-Stay AUROC: {metricsSummary.model2?.mm_longstay_auc?.toFixed(4)}</div>
                  <div>Naive-CV Leak Inflation: +{metricsSummary.model2?.leakage_gap_auc?.toFixed(4)} AUC</div>
                  <div>Calibrated ECE: {metricsSummary.model2?.ece_after?.toFixed(4)}</div>
                </div>
              </div>
              <div className="rounded-2xl border border-teal-900/10 bg-white p-4 text-xs">
                <div className="font-bold text-teal-950">Model 4 · Anti-Bot Guard (CV + OOD Bot)</div>
                <div className="mt-2 space-y-1 font-mono text-[11px] text-ink-700">
                  <div>ROC-AUC (5-fold): {metricsSummary.model4?.roc_auc_cv?.toFixed(4)}</div>
                  <div>Recall @ 1% FPR: {((metricsSummary.model4?.recall_at_1fpr || 0) * 100).toFixed(1)}%</div>
                  <div>Unseen OOD Bot Recall: {((metricsSummary.model4?.ood_recall || 0) * 100).toFixed(1)}%</div>
                  <div>Est. RM Saved / 1k: RM{metricsSummary.model4?.rm_saved_per_1k?.toFixed(0)}</div>
                </div>
              </div>
              <div className="rounded-2xl border border-teal-900/10 bg-white p-4 text-xs">
                <div className="font-bold text-teal-950">Open-Source &amp; License Compliance</div>
                <div className="mt-2 space-y-1 text-[11px] text-ink-700">
                  <div className="flex items-center gap-1.5"><ShieldCheck className="h-3.5 w-3.5 text-teal-600" /> Code License: MIT (commercial-safe)</div>
                  <div className="flex items-center gap-1.5"><Cpu className="h-3.5 w-3.5 text-teal-600" /> Backbone: MobileNetV3-Large (Apache 2.0)</div>
                  <div>Zero scraping · Zero CC BY-NC assets</div>
                  <div>All payments &amp; sponsors clearly simulated</div>
                </div>
              </div>
            </div>
          ) : (
            <p className="mt-3 text-xs text-ink-500">Metrics JSON loading…</p>
          )}

          <div className="mt-5 flex flex-wrap gap-3">
            <a
              href={KAGGLE_NB_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-xl bg-teal-900 px-4 py-2 text-xs font-bold text-cream-50 hover:bg-teal-800"
            >
              Open Public Kaggle Notebook <ExternalLink className="h-3.5 w-3.5" />
            </a>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-xl border border-teal-900/15 bg-white px-4 py-2 text-xs font-bold text-teal-950 hover:bg-cream-100"
            >
              Open MIT GitHub Repo <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>

        {/* Live Session Impact Ledger */}
        <div className="glass-card rounded-3xl p-6 lg:col-span-4">
          <h3 className="text-sm font-bold text-teal-950">Session Impact Ledger (Simulated)</h3>
          <div className="mt-2 rounded-2xl bg-amber-400/20 px-4 py-3">
            <div className="text-[11px] font-semibold text-amber-600">Net Routed This Session</div>
            <div className="font-display text-3xl font-bold text-teal-950">
              RM{totalSessionShelterRM.toFixed(2)}
            </div>
          </div>
          <div className="mt-3 max-h-56 space-y-2 overflow-y-auto pr-1">
            {ledger.length === 0 ? (
              <p className="text-xs text-ink-500">
                Try unlocking a FurCard, funding a Vet Milestone, or voting in PawQuest to see live ledger entries here.
              </p>
            ) : (
              ledger.map((e) => (
                <div key={e.id} className="rounded-xl border border-teal-900/10 bg-white p-2.5 text-[11px]">
                  <div className="flex justify-between font-bold text-teal-950">
                    <span>{e.stream}</span>
                    <span className="font-mono text-teal-700">+RM{e.shelterRM.toFixed(2)}</span>
                  </div>
                  <div className="text-ink-500">{e.label} · {e.timestamp}</div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Diagnostic Validation Gallery (Real Exported Kaggle/Colab Plots) */}
      <div className="glass-card rounded-3xl p-6">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="font-display text-2xl font-bold text-teal-950">
              Validation Evidence Gallery
            </h3>
            <p className="mt-0.5 text-xs text-ink-500">
              Generated directly from our end-to-end training notebook — zero hand-drawn or mocked charts.
            </p>
          </div>
        </div>
        <div className="mt-5 grid gap-5 md:grid-cols-2">
          {[
            { file: 'fig1_pawpularity_eval.png', title: 'Model 1: dHash-Grouped CV & Calibration' },
            { file: 'fig2_adoption_ablation_leakage.png', title: 'Model 2: Ablation Ladder & Rescuer-Leakage Audit' },
            { file: 'fig3_calibration_fairness.png', title: 'Model 2: Reliability Diagram & Subgroup Equity' },
            { file: 'fig4_counterfactual_uplift.png', title: 'Model 3: Observational Counterfactual Uplift' },
            { file: 'fig5_antibot_roc_ood.png', title: 'Model 4: Anti-Bot ROC & Unseen OOD Recall' },
            { file: 'fig6_unit_economics_mc.png', title: 'Unit Economics: 10,000-Trial Monte Carlo & Cost Comparison' },
          ].map((fig) => (
            <figure
              key={fig.file}
              className="overflow-hidden rounded-2xl border border-teal-900/10 bg-white p-2.5"
            >
              <img
                src={`${import.meta.env.BASE_URL}figures/${fig.file}`}
                alt={fig.title}
                className="w-full rounded-xl object-contain"
                loading="lazy"
              />
              <figcaption className="mt-2 px-1 text-xs font-bold text-teal-950">
                {fig.title}
              </figcaption>
            </figure>
          ))}
        </div>
      </div>
    </div>
  );
}
