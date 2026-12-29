import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Bot,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trophy,
  Zap,
} from 'lucide-react';
import {
  BOT_ATTACK_PRESETS,
  SessionTelemetryCollector,
  evaluateAntiBot,
} from '../ml/antiBotEngine';
import type {
  AntiBotBundleJSON,
  ImpactLedgerEntry,
  ShelterTwin,
} from '../ml/types';

interface PawQuestTabProps {
  twins: ShelterTwin[];
  antiBotBundle: AntiBotBundleJSON | null;
  onAddLedger: (entry: ImpactLedgerEntry) => void;
}

export function PawQuestTab({
  twins,
  antiBotBundle,
  onAddLedger,
}: PawQuestTabProps) {
  const collectorRef = useRef(new SessionTelemetryCollector());
  const [round, setRound] = useState(0);
  const [unlockedRM, setUnlockedRM] = useState(0);
  const [streak, setStreak] = useState(0);
  const [savedRM, setSavedRM] = useState(0);
  const [attackKey, setAttackKey] = useState<string | null>(null);
  const [lastEvent, setLastEvent] = useState<string>(
    'Pick the stronger adoption photo to unlock RM0.50 from the simulated sponsor pool.'
  );
  const [couponUnlocked, setCouponUnlocked] = useState(false);

  useEffect(() => {
    const onMove = (e: PointerEvent) => collectorRef.current.recordPointer(e.clientX, e.clientY);
    window.addEventListener('pointermove', onMove, { passive: true });
    return () => window.removeEventListener('pointermove', onMove);
  }, []);

  const liveTelemetry = useMemo(
    () =>
      attackKey
        ? BOT_ATTACK_PRESETS[attackKey].telemetry
        : collectorRef.current.buildTelemetry(),
    [round, attackKey]
  );

  const guardResult = useMemo(() => {
    if (!antiBotBundle) return null;
    return evaluateAntiBot(liveTelemetry, antiBotBundle);
  }, [liveTelemetry, antiBotBundle, round]);

  // Pair selection sorted so higher Pawpularity is the "quality reference"
  const pair = useMemo(() => {
    if (twins.length < 2) return [];
    const a = twins[(round * 2) % twins.length];
    const b = twins[(round * 2 + 3) % twins.length];
    if (a.id === b.id) return [a, twins[(round + 1) % twins.length]];
    return [a, b];
  }, [twins, round]);

  const handleVote = (chosen: ShelterTwin, other: ShelterTwin) => {
    setAttackKey(null);
    const isCorrect = chosen.pawpularity >= other.pawpularity;
    collectorRef.current.recordAction(isCorrect);
    const tel = collectorRef.current.buildTelemetry();
    const res = antiBotBundle ? evaluateAntiBot(tel, antiBotBundle) : null;

    if (res && res.verdict === 'Blocked Bot') {
      setSavedRM((s) => +(s + 0.5).toFixed(2));
      setLastEvent(
        `🛡️ Blocked suspicious burst (${Math.round(
          res.botProbability * 100
        )}% bot prob) — RM0.50 sponsor pool protected!`
      );
      setRound((r) => r + 1);
      return;
    }

    const nextUnlocked = +(unlockedRM + 0.5).toFixed(2);
    setUnlockedRM(nextUnlocked);
    setStreak((s) => s + 1);
    if (nextUnlocked >= 1.5) setCouponUnlocked(true);
    setLastEvent(
      `✓ Verified human vote! +RM0.50 matched by PawCare Vet Network (Mock Sponsor). (${
        isCorrect ? 'Matches Model-1 leader' : 'Recorded diverse preference'
      })`
    );
    onAddLedger({
      id: `PQ-${Math.random().toString(36).slice(2, 7).toUpperCase()}`,
      timestamp: new Date().toLocaleTimeString(),
      stream: 'PawQuest Sponsor Match',
      label: `Verified photo vote (${chosen.name})`,
      grossRM: 0.5,
      shelterRM: 0.48,
      platformRM: 0.02,
      gatewayRM: 0,
      recipient: 'Community Shelter Match Pool',
    });
    setRound((r) => r + 1);
  };

  const simulateAttack = (key: string) => {
    setAttackKey(key);
    if (!antiBotBundle) return;
    const preset = BOT_ATTACK_PRESETS[key];
    const res = evaluateAntiBot(preset.telemetry, antiBotBundle);
    if (res.verdict !== 'Verified Human') {
      setSavedRM((s) => +(s + 25).toFixed(2));
      setLastEvent(
        `🚨 ${preset.label} simulated (50 requests) → ${res.verdict} (${(
          res.botProbability * 100
        ).toFixed(1)}% bot probability). RM25.00 sponsor pool preserved!`
      );
    } else {
      setLastEvent(
        `⚠️ ${preset.label} evaded threshold (${(res.botProbability * 100).toFixed(
          1
        )}% bot probability) — logged for retraining.`
      );
    }
  };

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-3xl p-6">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-amber-400/25 px-3 py-1 text-xs font-bold text-amber-600">
              <Trophy className="h-3.5 w-3.5" />
              Community Engagement · Bot-Defended Sponsor Match Arena
            </div>
            <h2 className="mt-2 font-display text-3xl font-bold text-teal-950">
              PawQuest: Rate-to-Feed Photo Arena
            </h2>
            <p className="mt-1 max-w-2xl text-sm text-ink-500">
              Every verified human comparison trains future adoption-photo benchmarks and unlocks
              RM0.50 from mock corporate sponsors (<em>PawCare Vet Network</em> &amp; <em>KibbleCo Digital</em>),
              guarded in real time by our client-side LightGBM Anti-Bot model.
            </p>
          </div>
          <div className="flex gap-3">
            <div className="rounded-2xl bg-teal-900 px-4 py-2.5 text-center text-cream-50">
              <div className="text-[10px] uppercase tracking-wider text-amber-400">Unlocked</div>
              <div className="font-display text-2xl font-bold">RM{unlockedRM.toFixed(2)}</div>
            </div>
            <div className="rounded-2xl bg-coral-500/15 px-4 py-2.5 text-center text-coral-600">
              <div className="text-[10px] uppercase tracking-wider">Pool Saved</div>
              <div className="font-display text-2xl font-bold">RM{savedRM.toFixed(2)}</div>
            </div>
          </div>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Voting Arena */}
        <div className="space-y-4 lg:col-span-7">
          <div className="glass-card rounded-3xl p-5">
            <div className="flex items-center justify-between text-xs font-semibold text-ink-500">
              <span>Round {round + 1} · Which photo will earn more adopter attention?</span>
              <span className="font-bold text-teal-700">Streak: {streak} 🔥</span>
            </div>

            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              {pair.map((t, idx) => (
                <button
                  key={`${t.id}-${idx}`}
                  onClick={() => handleVote(t, pair[idx === 0 ? 1 : 0])}
                  className="group overflow-hidden rounded-2xl border-2 border-teal-900/10 bg-white text-left transition hover:border-teal-800 hover:shadow-card"
                >
                  <div className="relative aspect-square overflow-hidden">
                    <img
                      src={`${import.meta.env.BASE_URL}samples/${t.imageFile}`}
                      alt={t.name}
                      className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                    />
                    <div className="absolute right-2.5 top-2.5 rounded-full bg-teal-950/75 px-2.5 py-0.5 text-[11px] font-bold text-cream-50">
                      {t.species}
                    </div>
                  </div>
                  <div className="flex items-center justify-between p-3">
                    <div>
                      <div className="text-sm font-bold text-teal-950">{t.name}</div>
                      <div className="text-[11px] text-ink-500">{t.state} · {t.ageMonths}m</div>
                    </div>
                    <span className="rounded-xl bg-teal-900/10 px-3 py-1.5 text-xs font-bold text-teal-900 group-hover:bg-teal-900 group-hover:text-cream-50">
                      Vote +RM0.50
                    </span>
                  </div>
                </button>
              ))}
            </div>

            {/* Honeypot input invisible to humans */}
            <input
              type="text"
              tabIndex={-1}
              autoComplete="off"
              aria-hidden="true"
              className="pointer-events-none fixed -left-[9999px] opacity-0"
              onChange={() => {
                collectorRef.current.honeypotTriggered = 1;
              }}
            />

            <div className="mt-4 rounded-xl bg-cream-200/70 px-4 py-2.5 text-xs font-semibold text-teal-950">
              {lastEvent}
            </div>

            {couponUnlocked && (
              <div className="mt-4 flex items-center justify-between rounded-2xl border border-amber-500/40 bg-amber-400/15 p-4">
                <div>
                  <div className="inline-flex items-center gap-1 text-xs font-bold text-amber-600">
                    <Sparkles className="h-3.5 w-3.5" /> Digital Sponsor Coupon Unlocked (Mock)
                  </div>
                  <div className="mt-0.5 text-sm font-bold text-teal-950">
                    10% off Digital Vet Checkup at PawCare Vet Network
                  </div>
                  <div className="font-mono text-xs text-ink-700">Code: FURGOOD-MOCK-2027</div>
                </div>
                <span className="rounded-full bg-teal-900 px-3 py-1 text-[10px] font-bold text-cream-50">
                  Zero Logistics
                </span>
              </div>
            )}
          </div>
        </div>

        {/* Live Anti-Bot Guard Monitor */}
        <div className="space-y-4 lg:col-span-5">
          <div className="glass-card rounded-3xl p-5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-bold text-teal-950">
                <Bot className="h-4 w-4 text-teal-700" />
                Live Anti-Bot Guard Monitor
              </div>
              {guardResult && (
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                    guardResult.verdict === 'Verified Human'
                      ? 'bg-teal-600/15 text-teal-700'
                      : guardResult.verdict === 'Step-Up Check'
                      ? 'bg-amber-400/25 text-amber-600'
                      : 'bg-coral-600 text-white'
                  }`}
                >
                  {guardResult.verdict === 'Verified Human' ? (
                    <ShieldCheck className="h-3.5 w-3.5" />
                  ) : (
                    <ShieldAlert className="h-3.5 w-3.5" />
                  )}
                  {guardResult.verdict}
                </span>
              )}
            </div>

            {guardResult && (
              <div className="mt-4">
                <div className="flex justify-between text-xs font-semibold">
                  <span className="text-ink-500">Bot Probability</span>
                  <span className="font-mono font-bold text-teal-950">
                    {(guardResult.botProbability * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="mt-1.5 h-3 overflow-hidden rounded-full bg-cream-200">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      guardResult.botProbability >= 0.7
                        ? 'bg-coral-600'
                        : guardResult.botProbability >= 0.35
                        ? 'bg-amber-500'
                        : 'bg-teal-600'
                    }`}
                    style={{ width: `${Math.max(4, guardResult.botProbability * 100)}%` }}
                  />
                </div>
                {guardResult.reasons.length > 0 && (
                  <ul className="mt-2.5 space-y-1 text-[11px] text-coral-600">
                    {guardResult.reasons.map((r) => (
                      <li key={r}>• {r}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {/* Telemetry Snapshot */}
            <div className="mt-4 grid grid-cols-2 gap-2 text-[11px]">
              {[
                ['Mean Inter-Click', `${liveTelemetry.mean_iki_ms.toFixed(0)} ms`],
                ['Timing Entropy', `${liveTelemetry.iki_entropy.toFixed(2)} bits`],
                ['Pointer Curvature', `${liveTelemetry.pointer_path_ratio.toFixed(2)}×`],
                ['Actions / Min', `${liveTelemetry.actions_per_min.toFixed(1)}`],
                ['Zero Pointer', liveTelemetry.zero_pointer_events ? 'YES (flag)' : 'No'],
                ['Attention Acc.', `${Math.round(liveTelemetry.attention_check_acc * 100)}%`],
              ].map(([k, v]) => (
                <div key={k} className="rounded-xl bg-cream-200/60 px-2.5 py-2">
                  <div className="text-[10px] text-ink-500">{k}</div>
                  <div className="font-mono font-bold text-teal-950">{v}</div>
                </div>
              ))}
            </div>

            {/* Attack Simulator Buttons */}
            <div className="mt-5 border-t border-teal-900/10 pt-4">
              <div className="flex items-center gap-1.5 text-xs font-bold text-teal-950">
                <Zap className="h-3.5 w-3.5 text-coral-500" />
                Judge Stress-Test: Simulate Bot Attack
              </div>
              <div className="mt-2 space-y-2">
                {Object.entries(BOT_ATTACK_PRESETS).map(([key, p]) => (
                  <button
                    key={key}
                    onClick={() => simulateAttack(key)}
                    className={`w-full rounded-xl border px-3 py-2 text-left text-xs transition ${
                      attackKey === key
                        ? 'border-coral-500 bg-coral-500/10 text-coral-600'
                        : 'border-teal-900/10 bg-white text-ink-700 hover:border-coral-500/50'
                    }`}
                  >
                    <div className="font-bold">{p.label}</div>
                    <div className="text-[10px] opacity-80">{p.desc}</div>
                  </button>
                ))}
                {attackKey && (
                  <button
                    onClick={() => setAttackKey(null)}
                    className="w-full rounded-xl bg-teal-900 py-2 text-xs font-bold text-cream-50"
                  >
                    Restore Live Human Telemetry
                  </button>
                )}
              </div>
            </div>

            {antiBotBundle && (
              <div className="mt-4 rounded-xl bg-teal-900/5 p-3 text-[11px] text-ink-700">
                <div className="font-bold text-teal-950">Model 4 Validation (Held-Out + OOD)</div>
                <div className="mt-1 grid grid-cols-2 gap-1 font-mono">
                  <span>CV ROC-AUC: {antiBotBundle.metrics.roc_auc_cv.toFixed(4)}</span>
                  <span>PR-AUC: {antiBotBundle.metrics.pr_auc_cv.toFixed(4)}</span>
                  <span>Rec@1%FPR: {(antiBotBundle.metrics.recall_at_1fpr * 100).toFixed(1)}%</span>
                  <span>OOD Recall: {(antiBotBundle.metrics.ood_recall * 100).toFixed(1)}%</span>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
