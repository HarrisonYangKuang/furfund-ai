import { useEffect, useState } from 'react';
import {
  BarChart3,
  HeartPulse,
  PawPrint,
  ShieldCheck,
  Sparkles,
  Trophy,
  Cpu,
} from 'lucide-react';
import { PawStudioTab } from './components/PawStudioTab';
import { RescueBoostTab } from './components/RescueBoostTab';
import { PawQuestTab } from './components/PawQuestTab';
import { ModelCardTab } from './components/ModelCardTab';
import { EmbedWidget } from './components/EmbedWidget';
import { getVisionSession, setConformalQ80 } from './ml/visionEngine';
import type {
  AdoptionRiskBundleJSON,
  AntiBotBundleJSON,
  ImpactLedgerEntry,
  ShelterTwin,
  VisionPrediction,
} from './ml/types';

type TabId = 'pawstudio' | 'rescueboost' | 'pawquest' | 'impact';

export default function App() {
  const params = new URLSearchParams(window.location.search);
  if (params.get('embed') === 'widget') {
    return (
      <EmbedWidget
        petName={params.get('pet') || 'Kopi'}
        riskPct={Number(params.get('risk') || 38)}
      />
    );
  }

  const initialTab = ((): TabId => {
    const t = params.get('tab');
    if (t === 'rescueboost' || t === 'pawquest' || t === 'impact' || t === 'pawstudio') return t;
    return 'pawstudio';
  })();
  const [tab, setTab] = useState<TabId>(initialTab);
  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [twins, setTwins] = useState<ShelterTwin[]>([]);
  const [adoptionBundle, setAdoptionBundle] = useState<AdoptionRiskBundleJSON | null>(null);
  const [antiBotBundle, setAntiBotBundle] = useState<AntiBotBundleJSON | null>(null);
  const [metricsSummary, setMetricsSummary] = useState<Record<string, any> | null>(null);
  const [unitEcon, setUnitEcon] = useState<Record<string, any> | null>(null);
  const [latestVision, setLatestVision] = useState<VisionPrediction | null>(null);
  const [ledger, setLedger] = useState<ImpactLedgerEntry[]>([]);

  useEffect(() => {
    const base = import.meta.env.BASE_URL;
    const loadJson = async (rel: string) => {
      const r = await fetch(`${base}${rel}`);
      if (!r.ok) throw new Error(`HTTP ${r.status} loading ${rel}`);
      return r.json();
    };

    Promise.all([
      loadJson('models/shelter_twins.json').catch(() => []),
      loadJson('models/adoption_risk_bundle.json').catch(() => null),
      loadJson('models/antibot_guard.json').catch(() => null),
      loadJson('models/metrics_summary.json').catch(() => null),
      loadJson('models/unit_economics.json').catch(() => null),
    ]).then(([t, a, ab, ms, ue]) => {
      if (Array.isArray(t)) setTwins(t);
      else if (t?.twins) setTwins(t.twins);
      setAdoptionBundle(a);
      setAntiBotBundle(ab);
      setMetricsSummary(ms);
      setUnitEcon(ue);
      if (ms?.model1?.conformal_q80) setConformalQ80(ms.model1.conformal_q80);
    });

    getVisionSession(base)
      .then(() => setModelReady(true))
      .catch((e) => {
        setModelError(
          e instanceof Error ? e.message : 'Failed to initialize ONNX Runtime Web.'
        );
      });
  }, []);

  const addLedger = (entry: ImpactLedgerEntry) => setLedger((prev) => [entry, ...prev]);
  const totalRaisedRM = ledger.reduce((a, b) => a + b.shelterRM, 0);

  const navItems: { id: TabId; label: string; badge: string; icon: any }[] = [
    { id: 'pawstudio', label: 'PawStudio', badge: 'Vision', icon: Sparkles },
    { id: 'rescueboost', label: 'RescueBoost', badge: 'Risk', icon: HeartPulse },
    { id: 'pawquest', label: 'PawQuest', badge: 'Guard', icon: Trophy },
    { id: 'impact', label: 'Impact', badge: '$0/1k', icon: BarChart3 },
  ];

  return (
    <div className="min-h-screen pb-16">
      {/* Compliance Top Strip */}
      <div className="border-b border-teal-900/10 bg-teal-950 px-4 py-2 text-center text-[11px] font-medium text-cream-100">
        <span className="inline-flex flex-wrap items-center justify-center gap-x-2 gap-y-0.5">
          <span className="rounded bg-amber-400 px-1.5 py-0.5 text-[10px] font-extrabold text-teal-950">
            CONTEST ENTRY
          </span>
          <span>
            Built for <strong>PetFinder.my – AI Fur Good</strong> · Not an official PetFinder.my service · Payments &amp; sponsors are simulated · Demo photos credited to PetFinder.my
          </span>
        </span>
      </div>

      {/* Hero Navigation Header */}
      <header className="sticky top-0 z-30 border-b border-teal-900/10 bg-cream-50/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-3.5 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-teal-900 text-amber-400 shadow-sm">
                <PawPrint className="h-5 w-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h1 className="font-display text-xl font-bold leading-none text-teal-950">
                    FurFund AI
                  </h1>
                  <span className="rounded-full bg-teal-600/15 px-2 py-0.5 font-mono text-[10px] font-bold text-teal-700">
                    MIT Open-Source
                  </span>
                </div>
                <p className="mt-0.5 text-[11px] text-ink-500">
                  Zero-server digital fundraising intelligence · 4 live ML models in-browser
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 lg:hidden">
              <span className="rounded-full bg-amber-400/20 px-2.5 py-1 font-mono text-xs font-bold text-teal-950">
                RM{totalRaisedRM.toFixed(0)}
              </span>
            </div>
          </div>

          <nav className="flex shrink-0 gap-1 overflow-x-auto pb-0.5 lg:overflow-visible lg:pb-0">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`inline-flex shrink-0 items-center gap-2 rounded-2xl px-3.5 py-2 text-xs font-bold transition ${
                    active
                      ? 'bg-teal-900 text-cream-50 shadow-sm'
                      : 'text-ink-700 hover:bg-cream-200/80'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{item.label}</span>
                  <span
                    className={`hidden rounded-full px-1.5 py-0.5 text-[9px] font-bold sm:inline ${
                      active ? 'bg-amber-400 text-teal-950' : 'bg-teal-900/10 text-teal-900'
                    }`}
                  >
                    {item.badge}
                  </span>
                </button>
              );
            })}
          </nav>

          <div className="hidden items-center gap-2.5 lg:flex">
            <div
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] font-bold ${
                modelReady
                  ? 'bg-teal-600/15 text-teal-700'
                  : 'bg-amber-400/20 text-amber-600'
              }`}
            >
              <Cpu className="h-3.5 w-3.5" />
              {modelReady ? 'ONNX Ready' : 'Loading WASM…'}
            </div>
            <div className="rounded-full bg-teal-900 px-3.5 py-1 text-xs font-bold text-cream-50">
              Session Impact: <span className="text-amber-400">RM{totalRaisedRM.toFixed(2)}</span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto mt-6 max-w-7xl px-4 sm:px-6">
        {tab === 'pawstudio' && (
          <PawStudioTab
            twins={twins}
            onAddLedger={addLedger}
            onSmartCropComputed={(res) => setLatestVision(res.best.prediction)}
            modelReady={modelReady}
            modelError={modelError}
          />
        )}
        {tab === 'rescueboost' && (
          <RescueBoostTab
            bundle={adoptionBundle}
            twins={twins}
            latestVision={latestVision}
            modelReady={modelReady}
            onAddLedger={addLedger}
          />
        )}
        {tab === 'pawquest' && (
          <PawQuestTab
            twins={twins}
            antiBotBundle={antiBotBundle}
            onAddLedger={addLedger}
          />
        )}
        {tab === 'impact' && (
          <ModelCardTab
            metricsSummary={metricsSummary}
            unitEcon={unitEcon}
            ledger={ledger}
          />
        )}
      </main>

      {/* Footer */}
      <footer className="mx-auto mt-12 max-w-7xl border-t border-teal-900/10 px-4 pt-6 text-center text-[11px] text-ink-500 sm:px-6">
        <div className="inline-flex flex-wrap items-center justify-center gap-3">
          <span className="inline-flex items-center gap-1 font-semibold text-teal-900">
            <ShieldCheck className="h-3.5 w-3.5 text-teal-600" />
            Privacy-First: uploaded pet photos never leave your browser
          </span>
          <span>·</span>
          <span>MIT Licensed Open-Source Software</span>
          <span>·</span>
          <span>Zero scraping · Purely digital fundraising</span>
        </div>
      </footer>
    </div>
  );
}
