import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Code2,
  Copy,
  HeartPulse,
  Sliders,
  Sparkles,
  TrendingDown,
  Upload,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ADOPTION_SPEED_LABELS, LIVE_URL, MALAYSIA_STATES } from '../data/constants';
import { predictAdoptionRisk } from '../ml/adoptionEngine';
import type {
  AdoptionRiskBundleJSON,
  CareMilestone,
  ImpactLedgerEntry,
  PetProfileInput,
  ShelterTwin,
  VisionPrediction,
} from '../ml/types';
import { loadImageElement, runVisionCrop } from '../ml/visionEngine';
import { CheckoutModal } from './CheckoutModal';

interface RescueBoostTabProps {
  bundle: AdoptionRiskBundleJSON | null;
  twins: ShelterTwin[];
  latestVision: VisionPrediction | null;
  modelReady: boolean;
  onAddLedger: (entry: ImpactLedgerEntry) => void;
}

const DEFAULT_PROFILE: PetProfileInput = {
  name: 'Kopi',
  type: 1,
  ageMonths: 36,
  breed1IsMixed: true,
  hasBreed2: false,
  gender: 1,
  color1IsBlack: true,
  numColors: 2,
  maturitySize: 2,
  furLength: 2,
  vaccinated: 2,
  dewormed: 2,
  sterilized: 2,
  health: 1,
  quantity: 1,
  feeRM: 0,
  stateId: 41326,
  photoAmt: 2,
  videoAmt: 0,
  description:
    'Rescued stray kampung dog found near Klang. Gentle and shy at first, needs vaccination and neutering before moving into a forever home. Message to meet.',
  hasPhoto: true,
};

export function RescueBoostTab({
  bundle,
  twins,
  latestVision,
  modelReady,
  onAddLedger,
}: RescueBoostTabProps) {
  const [profile, setProfile] = useState<PetProfileInput>(DEFAULT_PROFILE);
  const [customVision, setCustomVision] = useState<VisionPrediction | null>(null);
  const [uploading, setUploading] = useState(false);

  // What-if counterfactual toggles
  const [cfVacc, setCfVacc] = useState(false);
  const [cfDeworm, setCfDeworm] = useState(false);
  const [cfSteril, setCfSteril] = useState(false);
  const [cfPhotoBoost, setCfPhotoBoost] = useState(false);
  const [cfRichStory, setCfRichStory] = useState(false);

  const [selectedMilestone, setSelectedMilestone] = useState<CareMilestone | null>(null);
  const [fundedKeys, setFundedKeys] = useState<Record<string, boolean>>({});
  const [copiedEmbed, setCopiedEmbed] = useState(false);

  const activeVision = customVision || latestVision;

  const baseline = useMemo(() => {
    if (!bundle) return null;
    return predictAdoptionRisk(profile, bundle, activeVision);
  }, [profile, bundle, activeVision]);

  const whatIf = useMemo(() => {
    if (!bundle) return null;
    const modProfile: PetProfileInput = {
      ...profile,
      vaccinated: cfVacc ? 1 : profile.vaccinated,
      dewormed: cfDeworm ? 1 : profile.dewormed,
      sterilized: cfSteril ? 1 : profile.sterilized,
      photoAmt: cfPhotoBoost ? Math.max(5, profile.photoAmt) : profile.photoAmt,
      description: cfRichStory
        ? `${profile.description} Fully friendly with families, affectionate, playful, calm indoors, toilet trained, loves walks, healthy checkup ready. Contact via WhatsApp or email to adopt this loving companion today!`
        : profile.description,
    };
    const modVision: VisionPrediction | null = activeVision
      ? cfPhotoBoost
        ? { ...activeVision, pawpularity: Math.min(85, activeVision.pawpularity + 15) }
        : activeVision
      : null;
    return predictAdoptionRisk(modProfile, bundle, modVision);
  }, [profile, bundle, activeVision, cfVacc, cfDeworm, cfSteril, cfPhotoBoost, cfRichStory]);

  const deltaPP =
    baseline && whatIf
      ? +((whatIf.longStayProbCalibrated - baseline.longStayProbCalibrated) * 100).toFixed(1)
      : 0;
  const deltaDays =
    baseline && whatIf ? +(whatIf.expectedDays - baseline.expectedDays).toFixed(1) : 0;

  const loadTwinProfile = (t: ShelterTwin) => {
    setProfile({
      name: t.name,
      type: t.species === 'Dog' ? 1 : 2,
      ageMonths: t.ageMonths,
      breed1IsMixed: t.breedLabel.toLowerCase().includes('mixed'),
      hasBreed2: false,
      gender: 1,
      color1IsBlack: t.colorLabel.toLowerCase().includes('black'),
      numColors: 1,
      maturitySize: 2,
      furLength: 2,
      vaccinated: t.vaccinated as 1 | 2 | 3,
      dewormed: t.dewormed as 1 | 2 | 3,
      sterilized: t.sterilized as 1 | 2 | 3,
      health: t.health as 1 | 2 | 3,
      quantity: t.quantity,
      feeRM: t.feeRM,
      stateId: MALAYSIA_STATES.find((s) => s.name.includes(t.state))?.id || 41326,
      photoAmt: t.photoAmt,
      videoAmt: 0,
      description: t.description,
      hasPhoto: true,
    });
    setCustomVision(null);
    setFundedKeys({});
  };

  const handlePhotoUpload = async (file?: File) => {
    if (!file || !modelReady) return;
    setUploading(true);
    try {
      const url = URL.createObjectURL(file);
      const img = await loadImageElement(url);
      const side = Math.min(img.naturalWidth, img.naturalHeight);
      const pred = await runVisionCrop(
        img,
        (img.naturalWidth - side) / 2,
        (img.naturalHeight - side) / 2,
        side,
        side
      );
      setCustomVision(pred);
      setProfile((p) => ({ ...p, hasPhoto: true }));
      URL.revokeObjectURL(url);
    } finally {
      setUploading(false);
    }
  };

  const embedSnippet = `<iframe src="${LIVE_URL}?embed=widget&pet=${encodeURIComponent(
    profile.name
  )}&risk=${Math.round((baseline?.longStayProbCalibrated || 0.35) * 100)}" width="100%" height="210" style="border:0;border-radius:16px;overflow:hidden" title="FurFund AI Care Widget"></iframe>`;

  const chartData =
    baseline?.probs5.map((p, i) => ({
      name: ADOPTION_SPEED_LABELS[i].short,
      current: +(p * 100).toFixed(1),
      whatif: whatIf ? +(whatIf.probs5[i] * 100).toFixed(1) : +(p * 100).toFixed(1),
      color: ADOPTION_SPEED_LABELS[i].color,
    })) || [];

  const tierColors = {
    Low: 'bg-teal-600/15 text-teal-700',
    Moderate: 'bg-amber-400/20 text-amber-600',
    High: 'bg-coral-500/15 text-coral-600',
    Critical: 'bg-coral-600 text-white',
  };

  if (!bundle || !baseline) {
    return (
      <div className="glass-card rounded-3xl p-8 text-center text-sm text-ink-500">
        Loading Multi-Modal LightGBM risk engine…
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="glass-card rounded-3xl p-6">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-coral-500/15 px-3 py-1 text-xs font-bold text-coral-600">
              <HeartPulse className="h-3.5 w-3.5" />
              Core Fundraising Engine · Multi-Modal LightGBM (Tabular + TF-IDF/SVD + Vision)
            </div>
            <h2 className="mt-2 font-display text-3xl font-bold text-teal-950">
              RescueBoost: Long-Stay Risk & Care-Milestone Funding
            </h2>
            <p className="mt-1 max-w-2xl text-sm text-ink-500">
              Predicts calibrated &gt;100-day shelter-stay risk from real PetFinder.my history
              (strict RescuerID GroupKFold CV), simulates counterfactual interventions live, and
              turns specific care gaps into sponsorable digital vet vouchers.
            </p>
          </div>
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-2xl bg-teal-900 px-4 py-2.5 text-sm font-bold text-cream-50 hover:bg-teal-800">
            <Upload className="h-4 w-4" />
            {uploading ? 'Scoring photo…' : 'Attach Fresh Pet Photo'}
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handlePhotoUpload(e.target.files?.[0])}
            />
          </label>
        </div>

        {/* Preset Loaders */}
        {twins.length > 0 && (
          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-teal-900/10 pt-3">
            <span className="text-xs font-semibold text-ink-500">Load high-need shelter profile:</span>
            {twins.slice(0, 5).map((t) => (
              <button
                key={t.id}
                onClick={() => loadTwinProfile(t)}
                className="rounded-full border border-teal-900/10 bg-white px-3 py-1 text-xs font-semibold text-ink-700 hover:border-teal-700"
              >
                {t.name} ({t.species}, {t.ageMonths}m)
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Profile Editor */}
        <div className="space-y-4 lg:col-span-5">
          <div className="glass-card rounded-3xl p-5">
            <h3 className="text-sm font-bold text-teal-950">Pet Profile Inputs</h3>
            <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
              <div>
                <label className="font-semibold text-ink-500">Name</label>
                <input
                  value={profile.name}
                  onChange={(e) => setProfile({ ...profile, name: e.target.value })}
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                />
              </div>
              <div>
                <label className="font-semibold text-ink-500">Species</label>
                <select
                  value={profile.type}
                  onChange={(e) => setProfile({ ...profile, type: Number(e.target.value) as 1 | 2 })}
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                >
                  <option value={1}>Dog</option>
                  <option value={2}>Cat</option>
                </select>
              </div>
              <div>
                <label className="font-semibold text-ink-500">Age (months)</label>
                <input
                  type="number"
                  min={0}
                  max={240}
                  value={profile.ageMonths}
                  onChange={(e) => setProfile({ ...profile, ageMonths: Number(e.target.value) })}
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                />
              </div>
              <div>
                <label className="font-semibold text-ink-500">State (Malaysia)</label>
                <select
                  value={profile.stateId}
                  onChange={(e) => setProfile({ ...profile, stateId: Number(e.target.value) })}
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                >
                  {MALAYSIA_STATES.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="font-semibold text-ink-500">Vaccinated</label>
                <select
                  value={profile.vaccinated}
                  onChange={(e) =>
                    setProfile({ ...profile, vaccinated: Number(e.target.value) as 1 | 2 | 3 })
                  }
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                >
                  <option value={1}>Yes</option>
                  <option value={2}>No</option>
                  <option value={3}>Not Sure</option>
                </select>
              </div>
              <div>
                <label className="font-semibold text-ink-500">Dewormed</label>
                <select
                  value={profile.dewormed}
                  onChange={(e) =>
                    setProfile({ ...profile, dewormed: Number(e.target.value) as 1 | 2 | 3 })
                  }
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                >
                  <option value={1}>Yes</option>
                  <option value={2}>No</option>
                  <option value={3}>Not Sure</option>
                </select>
              </div>
              <div>
                <label className="font-semibold text-ink-500">Sterilized</label>
                <select
                  value={profile.sterilized}
                  onChange={(e) =>
                    setProfile({ ...profile, sterilized: Number(e.target.value) as 1 | 2 | 3 })
                  }
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                >
                  <option value={1}>Yes</option>
                  <option value={2}>No</option>
                  <option value={3}>Not Sure</option>
                </select>
              </div>
              <div>
                <label className="font-semibold text-ink-500">Health</label>
                <select
                  value={profile.health}
                  onChange={(e) =>
                    setProfile({ ...profile, health: Number(e.target.value) as 1 | 2 | 3 })
                  }
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                >
                  <option value={1}>Healthy</option>
                  <option value={2}>Minor Injury</option>
                  <option value={3}>Serious Injury</option>
                </select>
              </div>
              <div>
                <label className="font-semibold text-ink-500">Adoption Fee (RM)</label>
                <input
                  type="number"
                  min={0}
                  value={profile.feeRM}
                  onChange={(e) => setProfile({ ...profile, feeRM: Number(e.target.value) })}
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                />
              </div>
              <div>
                <label className="font-semibold text-ink-500">Photos Uploaded</label>
                <input
                  type="number"
                  min={0}
                  max={30}
                  value={profile.photoAmt}
                  onChange={(e) => setProfile({ ...profile, photoAmt: Number(e.target.value) })}
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-2.5 py-1.5 font-semibold"
                />
              </div>
            </div>

            <div className="mt-3 flex flex-wrap gap-3 text-xs font-semibold text-ink-700">
              <label className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={profile.breed1IsMixed}
                  onChange={(e) => setProfile({ ...profile, breed1IsMixed: e.target.checked })}
                />
                Mixed / Kampung
              </label>
              <label className="inline-flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={profile.color1IsBlack}
                  onChange={(e) => setProfile({ ...profile, color1IsBlack: e.target.checked })}
                />
                Black Coat
              </label>
            </div>

            <div className="mt-3">
              <label className="text-xs font-semibold text-ink-500">
                Listing Description (TF-IDF + SVD + Lexical live in JS)
              </label>
              <textarea
                rows={4}
                value={profile.description}
                onChange={(e) => setProfile({ ...profile, description: e.target.value })}
                className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white p-2.5 text-xs leading-relaxed"
              />
            </div>

            {activeVision && (
              <div className="mt-3 flex items-center justify-between rounded-xl bg-teal-900/5 px-3 py-2 text-xs">
                <span className="font-semibold text-teal-900">
                  Linked Vision Features (Model 1 ONNX)
                </span>
                <span className="font-mono font-bold text-teal-700">
                  Pawpularity {activeVision.pawpularity.toFixed(1)}
                </span>
              </div>
            )}
          </div>

          {/* Embeddable PetFinder.my Widget Preview */}
          <div className="glass-card rounded-3xl p-5">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-sm font-bold text-teal-950">
                <Code2 className="h-4 w-4 text-teal-700" />
                Drop-in PetFinder.my Widget
              </span>
              <button
                onClick={() => {
                  navigator.clipboard?.writeText(embedSnippet);
                  setCopiedEmbed(true);
                  setTimeout(() => setCopiedEmbed(false), 1800);
                }}
                className="inline-flex items-center gap-1 rounded-full bg-cream-200 px-3 py-1 text-[11px] font-bold text-teal-950 hover:bg-cream-300"
              >
                <Copy className="h-3 w-3" />
                {copiedEmbed ? 'Copied!' : 'Copy iframe'}
              </button>
            </div>
            <pre className="mt-2 overflow-x-auto rounded-xl bg-teal-950 p-3 font-mono text-[10px] text-amber-300">
              {embedSnippet}
            </pre>
            <a
              href={`${import.meta.env.BASE_URL}?embed=widget&pet=${encodeURIComponent(
                profile.name
              )}&risk=${Math.round(baseline.longStayProbCalibrated * 100)}`}
              target="_blank"
              rel="noreferrer"
              className="mt-2 inline-block text-xs font-bold text-teal-700 underline"
            >
              Open standalone widget preview ↗
            </a>
          </div>
        </div>

        {/* Right: Risk Output, Counterfactuals & Care Milestones */}
        <div className="space-y-6 lg:col-span-7">
          {/* KPI Row */}
          <div className="grid gap-4 sm:grid-cols-3">
            <div className="glass-card rounded-3xl p-5">
              <div className="text-xs font-semibold text-ink-500">Calibrated &gt;100d Risk</div>
              <div className="mt-1 flex items-center gap-2">
                <span className="font-display text-4xl font-bold text-teal-950">
                  {(baseline.longStayProbCalibrated * 100).toFixed(1)}%
                </span>
                <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${tierColors[baseline.riskTier]}`}>
                  {baseline.riskTier}
                </span>
              </div>
              <div className="mt-1 text-[11px] text-ink-500">
                Raw LightGBM: {(baseline.longStayProbRaw * 100).toFixed(1)}%
              </div>
            </div>
            <div className="glass-card rounded-3xl p-5">
              <div className="text-xs font-semibold text-ink-500">Expected Shelter Stay</div>
              <div className="mt-1 font-display text-4xl font-bold text-teal-950">
                {baseline.expectedDays.toFixed(0)} <span className="text-lg font-sans text-ink-500">days</span>
              </div>
              <div className="mt-1 text-[11px] text-ink-500">
                Weighted 5-class adoption horizon
              </div>
            </div>
            <div className="glass-card rounded-3xl p-5">
              <div className="text-xs font-semibold text-ink-500">Care-Gap Target</div>
              <div className="mt-1 font-display text-4xl font-bold text-amber-600">
                RM{baseline.totalCareRM}
              </div>
              <div className="mt-1 text-[11px] text-ink-500">
                ~${baseline.totalCareUSD.toFixed(2)} USD · {baseline.milestones.length} digital vouchers
              </div>
            </div>
          </div>

          {/* 5-Class Chart + Top Drivers */}
          <div className="glass-card rounded-3xl p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-bold text-teal-950">
                Adoption-Speed Distribution (Current vs What-If)
              </h3>
              {(cfVacc || cfDeworm || cfSteril || cfPhotoBoost || cfRichStory) && (
                <span className="inline-flex items-center gap-1 rounded-full bg-teal-600/15 px-3 py-1 text-xs font-bold text-teal-700">
                  <TrendingDown className="h-3.5 w-3.5" />
                  What-If Δ: {deltaPP > 0 ? `+${deltaPP}` : deltaPP} pp · {deltaDays > 0 ? `+${deltaDays}` : deltaDays} days
                </span>
              )}
            </div>
            <div className="mt-3 h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#374842' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#5C6F68' }} unit="%" />
                  <Tooltip
                    formatter={(val: number, name: string) => [
                      `${val}%`,
                      name === 'current' ? 'Current' : 'What-If',
                    ]}
                  />
                  <Bar dataKey="current" radius={[6, 6, 0, 0]}>
                    {chartData.map((d, i) => (
                      <Cell key={i} fill={d.color} />
                    ))}
                  </Bar>
                  <Bar dataKey="whatif" fill="#0B3D3B" fillOpacity={0.35} radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="mt-4 grid gap-2 sm:grid-cols-2">
              {baseline.topDrivers.map((d, idx) => (
                <div
                  key={idx}
                  className={`rounded-xl border p-2.5 text-xs ${
                    d.impact === 'increases_risk'
                      ? 'border-coral-500/20 bg-coral-500/5'
                      : 'border-teal-600/20 bg-teal-600/5'
                  }`}
                >
                  <div className="flex items-center gap-1.5 font-bold text-teal-950">
                    {d.impact === 'increases_risk' ? (
                      <AlertTriangle className="h-3.5 w-3.5 text-coral-500" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5 text-teal-600" />
                    )}
                    {d.label}
                  </div>
                  <p className="mt-1 text-[11px] text-ink-500">{d.detail}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Interactive Counterfactual Simulator */}
          <div className="glass-card rounded-3xl p-5">
            <div className="flex items-center gap-2 text-sm font-bold text-teal-950">
              <Sliders className="h-4 w-4 text-teal-700" />
              Interactive Counterfactual "What-If" Simulator
            </div>
            <p className="mt-1 text-xs text-ink-500">
              Toggle interventions below to re-run LightGBM live. Observational model deltas (not randomized causal guarantees).
            </p>
            <div className="mt-3 flex flex-wrap gap-2">
              {[
                { label: 'Complete Vaccination', val: cfVacc, set: setCfVacc },
                { label: 'Complete Deworming', val: cfDeworm, set: setCfDeworm },
                { label: 'Spay / Neuter', val: cfSteril, set: setCfSteril },
                { label: '+15pt Smart-Crop & 5+ Photos', val: cfPhotoBoost, set: setCfPhotoBoost },
                { label: 'Rich Story & CTA', val: cfRichStory, set: setCfRichStory },
              ].map((item) => (
                <button
                  key={item.label}
                  onClick={() => item.set(!item.val)}
                  className={`rounded-full border px-3.5 py-1.5 text-xs font-bold transition ${
                    item.val
                      ? 'border-teal-800 bg-teal-900 text-cream-50 shadow-sm'
                      : 'border-teal-900/15 bg-white text-ink-700 hover:bg-cream-100'
                  }`}
                >
                  {item.val ? '✓ ' : '+ '}
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          {/* Sponsorable Digital Care Milestones */}
          <div className="glass-card rounded-3xl p-5">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-teal-950">
                Digital Vet & Care Milestones (Sponsorable Directly)
              </h3>
              <span className="text-[11px] font-semibold text-ink-500">
                Mock partner clinics · zero physical logistics
              </span>
            </div>
            <div className="mt-3 space-y-2.5">
              {baseline.milestones.map((m) => {
                const isFunded = Boolean(fundedKeys[m.key]);
                return (
                  <div
                    key={m.key}
                    className="flex flex-col gap-3 rounded-2xl border border-teal-900/10 bg-white p-3.5 sm:flex-row sm:items-center sm:justify-between"
                  >
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-bold text-teal-950">{m.title}</span>
                        <span className="rounded-full bg-cream-200 px-2 py-0.5 text-[10px] font-bold text-ink-700">
                          {m.priority}
                        </span>
                      </div>
                      <p className="mt-0.5 text-xs text-ink-500">{m.why}</p>
                      <p className="mt-0.5 text-[10px] font-semibold text-teal-700">{m.digitalChannel}</p>
                    </div>
                    <button
                      disabled={isFunded}
                      onClick={() => setSelectedMilestone(m)}
                      className={`shrink-0 rounded-xl px-4 py-2 text-xs font-bold transition ${
                        isFunded
                          ? 'bg-teal-600/15 text-teal-700'
                          : 'bg-amber-500 text-teal-950 hover:bg-amber-400'
                      }`}
                    >
                      {isFunded ? '✓ Funded (Demo)' : `Fund RM${m.rm} ($${m.usd})`}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      <CheckoutModal
        open={Boolean(selectedMilestone)}
        onClose={() => setSelectedMilestone(null)}
        title={selectedMilestone ? `${selectedMilestone.title} for ${profile.name}` : ''}
        subtitle={selectedMilestone?.digitalChannel || ''}
        amountRM={selectedMilestone?.rm || 45}
        recipient="Partner Malaysian Vet Clinic (Mock Escrow)"
        stream="RescueBoost Milestone"
        onSuccess={(entry) => {
          if (selectedMilestone) {
            setFundedKeys((prev) => ({ ...prev, [selectedMilestone.key]: true }));
          }
          onAddLedger(entry);
        }}
      />
    </div>
  );
}
