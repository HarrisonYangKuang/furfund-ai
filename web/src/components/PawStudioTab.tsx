import { useEffect, useRef, useState } from 'react';
import {
  Camera,
  Download,
  Flame,
  HeartHandshake,
  Layers,
  Sparkles,
  Upload,
  Wand2,
  CheckCircle2,
  Loader2,
} from 'lucide-react';
import {
  drawGradCamOverlay,
  loadImageElement,
  runVisionAndSmartCrop,
} from '../ml/visionEngine';
import { matchShelterTwins, type TwinMatch } from '../ml/twinMatcher';
import type {
  ImpactLedgerEntry,
  ShelterTwin,
  SmartCropResult,
} from '../ml/types';
import { FurCardCanvas } from './FurCardCanvas';
import { CheckoutModal } from './CheckoutModal';

interface PawStudioTabProps {
  twins: ShelterTwin[];
  onAddLedger: (entry: ImpactLedgerEntry) => void;
  onSmartCropComputed?: (result: SmartCropResult) => void;
  modelReady: boolean;
  modelError: string | null;
}

export function PawStudioTab({
  twins,
  onAddLedger,
  onSmartCropComputed,
  modelReady,
  modelError,
}: PawStudioTabProps) {
  const [petName, setPetName] = useState('Mochi');
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SmartCropResult | null>(null);
  const [selectedCropId, setSelectedCropId] = useState<string>('best');
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [matches, setMatches] = useState<TwinMatch[]>([]);
  const [selectedTwinIdx, setSelectedTwinIdx] = useState(0);
  const [checkoutOpen, setCheckoutOpen] = useState(false);
  const [cardUnlocked, setCardUnlocked] = useState(false);
  const [cardCanvas, setCardCanvas] = useState<HTMLCanvasElement | null>(null);
  const heatmapRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const autoLoadedRef = useRef(false);

  const activeCrop = result
    ? selectedCropId === 'best'
      ? result.best
      : result.candidates.find((c) => c.id === selectedCropId) || result.original
    : null;

  const analyzeImageSrc = async (src: string, suggestedName?: string) => {
    setError(null);
    setRunning(true);
    setCardUnlocked(false);
    if (suggestedName) setPetName(suggestedName);
    try {
      const img = await loadImageElement(src);
      const res = await runVisionAndSmartCrop(img);
      setResult(res);
      setSelectedCropId('best');
      const twinMatches = matchShelterTwins(res.best.prediction.embedding, twins, 3);
      setMatches(twinMatches);
      setSelectedTwinIdx(0);
      onSmartCropComputed?.(res);
    } catch (e) {
      setError(
        e instanceof Error
          ? `Could not analyze image: ${e.message}`
          : 'Failed to load or run ONNX vision model on this image.'
      );
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    if (modelReady && twins.length > 0 && !autoLoadedRef.current) {
      autoLoadedRef.current = true;
      const sample = twins[0];
      analyzeImageSrc(`${import.meta.env.BASE_URL}samples/${sample.imageFile}`, sample.name);
    }
  }, [modelReady, twins]);

  useEffect(() => {
    if (activeCrop && heatmapRef.current) {
      drawGradCamOverlay(
        heatmapRef.current,
        activeCrop.previewDataUrl,
        activeCrop.prediction.cam7x7,
        showHeatmap
      );
    }
  }, [activeCrop, showHeatmap]);

  const handleFile = (file?: File) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please upload a valid JPEG, PNG, or WebP pet photo.');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        const cleanName = file.name.replace(/\.[^/.]+$/, '').replace(/[_-]+/g, ' ').slice(0, 18);
        analyzeImageSrc(reader.result, cleanName || 'My Pet');
      }
    };
    reader.onerror = () => setError('Unable to read the selected file.');
    reader.readAsDataURL(file);
  };

  const handleDownloadCard = () => {
    if (!cardCanvas) return;
    const link = document.createElement('a');
    link.download = `furcard-${(petName || 'pet').toLowerCase().replace(/\s+/g, '-')}.png`;
    link.href = cardCanvas.toDataURL('image/png');
    link.click();
  };

  const matchedTwin = matches[selectedTwinIdx]?.twin || twins[0] || null;
  const positiveAttrs = activeCrop
    ? Object.entries(activeCrop.prediction.attrProbs).sort((a, b) => b[1] - a[1])
    : [];

  return (
    <div className="space-y-6">
      {/* Top Upload & Sample Strip */}
      <div className="glass-card rounded-3xl p-6">
        <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-teal-900/10 px-3 py-1 text-xs font-bold text-teal-900">
              <Sparkles className="h-3.5 w-3.5 text-amber-500" />
              Premium Feature · 100% Browser ONNX Vision (0 Server Cost)
            </div>
            <h2 className="mt-2 font-display text-3xl font-bold text-teal-950">
              PawStudio: Score, Smart-Crop & Sponsor-a-Twin
            </h2>
            <p className="mt-1 max-w-2xl text-sm text-ink-500">
              Upload any fresh pet photo to run our multi-task MobileNetV3 model live in WebAssembly.
              Get a calibrated Pawpularity score, real Grad-CAM attention map, 5-crop AI optimizer,
              Shelter-Twin match, and a collectible FurCard that funds a Malaysian shelter animal.
            </p>
          </div>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={running || !modelReady}
              className="inline-flex items-center justify-center gap-2 rounded-2xl bg-teal-900 px-5 py-3 text-sm font-bold text-cream-50 shadow-md transition hover:bg-teal-800 disabled:opacity-60"
            >
              {running ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Upload className="h-4 w-4" />
              )}
              {running ? 'Running ONNX (5 crops)…' : 'Upload Pet Photo'}
            </button>
          </div>
        </div>

        {/* Sample Pills */}
        {twins.length > 0 && (
          <div className="mt-5 flex flex-wrap items-center gap-2.5 border-t border-teal-900/10 pt-4">
            <span className="text-xs font-semibold text-ink-500">Instant demo photos (credited PetFinder.my):</span>
            {twins.slice(0, 4).map((t) => (
              <button
                key={t.id}
                onClick={() => analyzeImageSrc(`${import.meta.env.BASE_URL}samples/${t.imageFile}`, t.name)}
                disabled={running || !modelReady}
                className="inline-flex items-center gap-2 rounded-full border border-teal-900/10 bg-white py-1 pl-1 pr-3 text-xs font-semibold text-ink-700 transition hover:border-teal-700 hover:bg-cream-50"
              >
                <img
                  src={`${import.meta.env.BASE_URL}samples/${t.imageFile}`}
                  alt={t.name}
                  className="h-6 w-6 rounded-full object-cover"
                />
                {t.name} ({t.species})
              </button>
            ))}
          </div>
        )}

        {(error || modelError) && (
          <div className="mt-4 rounded-xl border border-coral-500/30 bg-coral-500/10 px-4 py-2.5 text-sm font-medium text-coral-600">
            {error || modelError}
          </div>
        )}
      </div>

      {/* Results Workspace */}
      {result && activeCrop ? (
        <div className="grid gap-6 lg:grid-cols-12">
          {/* Left: Grad-CAM + Score + Attributes */}
          <div className="space-y-6 lg:col-span-5">
            <div className="glass-card rounded-3xl p-5">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 text-sm font-bold text-teal-950">
                  <Flame className="h-4 w-4 text-coral-500" />
                  In-Graph Grad-CAM Inspector
                </div>
                <button
                  onClick={() => setShowHeatmap((v) => !v)}
                  className={`rounded-full px-3 py-1 text-xs font-bold transition ${
                    showHeatmap
                      ? 'bg-coral-500 text-white'
                      : 'bg-cream-200 text-ink-700 hover:bg-cream-300'
                  }`}
                >
                  {showHeatmap ? 'Heatmap: ON' : 'Heatmap: OFF'}
                </button>
              </div>
              <div className="relative mt-3 overflow-hidden rounded-2xl border border-teal-900/10 bg-teal-950/5">
                <canvas ref={heatmapRef} className="w-full" />
                <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between rounded-xl bg-teal-950/80 px-3.5 py-2 text-cream-50 backdrop-blur-sm">
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-amber-400">
                      Pawpularity Score
                    </div>
                    <div className="flex items-baseline gap-2">
                      <span className="font-display text-2xl font-bold">
                        {activeCrop.prediction.pawpularity.toFixed(1)}
                      </span>
                      <span className="text-xs text-cream-200/80">
                        80% CI [{activeCrop.prediction.interval80[0]}–{activeCrop.prediction.interval80[1]}]
                      </span>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-[10px] uppercase tracking-wider text-cream-200/70">Latency</div>
                    <div className="font-mono text-xs font-semibold text-amber-400">
                      {activeCrop.prediction.latencyMs} ms
                    </div>
                  </div>
                </div>
              </div>

              {/* AI Smart-Crop Selector */}
              <div className="mt-4">
                <div className="flex items-center justify-between text-xs font-bold text-teal-950">
                  <span className="inline-flex items-center gap-1.5">
                    <Wand2 className="h-3.5 w-3.5 text-teal-700" />
                    AI Smart-Crop Candidates
                  </span>
                  <span className="rounded-full bg-teal-600/15 px-2.5 py-0.5 text-teal-700">
                    {result.liftPts >= 0 ? `+${result.liftPts}` : result.liftPts} pts vs centered
                  </span>
                </div>
                <div className="mt-2.5 grid grid-cols-5 gap-2">
                  {result.candidates.map((c) => {
                    const isBest = c.id === result.best.id;
                    const isActive =
                      selectedCropId === 'best' ? isBest : selectedCropId === c.id;
                    return (
                      <button
                        key={c.id}
                        onClick={() => setSelectedCropId(c.id)}
                        className={`group relative overflow-hidden rounded-xl border-2 transition ${
                          isActive
                            ? 'border-teal-800 shadow-md'
                            : 'border-transparent opacity-75 hover:opacity-100'
                        }`}
                        title={`${c.label}: ${c.prediction.pawpularity.toFixed(1)}`}
                      >
                        <img src={c.previewDataUrl} alt={c.label} className="aspect-square w-full object-cover" />
                        <div className="bg-teal-950/85 py-0.5 text-center font-mono text-[10px] font-bold text-cream-50">
                          {c.prediction.pawpularity.toFixed(0)}
                          {isBest ? '★' : ''}
                        </div>
                      </button>
                    );
                  })}
                </div>
                <p className="mt-1.5 text-[11px] text-ink-500">
                  Showing: <strong>{activeCrop.label}</strong> — evaluated live across 5 framing hypotheses through MobileNetV3 ONNX.
                </p>
              </div>
            </div>

            {/* 12 Composition Attributes */}
            <div className="glass-card rounded-3xl p-5">
              <div className="flex items-center gap-2 text-sm font-bold text-teal-950">
                <Layers className="h-4 w-4 text-teal-700" />
                12 Photo-Composition Signals
              </div>
              <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2.5">
                {positiveAttrs.map(([name, val]) => {
                  const pct = Math.round(val * 100);
                  const isNegativeCue = ['Blur', 'Occlusion', 'Collage', 'Info'].includes(name);
                  const barColor = isNegativeCue
                    ? pct > 40
                      ? 'bg-coral-500'
                      : 'bg-ink-500/40'
                    : pct > 55
                    ? 'bg-teal-600'
                    : 'bg-amber-500/80';
                  return (
                    <div key={name}>
                      <div className="flex justify-between text-[11px] font-semibold">
                        <span className="text-ink-700">{name}</span>
                        <span className="font-mono text-ink-500">{pct}%</span>
                      </div>
                      <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-cream-200">
                        <div className={`h-full rounded-full ${barColor}`} style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Middle: Shelter-Twin Match */}
          <div className="space-y-6 lg:col-span-3">
            <div className="glass-card rounded-3xl p-5">
              <div className="flex items-center gap-2 text-sm font-bold text-teal-950">
                <HeartHandshake className="h-4 w-4 text-coral-500" />
                Matched Shelter Twins
              </div>
              <p className="mt-1 text-xs text-ink-500">
                Nearest high-need animals by 128-d L2 embedding cosine similarity.
              </p>
              <div className="mt-3 space-y-3">
                {matches.map((m, idx) => (
                  <button
                    key={m.twin.id}
                    onClick={() => setSelectedTwinIdx(idx)}
                    className={`w-full rounded-2xl border p-2.5 text-left transition ${
                      selectedTwinIdx === idx
                        ? 'border-teal-800 bg-teal-900/5 shadow-sm'
                        : 'border-teal-900/10 bg-white hover:border-teal-700/40'
                    }`}
                  >
                    <div className="flex items-center gap-3">
                      <img
                        src={`${import.meta.env.BASE_URL}samples/${m.twin.imageFile}`}
                        alt={m.twin.name}
                        className="h-14 w-14 rounded-xl object-cover"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-1">
                          <span className="truncate text-sm font-bold text-teal-950">
                            {m.twin.name}
                          </span>
                          <span className="rounded-full bg-amber-400/25 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-600">
                            {m.similarity}%
                          </span>
                        </div>
                        <div className="text-[11px] text-ink-500">
                          {m.twin.species} · {m.twin.ageMonths}m · {m.twin.state}
                        </div>
                        <div className="mt-1 text-[10px] font-semibold text-coral-600">
                          {Math.round(m.twin.predictedLongStay * 100)}% long-stay risk · ~RM{m.twin.milestonesRM} care gap
                        </div>
                      </div>
                    </div>
                  </button>
                ))}
              </div>
              <p className="mt-3 text-[10px] text-ink-500">
                Sample thumbnails credited to PetFinder.my historical adoption dataset (non-downloadable preview).
              </p>
            </div>
          </div>

          {/* Right: Collectible FurCard & Unlock */}
          <div className="lg:col-span-4">
            <div className="glass-card rounded-3xl p-5">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-sm font-bold text-teal-950">
                  <Camera className="h-4 w-4 text-amber-500" />
                  Collectible FurCard
                </span>
                {cardUnlocked ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-teal-600/15 px-2.5 py-0.5 text-[11px] font-bold text-teal-700">
                    <CheckCircle2 className="h-3 w-3" /> HD Unlocked
                  </span>
                ) : (
                  <span className="rounded-full bg-amber-400/20 px-2.5 py-0.5 text-[11px] font-bold text-amber-600">
                    RM12 / $2.80
                  </span>
                )}
              </div>

              <div className="mt-3">
                <label className="text-[11px] font-semibold text-ink-500">Pet Name on Card</label>
                <input
                  type="text"
                  value={petName}
                  onChange={(e) => setPetName(e.target.value)}
                  maxLength={18}
                  className="mt-1 w-full rounded-xl border border-teal-900/15 bg-white px-3 py-2 text-sm font-semibold text-teal-950 focus:border-teal-700 focus:outline-none"
                />
              </div>

              <div className="mt-4">
                <FurCardCanvas
                  crop={activeCrop}
                  petName={petName}
                  matchedTwin={matchedTwin}
                  unlocked={cardUnlocked}
                  onCanvasReady={setCardCanvas}
                />
              </div>

              <div className="mt-4 space-y-2.5">
                {!cardUnlocked ? (
                  <button
                    onClick={() => setCheckoutOpen(true)}
                    className="flex w-full items-center justify-center gap-2 rounded-2xl bg-amber-500 px-4 py-3 text-sm font-extrabold text-teal-950 shadow-md transition hover:bg-amber-400"
                  >
                    <Sparkles className="h-4 w-4" />
                    Sponsor {matchedTwin?.name || 'Shelter Twin'} (RM12) & Unlock HD
                  </button>
                ) : (
                  <button
                    onClick={handleDownloadCard}
                    className="flex w-full items-center justify-center gap-2 rounded-2xl bg-teal-900 px-4 py-3 text-sm font-bold text-cream-50 shadow-md transition hover:bg-teal-800"
                  >
                    <Download className="h-4 w-4" />
                    Download Watermark-Free HD FurCard (PNG)
                  </button>
                )}
                <p className="text-center text-[11px] text-ink-500">
                  Purely digital PNG deliverable · 80–90% net proceeds digitally fund vet/food vouchers
                </p>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="glass-card flex min-h-[260px] flex-col items-center justify-center rounded-3xl p-8 text-center">
          <Loader2 className="h-8 w-8 animate-spin text-teal-700" />
          <p className="mt-3 text-sm font-semibold text-teal-950">
            {modelReady
              ? 'Scoring your photo with MobileNetV3 ONNX in WebAssembly…'
              : 'Loading quantized multi-task ONNX model into browser memory…'}
          </p>
          <p className="mt-1 text-xs text-ink-500">
            Zero images ever leave your device — 100% client-side inference.
          </p>
        </div>
      )}

      <CheckoutModal
        open={checkoutOpen}
        onClose={() => setCheckoutOpen(false)}
        title={`Sponsor ${matchedTwin?.name || 'Shelter Twin'} · HD FurCard`}
        subtitle="Unlocks your watermark-free collectible FurCard and routes digital care credit to the matched animal's rescuer."
        amountRM={12}
        recipient={`${matchedTwin?.state || 'Selangor'} Verified Rescuer`}
        stream="PawStudio FurCard"
        onSuccess={(entry) => {
          setCardUnlocked(true);
          onAddLedger(entry);
        }}
      />
    </div>
  );
}
