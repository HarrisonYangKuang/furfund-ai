import { HeartHandshake, Sparkles, ShieldCheck } from 'lucide-react';
import { LIVE_URL } from '../data/constants';

interface EmbedWidgetProps {
  petName: string;
  riskPct: number;
}

export function EmbedWidget({ petName, riskPct }: EmbedWidgetProps) {
  const tier = riskPct >= 45 ? 'Critical' : riskPct >= 32 ? 'High' : riskPct >= 20 ? 'Moderate' : 'Low';
  return (
    <div className="flex min-h-screen items-center justify-center bg-transparent p-3">
      <div className="w-full max-w-md rounded-2xl border border-teal-900/15 bg-cream-50 p-4 shadow-soft">
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="inline-flex items-center gap-1 rounded-full bg-coral-500/15 px-2.5 py-0.5 text-[10px] font-bold text-coral-600">
              <Sparkles className="h-3 w-3" />
              FurFund AI Embed Widget · Demo
            </div>
            <h3 className="mt-1.5 font-display text-xl font-bold text-teal-950">
              Help {petName} Leave the Shelter Faster
            </h3>
            <p className="mt-0.5 text-xs text-ink-500">
              Model-estimated <strong>{riskPct}%</strong> &gt;100-day stay risk ({tier} priority). Direct digital vet &amp; food vouchers available.
            </p>
          </div>
          <div className="rounded-xl bg-teal-900 px-3 py-2 text-center text-cream-50">
            <div className="text-[10px] uppercase text-amber-400">Care Goal</div>
            <div className="font-mono text-sm font-bold">RM45</div>
          </div>
        </div>
        <div className="mt-3 flex items-center justify-between gap-2">
          <div className="inline-flex items-center gap-1 text-[10px] text-ink-500">
            <ShieldCheck className="h-3.5 w-3.5 text-teal-600" />
            0 server cost · Not official PetFinder.my
          </div>
          <a
            href={LIVE_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-xl bg-amber-500 px-3.5 py-2 text-xs font-extrabold text-teal-950 hover:bg-amber-400"
          >
            <HeartHandshake className="h-3.5 w-3.5" />
            Sponsor Care Voucher
          </a>
        </div>
      </div>
    </div>
  );
}
