import { useState } from 'react';
import { CheckCircle2, CreditCard, ShieldCheck, Smartphone, Landmark, X } from 'lucide-react';
import type { ImpactLedgerEntry } from '../ml/types';

interface CheckoutModalProps {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle: string;
  amountRM: number;
  recipient: string;
  stream: ImpactLedgerEntry['stream'];
  onSuccess: (entry: ImpactLedgerEntry) => void;
}

export function CheckoutModal({
  open,
  onClose,
  title,
  subtitle,
  amountRM,
  recipient,
  stream,
  onSuccess,
}: CheckoutModalProps) {
  const [method, setMethod] = useState<'fpx' | 'tng' | 'card'>('fpx');
  const [processing, setProcessing] = useState(false);
  const [done, setDone] = useState(false);
  const [customTip, setCustomTip] = useState<number>(0);

  if (!open) return null;

  const grossRM = +(amountRM + customTip).toFixed(2);
  const usd = +(grossRM / 4.3).toFixed(2);
  const gatewayRM = +(method === 'fpx' ? Math.min(1.0, grossRM * 0.015) : grossRM * 0.029 + 0.5).toFixed(2);
  const platformRM = +(grossRM * 0.05).toFixed(2);
  const shelterRM = +(grossRM - gatewayRM - platformRM).toFixed(2);

  const handlePay = () => {
    setProcessing(true);
    setTimeout(() => {
      const entry: ImpactLedgerEntry = {
        id: `SIM-${Math.random().toString(36).slice(2, 8).toUpperCase()}`,
        timestamp: new Date().toLocaleTimeString(),
        stream,
        label: title,
        grossRM,
        shelterRM,
        platformRM,
        gatewayRM,
        recipient,
      };
      setProcessing(false);
      setDone(true);
      onSuccess(entry);
    }, 650);
  };

  const resetAndClose = () => {
    setDone(false);
    setProcessing(false);
    setCustomTip(0);
    onClose();
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-teal-950/55 p-4 backdrop-blur-sm">
      <div className="relative w-full max-w-md rounded-2xl border border-teal-900/10 bg-cream-50 p-6 shadow-2xl">
        <button
          onClick={resetAndClose}
          className="absolute right-4 top-4 rounded-full p-1.5 text-ink-500 hover:bg-cream-200 hover:text-ink-900"
          aria-label="Close checkout"
        >
          <X className="h-5 w-5" />
        </button>

        {!done ? (
          <>
            <div className="mb-1 inline-flex items-center gap-1.5 rounded-full bg-amber-400/20 px-2.5 py-0.5 text-xs font-semibold text-amber-600">
              <ShieldCheck className="h-3.5 w-3.5" />
              Simulated Sandbox Checkout — No Real Charge
            </div>
            <h3 className="mt-2 font-display text-2xl font-bold text-teal-950">{title}</h3>
            <p className="mt-1 text-sm text-ink-500">{subtitle}</p>

            {/* Payment Method Tabs */}
            <div className="mt-5 grid grid-cols-3 gap-2">
              {[
                { id: 'fpx', label: 'FPX Bank', icon: Landmark },
                { id: 'tng', label: "Touch 'n Go", icon: Smartphone },
                { id: 'card', label: 'Card / Stripe', icon: CreditCard },
              ].map((opt) => {
                const Icon = opt.icon;
                const active = method === opt.id;
                return (
                  <button
                    key={opt.id}
                    onClick={() => setMethod(opt.id as 'fpx' | 'tng' | 'card')}
                    className={`flex flex-col items-center gap-1 rounded-xl border p-2.5 text-xs font-semibold transition ${
                      active
                        ? 'border-teal-800 bg-teal-900 text-cream-50 shadow-sm'
                        : 'border-teal-900/10 bg-white text-ink-700 hover:border-teal-700/40'
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    {opt.label}
                  </button>
                );
              })}
            </div>

            {/* Optional Tip */}
            <div className="mt-4">
              <div className="text-xs font-semibold text-ink-500">Optional extra care tip</div>
              <div className="mt-1.5 flex gap-2">
                {[0, 5, 10, 20].map((tip) => (
                  <button
                    key={tip}
                    onClick={() => setCustomTip(tip)}
                    className={`flex-1 rounded-lg border py-1.5 text-xs font-semibold transition ${
                      customTip === tip
                        ? 'border-amber-500 bg-amber-400/20 text-teal-950'
                        : 'border-teal-900/10 bg-white text-ink-700 hover:bg-cream-100'
                    }`}
                  >
                    {tip === 0 ? 'None' : `+RM${tip}`}
                  </button>
                ))}
              </div>
            </div>

            {/* Transparent Split Breakdown */}
            <div className="mt-4 rounded-xl bg-cream-200/60 p-3.5 text-xs">
              <div className="flex justify-between font-semibold text-teal-950">
                <span>Direct to {recipient}</span>
                <span>RM{shelterRM.toFixed(2)} ({Math.round((shelterRM / grossRM) * 100)}%)</span>
              </div>
              <div className="mt-1.5 flex justify-between text-ink-500">
                <span>PetFinder.my AI Infra & Ops (5%)</span>
                <span>RM{platformRM.toFixed(2)}</span>
              </div>
              <div className="mt-1 flex justify-between text-ink-500">
                <span>Estimated Gateway Fee ({method.toUpperCase()})</span>
                <span>RM{gatewayRM.toFixed(2)}</span>
              </div>
              <div className="mt-2.5 flex justify-between border-t border-teal-900/10 pt-2 text-sm font-bold text-teal-950">
                <span>Total (Simulated)</span>
                <span>
                  RM{grossRM.toFixed(2)} <span className="font-normal text-ink-500">(~${usd.toFixed(2)})</span>
                </span>
              </div>
            </div>

            <button
              onClick={handlePay}
              disabled={processing}
              className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-teal-900 px-4 py-3 text-sm font-bold text-cream-50 shadow-md transition hover:bg-teal-800 disabled:opacity-60"
            >
              {processing ? 'Processing simulated receipt…' : `Complete Simulated RM${grossRM.toFixed(2)} Gift`}
            </button>
            <p className="mt-2.5 text-center text-[11px] text-ink-500">
              Purely digital voucher/credit flow · Zero physical shipping or warehousing · Demo ledger only
            </p>
          </>
        ) : (
          <div className="py-4 text-center">
            <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-teal-600/15 text-teal-700">
              <CheckCircle2 className="h-8 w-8" />
            </div>
            <h3 className="mt-3 font-display text-2xl font-bold text-teal-950">Thank You! Impact Logged</h3>
            <p className="mt-1 text-sm text-ink-500">
              Simulated RM{shelterRM.toFixed(2)} routed digitally to <strong>{recipient}</strong>.
            </p>
            <div className="mt-4 rounded-xl border border-teal-900/10 bg-white p-3 text-xs text-ink-700">
              Your HD watermark-free deliverable & digital receipt are now unlocked in this browser session.
            </div>
            <button
              onClick={resetAndClose}
              className="mt-5 w-full rounded-xl bg-teal-900 px-4 py-2.5 text-sm font-bold text-cream-50 hover:bg-teal-800"
            >
              Continue to Unlocked Reward
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
