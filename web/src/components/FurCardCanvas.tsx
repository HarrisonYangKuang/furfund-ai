import { useEffect, useRef } from 'react';
import type { CropCandidate, ShelterTwin } from '../ml/types';

interface FurCardCanvasProps {
  crop: CropCandidate;
  petName: string;
  matchedTwin?: ShelterTwin | null;
  unlocked: boolean;
  onCanvasReady?: (canvas: HTMLCanvasElement) => void;
}

export function FurCardCanvas({
  crop,
  petName,
  matchedTwin,
  unlocked,
  onCanvasReady,
}: FurCardCanvasProps) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 720;
    const H = 900;
    canvas.width = W;
    canvas.height = H;

    // Background gradient
    const bg = ctx.createLinearGradient(0, 0, W, H);
    bg.addColorStop(0, '#0B3D3B');
    bg.addColorStop(0.58, '#08312F');
    bg.addColorStop(1, '#1A2421');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Subtle warm glow orb
    const orb = ctx.createRadialGradient(W * 0.82, H * 0.14, 10, W * 0.82, H * 0.14, 280);
    orb.addColorStop(0, 'rgba(251, 191, 36, 0.28)');
    orb.addColorStop(1, 'rgba(251, 191, 36, 0)');
    ctx.fillStyle = orb;
    ctx.fillRect(0, 0, W, H);

    // Frame border
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.55)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.roundRect(24, 24, W - 48, H - 48, 28);
    ctx.stroke();

    // Header
    ctx.fillStyle = '#FBBF24';
    ctx.font = '700 18px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('FURFUND AI · COLLECTIBLE FURCARD', 54, 74);
    ctx.fillStyle = 'rgba(253, 248, 240, 0.72)';
    ctx.font = '500 15px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('PetFinder.my – AI Fur Good Edition', 54, 98);

    const drawTextAndBadge = () => {
      // Score badge
      const score = crop.prediction.pawpularity;
      const tier = score >= 60 ? 'LEGENDARY' : score >= 45 ? 'RADIANT' : 'CHARMING';
      ctx.fillStyle = '#FBBF24';
      ctx.beginPath();
      ctx.roundRect(W - 210, 52, 156, 56, 16);
      ctx.fill();
      ctx.fillStyle = '#0B3D3B';
      ctx.font = '800 24px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(`${score.toFixed(0)}`, W - 190, 86);
      ctx.font = '700 12px "Plus Jakarta Sans", sans-serif';
      ctx.fillText('PAWPULARITY', W - 144, 76);
      ctx.fillText(tier, W - 144, 93);

      // Name
      ctx.fillStyle = '#FFFDF9';
      ctx.font = '700 44px Georgia, serif';
      ctx.fillText((petName || 'Your Pet').slice(0, 18), 54, 682);

      // Top 3 attributes
      const attrs = Object.entries(crop.prediction.attrProbs)
        .filter(([k]) => !['Blur', 'Occlusion', 'Collage', 'Info'].includes(k))
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3);
      let chipX = 54;
      ctx.font = '600 16px "Plus Jakarta Sans", sans-serif';
      for (const [k, v] of attrs) {
        const txt = `${k} ${Math.round(v * 100)}%`;
        const tw = ctx.measureText(txt).width + 26;
        ctx.fillStyle = 'rgba(255, 253, 249, 0.14)';
        ctx.beginPath();
        ctx.roundRect(chipX, 704, tw, 36, 18);
        ctx.fill();
        ctx.fillStyle = '#FDF8F0';
        ctx.fillText(txt, chipX + 13, 728);
        chipX += tw + 10;
      }

      // Twin impact stamp
      ctx.fillStyle = 'rgba(253, 248, 240, 0.08)';
      ctx.beginPath();
      ctx.roundRect(54, 764, W - 108, 80, 16);
      ctx.fill();
      ctx.fillStyle = '#FBBF24';
      ctx.font = '700 14px "Plus Jakarta Sans", sans-serif';
      ctx.fillText('DIGITAL IMPACT STAMP', 76, 794);
      ctx.fillStyle = '#FFFDF9';
      ctx.font = '500 17px "Plus Jakarta Sans", sans-serif';
      const impactText = matchedTwin
        ? `Paired with ${matchedTwin.name} (${matchedTwin.species}, ${matchedTwin.state}) · Smart-Crop: ${crop.label}`
        : `80% Conformal Interval: [${crop.prediction.interval80[0]}–${crop.prediction.interval80[1]}] · Browser ONNX`;
      ctx.fillText(impactText.slice(0, 62), 76, 822);

      // Watermark when locked
      if (!unlocked) {
        ctx.save();
        ctx.translate(W / 2, 390);
        ctx.rotate(-0.42);
        ctx.fillStyle = 'rgba(255, 253, 249, 0.28)';
        ctx.font = '800 54px "Plus Jakarta Sans", sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('PREVIEW · SPONSOR RM12', 0, 0);
        ctx.font = '600 22px "Plus Jakarta Sans", sans-serif';
        ctx.fillText('TO UNLOCK HD WATERMARK-FREE CARD', 0, 38);
        ctx.restore();
      }
      onCanvasReady?.(canvas);
    };

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      ctx.save();
      ctx.beginPath();
      ctx.roundRect(54, 128, W - 108, 500, 24);
      ctx.clip();
      ctx.drawImage(img, 54, 128, W - 108, 500);
      ctx.restore();
      drawTextAndBadge();
    };
    img.onerror = drawTextAndBadge;
    img.src = crop.previewDataUrl;
  }, [crop, petName, matchedTwin, unlocked, onCanvasReady]);

  return (
    <canvas
      ref={ref}
      className="mx-auto w-full max-w-[300px] rounded-2xl border border-teal-900/15 shadow-card"
    />
  );
}
