#!/usr/bin/env python3
"""Generate a crisp 1280x720 cover image & 1080p narrated demo video from real screenshots + metrics."""
import json, pathlib, shutil, subprocess, sys, os

ROOT = pathlib.Path(__file__).resolve().parent.parent
DELIV = ROOT / "deliverables"
SHOTS = DELIV / "screenshots"
FIGS = ROOT / "artifacts" / "export" / "figures"
METRICS_PATH = ROOT / "artifacts" / "export" / "metrics_summary.json"
TMP = DELIV / "_video_build"

def ensure_pil():
    try:
        import PIL
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pillow"])

ensure_pil()
from PIL import Image, ImageDraw, ImageFont

def get_font(size, bold=False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

def get_serif(size):
    for p in ["/System/Library/Fonts/Supplemental/Georgia Bold.ttf", "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return get_font(size, bold=True)

def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}

def build_cover():
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), (11, 61, 59))
    draw = ImageDraw.Draw(img)
    # Soft gradient feel
    for y in range(H):
        t = y / H
        r = int(11 * (1 - t) + 18 * t)
        g = int(61 * (1 - t) + 40 * t)
        b = int(59 * (1 - t) + 37 * t)
        draw.line([(0, y), (W, y)], fill=(r, g, b))

    m = load_metrics()
    m1_rmse = m.get("model1", {}).get("multitask_rmse", 0)
    m2_auc = m.get("model2", {}).get("mm_longstay_auc", 0)
    m4_ood = m.get("model4", {}).get("ood_recall", 0) * 100
    p50 = m.get("unit_economics", {}).get("scenarios", {}).get("p50_net_usd", 0)

    # Gold pill
    draw.rounded_rectangle([64, 58, 430, 96], radius=19, fill=(251, 191, 36))
    draw.text((84, 67), "PETFINDER.MY · AI FUR GOOD HACKATHON", fill=(11, 61, 59), font=get_font(16, bold=True))

    draw.text((64, 128), "FurFund AI", fill=(255, 253, 249), font=get_serif(78))
    draw.text((64, 224), "Zero-Server Digital Fundraising Intelligence", fill=(251, 191, 36), font=get_font(30, bold=True))
    draw.text((64, 274), "4 real ML models running 100% client-side in WebAssembly & JS", fill=(238, 219, 195), font=get_font(22))
    draw.text((64, 308), "for PetFinder.my, shelters & rescuers — $0.00 / 1,000 MAU hosting", fill=(238, 219, 195), font=get_font(22))

    # 3 metric cards
    cards = [
        (f"RMSE {m1_rmse:.2f}" if m1_rmse else "ONNX Vision", "Multi-Task MobileNetV3\n+ In-Graph Grad-CAM"),
        (f"AUC {m2_auc:.3f}" if m2_auc else "Multi-Modal", "Long-Stay Risk (>100d)\nRescuerID GroupKFold"),
        (f"${p50:.0f} / 1k MAU" if p50 else "$0.00 Infra", f"P50 Net Raised vs $0 Cost\nOOD Bot Recall: {m4_ood:.0f}%"),
    ]
    cx = 64
    for big, sub in cards:
        draw.rounded_rectangle([cx, 392, cx + 225, 520], radius=18, fill=(20, 82, 78), outline=(251, 191, 36), width=2)
        draw.text((cx + 18, 412), big, fill=(251, 191, 36), font=get_font(26, bold=True))
        draw.text((cx + 18, 456), sub, fill=(253, 248, 240), font=get_font(15))
        cx += 242

    # Embed real PawStudio screenshot on the right if available
    s1 = SHOTS / "01_pawstudio.png"
    if s1.exists():
        shot = Image.open(s1).convert("RGB")
        shot.thumbnail((440, 560), Image.LANCZOS)
        px = W - shot.width - 56
        py = (H - shot.height) // 2 + 12
        draw.rounded_rectangle([px - 10, py - 10, px + shot.width + 10, py + shot.height + 10], radius=20, fill=(255, 253, 249))
        img.paste(shot, (px, py))

    draw.text((64, 616), "MIT Open-Source · Zero Scraping · Purely Digital Vouchers · Live Demo on GitHub Pages", fill=(200, 224, 219), font=get_font(17))
    draw.text((64, 646), "harrisonyangkuang.github.io/furfund-ai  |  github.com/HarrisonYangKuang/furfund-ai", fill=(251, 191, 36), font=get_font(17, bold=True))

    out = DELIV / "cover.png"
    img.save(out, "PNG")
    print(f"Saved cover image: {out} ({out.stat().st_size/1024:.1f} KB)")

def make_slide(bg_img_path, title, subtitle, badge, caption, out_path, is_chart=False):
    W, H = 1920, 1080
    canvas = Image.new("RGB", (W, H), (253, 248, 240))
    draw = ImageDraw.Draw(canvas)

    # Top header bar
    draw.rectangle([0, 0, W, 118], fill=(11, 61, 59))
    draw.rounded_rectangle([48, 30, 310, 66], radius=18, fill=(251, 191, 36))
    draw.text((66, 38), badge.upper(), fill=(11, 61, 59), font=get_font(18, bold=True))
    draw.text((336, 26), title, fill=(255, 253, 249), font=get_serif(42))
    draw.text((336, 76), subtitle, fill=(238, 219, 195), font=get_font(22))

    # Main content frame
    content_top, content_bot = 142, 956
    avail_w, avail_h = W - 96, content_bot - content_top
    if bg_img_path and pathlib.Path(bg_img_path).exists():
        pic = Image.open(bg_img_path).convert("RGB")
        if is_chart:
            scale = min(avail_w / pic.width, avail_h / pic.height)
        else:
            scale = min(avail_w / pic.width, avail_h / pic.height)
        nw, nh = int(pic.width * scale), int(pic.height * scale)
        pic = pic.resize((nw, nh), Image.LANCZOS)
        px = (W - nw) // 2
        py = content_top + (avail_h - nh) // 2
        draw.rounded_rectangle([px - 8, py - 8, px + nw + 8, py + nh + 8], radius=18, fill=(255, 255, 255), outline=(11, 61, 59), width=2)
        canvas.paste(pic, (px, py))

    # Bottom caption strip
    draw.rectangle([0, 972, W, H], fill=(20, 40, 37))
    draw.text((54, 1002), caption, fill=(255, 253, 249), font=get_font(26, bold=True))
    draw.text((W - 390, 1008), "FurFund AI · Contest Entry (Demo)", fill=(251, 191, 36), font=get_font(20, bold=True))

    canvas.save(out_path, "PNG")

def make_intro_slide(out_path):
    W, H = 1920, 1080
    img = Image.new("RGB", (W, H), (11, 61, 59))
    draw = ImageDraw.Draw(img)
    for y in range(H):
        t = y / H
        draw.line([(0, y), (W, y)], fill=(int(11 + 8*t), int(61 - 20*t), int(59 - 22*t)))
    m = load_metrics()
    draw.rounded_rectangle([120, 150, 620, 206], radius=28, fill=(251, 191, 36))
    draw.text((150, 165), "PETFINDER.MY – AI FUR GOOD ENTRY", fill=(11, 61, 59), font=get_font(24, bold=True))
    draw.text((120, 250), "FurFund AI", fill=(255, 253, 249), font=get_serif(118))
    draw.text((120, 405), "Zero-Server, Multi-Modal Fundraising Intelligence", fill=(251, 191, 36), font=get_font(44, bold=True))
    draw.text((120, 475), "Helping PetFinder.my, shelters & rescuers raise more online — at $0.00 / 1,000 MAU.", fill=(238, 219, 195), font=get_font(30))

    items = [
        ("1. PawStudio", "Multi-Task MobileNetV3 ONNX + Grad-CAM + AI Smart-Crop + RM12 FurCard"),
        ("2. RescueBoost", "Multi-Modal LightGBM (>100d risk) + Counterfactuals + Digital Vet Vouchers"),
        ("3. PawQuest", "Rate-to-Feed Sponsor Match Arena + Real-Time Anti-Bot Defense"),
        ("4. Budget Proof", f"P50 ${m.get('unit_economics',{}).get('scenarios',{}).get('p50_net_usd',0):.0f} net raised / 1k MAU vs $0.00 static CDN cost"),
    ]
    iy = 580
    for head, desc in items:
        draw.rounded_rectangle([120, iy, 1800, iy + 78], radius=16, fill=(19, 80, 76))
        draw.text((155, iy + 22), head, fill=(251, 191, 36), font=get_font(28, bold=True))
        draw.text((440, iy + 24), desc, fill=(255, 253, 249), font=get_font(25))
        iy += 96
    img.save(out_path, "PNG")

def build_video():
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    m = load_metrics()
    m1_r = m.get("model1", {}).get("multitask_rmse", 0)
    m1_mb = m.get("model1", {}).get("onnx_size_mb", 0)
    m2_a = m.get("model2", {}).get("mm_longstay_auc", 0)
    m2_lk = m.get("model2", {}).get("leakage_gap_auc", 0)
    m4_o = m.get("model4", {}).get("ood_recall", 0) * 100
    p50 = m.get("unit_economics", {}).get("scenarios", {}).get("p50_net_usd", 0)

    segments = [
        {
            "id": "01_intro",
            "narration": "Meet FurFund AI, an open-source, zero-server digital fundraising system built for PetFinder dot my, animal shelters, and individual rescuers. Four real machine learning models run completely inside the visitor's browser, keeping hosting and inference cost at zero dollars per thousand monthly active users.",
            "make": lambda p: make_intro_slide(p),
        },
        {
            "id": "02_pawstudio",
            "narration": f"First, PawStudio. Pet owners upload any fresh photo and our quantized MobileNetV3 model scores Pawpularity locally in WebAssembly, weighing only {m1_mb:.1f} megabytes with an RMSE of {m1_r:.2f}. It renders a real in-graph Grad-CAM heatmap, tests five smart-crop frames live, matches visually similar high-need shelter twins, and unlocks a watermark-free collectible FurCard for a simulated twelve Ringgit donation.",
            "make": lambda p: make_slide(SHOTS / "01_pawstudio.png", "PawStudio: Live ONNX Vision & FurCard", f"MobileNetV3 ({m1_mb:.1f} MB) · In-Graph Grad-CAM · 5-Crop AI Optimizer · Twin Matching", "Module 1 · Live", "Upload any photo → real Pawpularity + 80% CI + Smart-Crop lift + RM12 digital FurCard", p),
        },
        {
            "id": "03_rescueboost",
            "narration": f"Second, RescueBoost fuses tabular profile attributes, TF-IDF and SVD listing text, and Model 1 vision embeddings in a calibrated LightGBM engine reaching {m2_a:.3f} AUROC under strict Rescuer ID Group K-Fold validation. Rescuers toggle counterfactual what-if interventions to inspect predicted stays, then turn specific care gaps like vaccines or sterilization into sponsorable digital vet vouchers.",
            "make": lambda p: make_slide(SHOTS / "02_rescueboost.png", "RescueBoost: Long-Stay Risk & Care Vouchers", f"Multi-Modal LightGBM (AUROC {m2_a:.3f}) · Counterfactual What-Ifs · Digital Vet Escrow", "Module 2 · Live", "Predicts >100-day stay risk live & converts medical care gaps into digital vouchers", p),
        },
        {
            "id": "04_embed",
            "narration": "RescueBoost also ships as a lightweight, copy-paste iframe widget that drops cleanly into any PetFinder listing page or shelter website with zero backend infrastructure or physical shipping logistics.",
            "make": lambda p: make_slide(SHOTS / "05_embed_widget.png", "Embeddable PetFinder.my Care Widget", "Zero-Server iframe Add-On · Purely Digital Care Goal · Instant Checkout Route", "Plugin Mode", "Standalone ?embed=widget view ready to integrate into PetFinder.my listings", p),
        },
        {
            "id": "05_pawquest",
            "narration": f"Third, PawQuest turns photo rating into recurring corporate sponsor funding while defending against bots. Every verified human comparison unlocks fifty sen from mock sponsor pools. Our real-time anti-bot LightGBM guard tracks pointer curvature, timing entropy, and attention checks, catching {m4_o:.0f} percent of unseen stealth bot attacks during stress tests.",
            "make": lambda p: make_slide(SHOTS / "03_pawquest_antibot.png", "PawQuest: Rate-to-Feed & Anti-Bot Guard", f"Human Telemetry Defense · Unseen OOD Stealth Bot Recall: {m4_o:.0f}% · Pool Protected", "Module 3 · Live", "1-click Bot Attack Simulator blocks scripted drains & preserves corporate match funds", p),
        },
        {
            "id": "06_validation",
            "narration": f"All models are rigorously validated in our public reproducible Kaggle Notebook. Under strict Rescuer ID Group K-Fold, we quantified a {m2_lk:.3f} AUROC inflation caused by naive random splits, demonstrating honest, leak-free evaluation alongside temperature calibration and subgroup equity audits.",
            "make": lambda p: make_slide(FIGS / "fig2_adoption_ablation_leakage.png", "Rigorous Validation & Rescuer-Leakage Audit", f"Naive CV inflates AUROC by +{m2_lk:.3f} · Real Multi-Modal Gain · Top Feature Gains", "Kaggle Notebook", "Full ablation ladder & honest error analysis verified end-to-end in public notebook", p, is_chart=True),
        },
        {
            "id": "07_economics",
            "narration": f"Finally, ten thousand Monte Carlo trials per thousand monthly active users estimate a median net fundraising return of {p50:.0f} US dollars against zero dollars in static hosting and inference cost, or just eight cents with optional Cloudflare Workers storage. Try the live MIT open-source app on GitHub Pages today. Thank you!",
            "make": lambda p: make_slide(FIGS / "fig6_unit_economics_mc.png", "Unit Economics: 10,000-Trial Monte Carlo", f"Median Net Raised: ${p50:.0f} / 1k MAU vs $0.00 Static CDN ($0.08 Workers+D1)", "Budget Proof", "MIT Open-Source · Live at harrisonyangkuang.github.io/furfund-ai", p, is_chart=True),
        },
    ]

    seg_mp4s = []
    for seg in segments:
        png = TMP / f"{seg['id']}.png"
        aiff = TMP / f"{seg['id']}.aiff"
        mp4 = TMP / f"{seg['id']}.mp4"
        seg["make"](png)
        # Generate crisp narration via macOS say (Samantha voice, clear pace)
        subprocess.run(["say", "-v", "Samantha", "-r", "178", "-o", str(aiff), seg["narration"]], check=True)
        # Measure exact duration + 0.6s breathing room
        dur_str = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(aiff)],
            text=True
        ).strip()
        dur = float(dur_str) + 0.6
        # Encode segment to 1080p H.264 + AAC
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-t", f"{dur:.2f}", "-i", str(png),
            "-i", str(aiff),
            "-filter_complex", "[1:a]apad=pad_dur=0.6,loudnorm=I=-16:TP=-1.5:LRA=11[a]",
            "-map", "0:v", "-map", "[a]",
            "-c:v", "libx264", "-tune", "stillimage", "-r", "30", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
            "-shortest", str(mp4)
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        seg_mp4s.append(mp4)
        print(f"Built segment {seg['id']} ({dur:.1f}s)")

    concat_txt = TMP / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_mp4s) + "\n")
    out_mp4 = DELIV / "furfund-ai-demo.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", "-movflags", "+faststart", str(out_mp4)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    total_dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out_mp4)],
        text=True
    ).strip())
    print(f"FINAL VIDEO: {out_mp4} | duration={total_dur:.1f}s | size={out_mp4.stat().st_size/1e6:.2f} MB")
    assert total_dur <= 178.0, f"Video exceeds 3 minutes: {total_dur:.1f}s"

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("cover", "all"):
        build_cover()
    if mode in ("video", "all"):
        build_video()
