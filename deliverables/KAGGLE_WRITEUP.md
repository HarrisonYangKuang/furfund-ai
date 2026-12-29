# FurFund AI: Zero-Server, Multi-Modal Fundraising Intelligence for PetFinder.my, Shelters & Rescuers

**Live Demo:** https://harrisonyangkuang.github.io/furfund-ai/  
**Embeddable Widget Preview:** https://harrisonyangkuang.github.io/furfund-ai/?embed=widget&pet=Kopi&risk=38  
**Public GitHub Repo (MIT License):** https://github.com/HarrisonYangKuang/furfund-ai  
**Reproducible Kaggle Notebook:** https://www.kaggle.com/code/yangkuangou/furfund-ai-multimodal-fundraising-pipeline  
**Demo Video (≤3 min):** `[YouTube walkthrough link — exported as deliverables/furfund-ai-demo.mp4]`

> **Disclosure:** Contest entry for *PetFinder.my – AI Fur Good*; not an official PetFinder.my service. Payments, clinic vouchers, and sponsor pools (*PawCare Vet Network*, *KibbleCo Digital*) are **simulated**. Twelve 320px sample thumbnails are credited to PetFinder.my's historical dataset (display only). Zero scraping of `petfinder.my` occurs.

---

## 1. Problem & Approach
PetFinder.my connects 28,000+ shelters and rescuers across 230,000+ animals, yet online fundraising remains stuck behind static "Donate Now" buttons. Two bottlenecks sink AI fundraising tools: paid cloud Vision/LLM APIs often cost more than donations raised, and donors lack tangible, outcome-linked reasons to give. **FurFund AI** moves **all four ML models 100% client-side** inside WebAssembly (ONNX Runtime Web) and exact TypeScript evaluators. Photos never leave the user's device, cloud inference costs **$0.00 / 1,000 MAU**, and every stream uses purely digital vouchers with zero warehousing or shipping.

---

## 2. Three Integrated Fundraising Engines (Who Pays & How Funds Flow)

1. **PawStudio — Collectible FurCard & Sponsor-a-Twin (RM12 / $2.80 digital unlock)**  
   *Who pays:* Everyday pet owners wanting an AI-enhanced portrait of their own pet.  
   *How it works:* Users upload any photo. Our quantized/FP32 multi-task `mobilenetv3_large_100` ONNX model runs live in WebAssembly, returning a Pawpularity score with an **80% conformal prediction interval**, 12 photo-composition probabilities, an **in-graph 7×7 Grad-CAM heatmap**, and a **5-crop AI Smart-Crop Optimizer** that scores five framing candidates and quantifies score lift. Its 128-d L2-normalized embedding matches the user's pet to visually similar high-need shelter animals (**Shelter Twins**). Free users receive a watermarked preview; a **simulated RM12 ($2.80)** gift unlocks the watermark-free HD PNG FurCard and routes **~80–90% net proceeds** digitally to the matched animal's verified rescuer (5% platform sustainability fee + payment gateway fee, shown transparently before checkout).

2. **RescueBoost — Multi-Modal Long-Stay Risk & Digital Vet Milestones (avg. RM45 / $10.50)**  
   *Who pays:* Empathy-driven donors and rescue supporters sponsoring specific preventive care rather than vague general funds.  
   *How it works:* Combines tabular listing attributes, listing text, and Model 1's vision embedding to estimate calibrated **>100-day stay probability** and expected shelter days. Interactive counterfactual "What-If" sliders let rescuers preview how photo quality or care readiness changes model predictions. Missing care flags auto-generate priced Malaysian vet/nutrition milestones (deworming RM25, core vaccine RM60, cat/dog sterilization RM120–260, injury triage RM150, 30-day digital food credit RM45) routed directly to partner clinic e-invoices—eliminating cash-handling friction and physical logistics. RescueBoost also exports a zero-server copy-paste `<iframe>` widget (`?embed=widget`) ready to embed on PetFinder.my listings.

3. **PawQuest — Rate-to-Feed Sponsor Match Arena (Corporate Match Pool + Digital Coupons)**  
   *Who pays:* Mock corporate sponsors (*PawCare Vet Network*, *KibbleCo Digital*) funding awareness pools for verified human engagement.  
   *How it works:* Visitors compare adoption photos to help surface stronger hero shots, unlocking **RM0.50 per verified human vote** plus mock digital discount coupons. A real-time client-side **LightGBM Anti-Bot Guard** tracks pointer curvature, inter-click timing entropy, dwell time, honeypot traps, and attention checks to block scripted pool drains—demonstrated live via a 1-click **"Simulate Bot Attack"** stress test.

**Simulated vs. Real:** All four ML models, feature extractors (ImageNet norm, TF-IDF+SVD, PCA, LightGBM, Grad-CAM, Smart-Crop, cosine twin matching, pointer/timing telemetry) are **real and run live on fresh inputs**. Checkout tabs (FPX, Touch 'n Go, Stripe), clinic escrow ledgers, and sponsor pools are **simulated** in-session. Production deployment connects FPX/Stripe Connect webhooks and KYC-verified clinic e-invoices.

---

## 3. Data Science & Validation Methodology (Public Kaggle Notebook)

Every license is commercially permissive: MIT for project code, Apache 2.0 for `mobilenetv3_large_100`, MIT for LightGBM and `onnxruntime-web`, BSD for scikit-learn. No CC BY-NC assets are used.

### Model 1 — Multi-Task Vision Pawpularity, 12 Attributes & Grad-CAM (`pawpularity_multitask.onnx`)
- **Dataset & Leak-Free CV:** 9,912 photos from *PetFinder.my Pawpularity Contest*. Perceptual `dHash` clustering grouped **19 exact-hash duplicate images** (`9,893` unique hashes) before running **5-Fold `StratifiedGroupKFold`**.
- **Architecture:** Frozen Apache-2.0 `mobilenetv3_large_100` backbone paired with a trainable **Spatial Multi-Task Residual Adapter** (`1×1 Conv -> BN -> Hardswish -> Dropout2d`), preserving a 7×7 spatial feature map for **exact in-graph Grad-CAM**. Two auxiliary training-only heads supervise the 128-d L2 embedding semantically; they are omitted from ONNX inference.
- **Ablation Results (RMSE ↓ / Spearman ρ ↑):**
  - Mean Baseline: `20.591` | Ridge (12 flags): `20.596` | LightGBM (12 flags): `20.611` (`ρ = 0.039`)
  - Single-Task Adapter (Fold 0): `18.939` → **Multi-Task Adapter (Fold 0): `18.818`** (`-0.121` RMSE)
  - **Final Multi-Task 5-Fold OOF:** **`RMSE = 18.797`** (`-1.794` vs Mean), **`ρ = 0.360`**, **12-Attribute Macro AUROC = `0.845`**, 80%/90% conformal error quantiles `22.04` / `31.18`.
  - **ONNX Export & Parity:** `17.73 MB` FP32 ONNX achieved **`MAE = 0.00001`** vs PyTorch across 100 validation images (selected over dynamic INT8 because MatMul-only quantization saved only 0.11 MB).

### Model 2 — Multi-Modal Long-Stay & Adoption-Speed Risk (`adoption_risk_bundle.json`)
- **Dataset & Leak-Free CV:** 14,993 labeled listings across **5,595 rescuers** from *PetFinder.my Adoption Prediction* (`28.0%` stay `>100` days). Primary `-1.jpg` photos (`97.7%` coverage) were embedded by Model 1. Evaluated via **strict 5-Fold `GroupKFold(RescuerID)`** using 100% browser-reproducible features: 24 tabular, 26 text (10 lexical + 300-term TF-IDF + 16-d SVD), and 29 vision features (`vis_pawpularity`, 12 attrs, 16-d PCA).
- **Ablation Ladder (`GroupKFold(RescuerID)`):**
  - Prior Baseline: `LogLoss = 1.4654`
  - LogReg Tabular: `QWK = 0.3289` | `AUROC = 0.7138` | `PR-AUC = 0.4889` | `LogLoss = 1.3923`
  - LightGBM Tabular: `QWK = 0.3651` | `AUROC = 0.7442` | `PR-AUC = 0.5264` | `LogLoss = 1.3911`
  - LightGBM Tab+Text: `QWK = 0.3626` | `AUROC = 0.7452` | `PR-AUC = 0.5329` | `LogLoss = 1.3899`
  - **LightGBM Multi-Modal:** **`QWK = 0.3940`** (`+0.0289`), **`AUROC = 0.7581`** (`+0.0139`), **`PR-AUC = 0.5443`** (`+0.0179`), **`LogLoss = 1.3776`**.
- **Rescuer-Leakage Audit:** Naive `StratifiedKFold` artificially inflated the identical Multi-Modal model to `AUROC = 0.7960` (**`+0.0379` leakage**) and `QWK = 0.4329` (**`+0.0390` leakage**).
- **Importance, Calibration & Parity:** Model 1's `vis_pawpularity` ranked **#2 overall** by LightGBM split gain (ahead of mixed breed, photo count, and sterilization), and `vis_pca_3` ranked #7. Temperature scaling (`T = 1.047, b = -0.021`) reduced **ECE by 25%** (`0.0108 → 0.0081`; `Brier = 0.1670`). Python↔TypeScript parity tests pass cleanly (`max_diff = 1.79e-07` multiclass, `1.27e-07` binary).

### Observational Counterfactuals & Honest Confounding Analysis
Perturbing Model 2 across 14,993 listings shows **+15 pt Photo Pawpularity reduces predicted `>100d` risk by `-5.38 pp` (`-6.5` days)** and **5+ photos reduces it by `-3.06 pp` (`-3.1` days)**. Crucially, toggling sterilization *increased* predicted risk by **`+2.27 pp` (`+5.0` days)**—a classic **Simpson's paradox / age confounding** artifact because puppies adopt rapidly before sterilization whereas long-stay adult shelter animals are sterilized. We explicitly label all deltas as *observational, non-causal estimates*.

### Model 4 — Anti-Bot Guard (`antibot_guard.json`)
Benchmarked on 10,000 sessions (Human with **35% mobile touch overlap** + 5 bot archetypes) plus 2,000 unseen 6th-archetype **OOD stealth-bot** sessions: LightGBM reached **`0.9959` 5-fold CV ROC-AUC** (`0.9928` LogReg), **`92.3%` recall at 1% FPR**, and **`90.1%` unseen OOD stealth-bot recall** (estimated **RM180.20** sponsor pool saved per 1,000 sessions; Python↔TS parity diff `1.87e-08`).

---

## 4. Operating Cost & Unit Economics (Per 1,000 MAU)

| Deployment Mode | Hosting + AI Inference / 1k MAU | Comparison |
|---|---|---|
| **FurFund AI Static (GitHub Pages / Cloudflare Pages)** | **$0.00 / month** | Infinite margin; zero GPU/API bills |
| **FurFund AI + Optional Cloudflare Workers & D1** | **$0.08 / month** | Persistent ledgers & rate limiting |
| Typical Cloud Vision + LLM API Chain | ~$14.50 / month | 180× higher operating cost |

Across **10,000 Monte Carlo trials per 1,000 MAU** (modeling Beta conversion priors for RM12 FurCards [mean ~3.0%], RM45 Care Milestones [mean ~1.2%], $18–$65 sponsor pools net of bot mitigation, and 3–4% payment fees):
- **P10 (Conservative):** **`$144.04` net / 1k MAU**
- **P50 (Median):** **`$234.94` net / 1k MAU (RM1,010.22)**
- **P90 (Optimistic):** **`$370.10` net / 1k MAU**

---

## 5. Limitations & Production Roadmap
1. **Confounding & Observational Labels:** Historical adoption speed omits offline outreach and adopter demand shocks; real deployment should log randomized A/B tests on photo smart-crops and care-milestone cards.
2. **Initial WASM Download:** `pawpularity_multitask.onnx` (17.7 MB) + ORT WASM (~15 MB) caches persistently after first visit; moving to WebGPU/FP16 post-quantization will further shrink cold load time.
3. **Synthetic Bot Telemetry:** Model 4 requires calibration on real production traffic logs once deployed with a live sponsor pool (especially mobile gesture patterns).
4. **Live Payment & Clinic Verification:** Production rollout requires Stripe Connect / FPX settlement webhooks and lightweight rescuer/clinic onboarding to disburse direct digital vet vouchers.
