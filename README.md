# FurFund AI 🐾

**Zero-Server, Multi-Modal Digital Fundraising Intelligence for PetFinder.my, Shelters & Rescuers**

Built for the **PetFinder.my – AI Fur Good** Kaggle Research Hackathon. All 4 machine learning models execute **100% client-side** in the browser via ONNX Runtime Web (WebAssembly) and exact TypeScript LightGBM/TF-IDF/SVD/PCA evaluators — delivering **$0.00 / 1,000 MAU** hosting and inference cost on static CDN hosting (or ~$0.08 / 1,000 MAU with optional Cloudflare Workers + D1 persistence).

> **Contest Entry Notice:** FurFund AI is an independent hackathon submission and **not an official PetFinder.my service**. All payment checkouts, partner clinics, and corporate sponsor pools (*PawCare Vet Network*, *KibbleCo Digital*) are **simulated**. Small 320px sample pet thumbnails are credited to PetFinder.my's historical adoption dataset for display only (non-downloadable preview).

## Live Links
- **Live Web App (GitHub Pages):** https://harrisonyangkuang.github.io/furfund-ai/
- **Embeddable PetFinder.my Widget:** https://harrisonyangkuang.github.io/furfund-ai/?embed=widget&pet=Kopi&risk=38
- **Public Kaggle Notebook:** https://www.kaggle.com/code/yangkuangou/furfund-ai-multimodal-fundraising-pipeline
- **License:** MIT (code) · Apache 2.0 (`mobilenetv3_large_100` backbone) · Commercial-use permissive dependencies only

## System Architecture (4 Real Client-Side ML Models)
1. **Model 1 — Multi-Task Vision Pawpularity, 12 Attributes & In-Graph Grad-CAM (`pawpularity_multitask.onnx`)**
   - `mobilenetv3_large_100` fine-tuned with **5-Fold dHash-Grouped StratifiedGroupKFold** on 9,912 PetFinder Pawpularity photos.
   - Outputs continuous Pawpularity score + **80% conformal prediction interval**, 12 binary composition probabilities, 128-d L2-normalized embedding (supervised via auxiliary heads), and exact in-graph 7×7 Grad-CAM heatmap.
   - Powers **PawStudio**: live photo scoring, Grad-CAM inspection, **5-crop AI Smart-Crop Optimizer**, **Shelter-Twin cosine matching**, and watermark-free HD **Collectible FurCard** (simulated RM12 / $2.80 unlock).
2. **Model 2 — Multi-Modal Long-Stay & Adoption-Speed Risk Engine (`adoption_risk_bundle.json`)**
   - LightGBM (5-class `AdoptionSpeed` + temperature-calibrated binary `>100d` head) fusing **24 tabular + 26 text (lexical + 300-term TF-IDF + 16-d SVD) + 29 Model-1 vision features**.
   - Validated via **5-Fold `GroupKFold(RescuerID)`** with explicit **rescuer-leakage audit** vs naive `StratifiedKFold`, reliability calibration (Brier + ECE), and subgroup equity audit (Dogs/Cats, Senior/Juvenile, Black coat, Mixed/Kampung).
   - Powers **RescueBoost**: live risk estimation, interactive counterfactual "What-If" sliders, digital Malaysian vet/food milestone vouchers, and a copy-paste PetFinder.my `<iframe>` widget.
3. **Model 3 — Care-Gap Counterfactuals & Shelter-Twin Index (`shelter_twins.json`)**
   - Observational counterfactual deltas across 14,993 listings paired with a transparent Malaysian vet/care voucher schedule (zero physical warehousing or delivery logistics).
4. **Model 4 — Real-Time Anti-Bot & Sponsor-Pool Guard (`antibot_guard.json`)**
   - LightGBM vs Logistic Regression benchmarked on Human + 5 bot archetypes + unseen 6th **OOD stealth bot**.
   - Powers **PawQuest**: "Rate-to-Feed" photo arena unlocking RM0.50 from simulated corporate sponsor pools with live telemetry defense and 1-click bot-attack simulation.

## Repository Layout
```
├── notebooks/
│   ├── furfund-ai-ml-pipeline.ipynb   # Reproducible end-to-end training & export notebook
│   └── kernel-metadata.json
├── scripts/
│   ├── train_pipeline.py              # Script source synced with the notebook
│   └── py_to_ipynb.py                 # Converter utility
├── web/                               # React + TypeScript + Vite + Tailwind + onnxruntime-web
│   ├── public/models/                 # Exported ONNX & JSON model bundles + metrics
│   ├── public/samples/                # 12 credited 320px PetFinder.my showcase thumbnails
│   ├── public/figures/                # Validation plots exported from the notebook
│   ├── public/ort/                    # Bundled onnxruntime-web WASM runtime (zero external CDN)
│   └── src/
│       ├── ml/                        # Pure TypeScript inference engines & Vitest parity tests
│       └── components/                # PawStudio, RescueBoost, PawQuest, ModelCard, FurCard, Embed
├── artifacts/export/                  # Exported metrics JSONs, parity fixtures & figures
├── deliverables/                      # Kaggle writeup (<=1,500 words), screenshots & demo video
└── LICENSE                            # MIT License
```

## Local Setup & Verification
```bash
cd web
npm ci
npm run test     # Verifies Python <-> TypeScript parity (LightGBM, TF-IDF/SVD, calibration, anti-bot)
npm run build    # Produces static production bundle in web/dist/
```

## Reproducing the ML Pipeline
Run `notebooks/furfund-ai-ml-pipeline.ipynb` on a Kaggle GPU (attaching `petfinder-ai-fur-good`) or Google Colab T4. All outputs export into `export/` (ONNX weights, JSON model bundles, 12 resized thumbnails, 6 diagnostic plots, `metrics_summary.json`, `unit_economics.json`, and `parity_fixtures.json`).

## Credits & Compliance
- Historical dataset credit: **PetFinder.my** (*Adoption Prediction* & *Pawpularity Contest* starter datasets hosted on Kaggle). No live scraping or querying of `petfinder.my` is ever performed.
- No raw bulk datasets or API keys are redistributed in this repository.
