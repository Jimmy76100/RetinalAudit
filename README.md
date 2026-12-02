# RetinalAudit — Offline Multimodal Diabetic Retinopathy Screening Suite

An end-to-end, privacy-preserving Diabetic Retinopathy (DR) screening web application engineered to run **100% offline on standard 8 GB RAM CPU laptops** without requiring a GPU or cloud connectivity.

## Key Engineering Highlights
- **Multimodal Architecture:** Combines Ben Graham retinal preprocessing with **8 green-channel ophthalmic biomarkers** fused into deep CNN features via residual sigmoid gating (`8 -> 32 -> 256 -> 1024`).
- **Two-Stage 7-Model Ordinal Cascade:**
  - *Stage 1 (4 Base CORAL Models):* ConvNeXt-Tiny (512px), DenseNet-121 Augmented (512px), DenseNet-121 (384px), and SupCon-CORAL DenseNet-121 (512px).
  - *Stage 2 (3 Upper-Grade Specialists, Grades 2–4):* EfficientNetV2-S Multi-Stage Specialist, Pure-APTOS ConvNeXt-Tiny, and Pure-APTOS DenseNet-121 trained with Mixup and 2.5x asymmetric severe-margin loss.
- **Explainable & Local-First:** Generates **Grad-CAM** lesion heatmaps alongside a locally grounded RAG clinical assistant (**`qwen3:1.7b`** via Ollama).
- **CPU Memory Optimization:** Uses sequential checkpoint loading to stay within 8 GB RAM (**1.07 GB** total suite footprint; **~20–21 seconds** per scan on CPU).

## Verified Benchmark Results

| Evaluation Dataset | QWK (95% CI) | Exact Acc. | Within-1 Grade | Referable DR (2+) F1 | Sight-Threatening (3+) F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **APTOS 2019 Val (`n = 733`)** | **0.9071** (0.882–0.930) | **85.81%** | **96.45%** | **0.9299** (AUC 0.9882) | **0.7486** (AUC 0.9516) |
| **Leak-Free 5-Fold OOF Audit** | **0.9048** | **84.86%** | **96.45%** | — | — |
| **IDRiD External Zero-Shot (`n = 103`)** | **0.8056** (0.723–0.866) | 50.49% | **94.17%** | **0.8814** (AUC 0.9103) | **0.7761** (AUC 0.9129) |
| **IDRiD External Fine-Tuned (`n = 103`)** | **0.8258** (0.735–0.898) | — | — | **0.9194** | **0.8000** |

## Visual Overview
![Architecture](assets/fig1_architecture.png)
![Performance](assets/fig4_pergrade_f1.png)

## Tech Stack
`Python` · `PyTorch` · `OpenCV` · `Scikit-learn` · `CORAL Ordinal Regression` · `Grad-CAM` · `Ollama (qwen3:1.7b)`

## Running the Offline Suite Locally
> **Offline Package (1.07 GB):** Pre-trained `.pth` checkpoints and `scaler_aptos.pkl` are distributed via [GitHub Releases](https://github.com/Jimmy76100/RetinalAudit/releases) (uploading to `v1.0.0`).

```bash
pip install -r requirements.txt
ollama pull qwen3:1.7b   # One-time pull; runs 100% offline afterward
python app.py
