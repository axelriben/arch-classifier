# Architectural Style Classifier

A 26-class classifier for architectural styles (Gothic, Brutalism,
Bauhaus, etc.), built on frozen CLIP ViT-B/32 image embeddings with
a LinearSVC classification head. Includes a custom Brutalism class
scraped from Wikimedia Commons.

## Links

- **📝 [Project report](./Report_arch-classifier.pdf)**
- **🎮 [Live demo (Hugging Face Space)](https://huggingface.co/spaces/axel-riben/architectural-style-classifier)**
- **🤖 [Trained model](https://huggingface.co/axel-riben/clip-arch-classifier)**
- **📊 [Custom dataset](https://huggingface.co/datasets/axel-riben/arcdataset-brutalism-extension)**

---

## Overview

Images are embedded with frozen CLIP ViT-B/32 (512-dim, L2-normalised) and classified with a LinearSVC trained on those embeddings. Three classifiers were compared (LinearSVC, logistic regression, MLP); LinearSVC was selected on validation macro-F1. A Platt calibrator is fitted on top of the SVC for the demo interface.

The base dataset is [dumitrux's Architectural Styles Dataset](https://www.kaggle.com/datasets/dumitrux/architectural-styles-dataset) (25 classes, CC0), curated down from 10,113 to 9,483 images by removing duplicates and low-resolution files. A 26th class, Brutalism, was added from 284 manually curated Wikimedia Commons photographs (950 downloaded, 70.1% rejected). Total: 9,767 images, split 70/15/15 train/val/test.

---

## Setup and Reproduction

**Prerequisites:** Python 3.10+, ~4 GB disk space for the dataset, ~2 GB RAM.

```bash
git clone https://github.com/axelriben/arch-classifier.git
cd arch-classifier
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset from the sources in [`dataset_card.md`](dataset_card.md) and place images under `data/arcdataset_curated/<ClassName>/`. Then run the pipeline in order:

1. **Filter and split**
   ```bash
   python3 auto_filter.py    # removes corrupt, low-res, duplicate images
   python3 make_splits.py    # 70/15/15 stratified split, seed 42
   ```

2. **Embed**
   ```bash
   python3 embed.py          # → embeddings/clip_vitb32.npz  (~10 min on CPU)
   ```

3. **Train**
   ```bash
   python3 src/train.py      # → models/linearsvc.joblib, mlp_best.pt, logreg.joblib
   python3 calibrate.py      # → models/platt_calibrator.joblib
   ```

4. **Evaluate**
   ```bash
   python3 src/evaluate.py   # → results/test_metrics.json, figures/confusion_matrix.png
   python3 src/error_gallery.py
   python3 check_leakage.py
   ```

5. **Run the demo locally**
   ```bash
   pip install gradio
   LOCAL_MODEL_DIR=models python3 app.py   # → http://127.0.0.1:7860
   ```

---

## Project Structure

```
arch-classifier/
├── src/                    # train.py, evaluate.py, error_gallery.py
├── dataset_curation/       # scrape, download, and curate the Brutalism class
│   └── manifests/          # JSONL records of scraped/downloaded images
├── scripts/
│   └── explain_prediction.py   # nearest-neighbour explanation for a query image
├── notebooks/              # UMAP embedding sanity check
├── models/                 # model_metadata.json (weights excluded from git)
├── results/                # test_metrics.json, classification_report.txt, evaluation_summary.md
├── figures/                # confusion matrix, leakage check, error gallery
├── examples/               # sample images for the Gradio demo
├── data/                   # not tracked by git
├── embeddings/             # not tracked by git
├── app.py                  # Gradio demo
├── calibrate.py            # Platt calibration
├── embed.py                # CLIP feature extraction
├── auto_filter.py          # automated dataset curation
├── make_splits.py          # train/val/test split
├── dataset_card.md         # full dataset documentation
├── model_card.md           # full model documentation
└── curation_policy.md      # manual curation guidelines
```

---

## Results

LinearSVC on frozen CLIP ViT-B/32 embeddings, tested on 1,489 held-out images:

| Metric | Value |
|---|---|
| Top-1 accuracy | 76.2 % |
| Top-3 accuracy | 92.6 % |
| Macro F1 | 0.758 |

Best class: Ancient Egyptian (F1 = 0.952). Worst: Edwardian (F1 = 0.526). Brutalism, despite being the smallest class (284 images), ranks 5th with F1 = 0.867. The hardest confusions are International style ↔ Bauhaus (27.1%) and Postmodern ↔ International style (17.0%), reflecting genuine visual overlap between modernist styles.

Full per-class breakdown and error analysis: [`results/evaluation_summary.md`](results/evaluation_summary.md) · [model card](https://huggingface.co/axel-riben/clip-arch-classifier)

---

## Licence

Code: MIT. Dataset: original 25 classes CC0; Brutalism images carry per-image Wikimedia Commons licences (CC0 / CC-BY / CC-BY-SA) — see [`dataset_card.md`](dataset_card.md).
