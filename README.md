# arch-classifier

Architectural style image classifier built on frozen [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) embeddings.

Classifies exterior building photographs into **26 architectural styles** (Achaemenid, American Craftsman, American Foursquare, Ancient Egyptian, Art Deco, Art Nouveau, Baroque, Bauhaus, Beaux-Arts, Brutalism, Byzantine, Chicago school, Colonial, Deconstructivism, Edwardian, Georgian, Gothic, Greek Revival, International style, Novelty, Palladian, Postmodern, Queen Anne, Romanesque, Russian Revival, Tudor Revival).

The best model (LinearSVC) reaches **76.2 % top-1 accuracy** and **92.6 % top-3 accuracy** on the held-out test set.

---

## Dataset

The dataset is a curated and extended version of [dumitrux's Architectural Styles Dataset](https://www.kaggle.com/datasets/dumitrux/architectural-styles-dataset) (Kaggle, CC0), with a 26th Brutalism class added from manually curated Wikimedia Commons images.

| | Images |
|---|---|
| Original (25 classes, before filtering) | 10,113 |
| After automated curation | 9,483 |
| + Brutalism class (Wikimedia Commons) | +284 |
| **Total** | **9,767** |

Splits: stratified 70 / 15 / 15 train / val / test, seed 42.

See [`dataset_card.md`](dataset_card.md) for full curation methodology and licence details.

---

## Results

| Model | Val acc | Val macro-F1 | Test acc | Test macro-F1 |
|---|---|---|---|---|
| **LinearSVC** ✓ | 0.7507 | 0.7471 | **0.7616** | **0.7577** |
| MLP (2-layer) | 0.7486 | 0.7481 | — | — |
| Logistic Regression | 0.7260 | 0.7269 | — | — |

Full per-class breakdown: [`results/evaluation_summary.md`](results/evaluation_summary.md)

---

## Quickstart

```bash
git clone https://github.com/axelriben/arch-classifier.git
cd arch-classifier
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

You will need to supply the dataset yourself (see [`dataset_card.md`](dataset_card.md) for sources). Place images under `data/arcdataset_curated/<ClassName>/`.

---

## Pipeline

All scripts are run from the `arch-classifier/` root.

### 1. Curate the dataset

```bash
# Automated filters (corrupt, low-res, perceptual-hash duplicates)
python3 auto_filter.py

# Assign 70/15/15 splits
python3 make_splits.py
```

### 2. Generate CLIP embeddings

```bash
python3 embed.py
# → embeddings/clip_vitb32.npz
```

Requires ~2 GB RAM on CPU; ~10 min for the full dataset. Uses `openai/clip-vit-base-patch32` via HuggingFace `transformers`.

### 3. Train classifiers

```bash
python3 src/train.py
# → models/linearsvc.joblib  (best)
# → models/mlp_best.pt
# → models/logreg.joblib
# → models/label_encoder.joblib
```

### 4. Evaluate

```bash
python3 src/evaluate.py
# → results/test_metrics.json
# → results/classification_report.txt
# → figures/confusion_matrix.png
```

### 5. Error analysis

```bash
# Nearest-neighbour leakage check
python3 check_leakage.py
# → figures/leakage_check.png

# Top confused class-pair grids
python3 src/error_gallery.py
# → figures/error_gallery/
```

### Brutalism data collection (optional)

```bash
# Scrape Wikimedia Commons metadata
python3 dataset_curation/scrape_brutalism.py
# → dataset_curation/manifests/brutalism_raw.jsonl

# Download images
python3 dataset_curation/download_brutalism.py
# → data/wikimedia_brutalism_raw/

# Manual curation UI
streamlit run dataset_curation/curate_brutalism.py
```

---

## Repository layout

```
arch-classifier/
├── data/                          # not tracked by git
│   └── arcdataset_curated/        # 26 class folders + _rejected/
├── embeddings/                    # not tracked by git
├── models/
│   └── model_metadata.json        # hyperparameters and val metrics
├── results/
│   ├── evaluation_summary.md
│   ├── classification_report.txt
│   └── test_metrics.json
├── figures/
│   ├── confusion_matrix.png
│   ├── leakage_check.png
│   └── error_gallery/
├── notebooks/
│   └── 01_embedding_sanity_check.ipynb
├── src/
│   ├── train.py
│   ├── evaluate.py
│   └── error_gallery.py
├── dataset_curation/
│   ├── scrape_brutalism.py
│   ├── download_brutalism.py
│   ├── curate_brutalism.py
│   └── manifests/
├── auto_filter.py
├── make_splits.py
├── embed.py
├── check_leakage.py
├── splits.csv
├── dataset_card.md
├── curation_policy.md
└── requirements.txt
```

---

## Licence

Code: MIT.
Dataset: see [`dataset_card.md`](dataset_card.md) — original 25 classes are CC0; Brutalism images carry per-image Wikimedia Commons licences (CC0 / CC-BY / CC-BY-SA).
