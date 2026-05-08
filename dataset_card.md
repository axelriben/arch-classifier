# Architectural Styles Dataset (Curated)

## Summary
Brief paragraph: what it is, what it's for.

This is a curated version of dumitrux's Architectural styles dataset, including images of 25 different architectural styles. 630 images have been removed due to being duplicates or low-resolution, leaving 9483 images remaining.

The dataset is used to predict the architectural style of buildings in test images.

## Source
- Original: Danci, Marian Dumitru/dumitrux. (n.d.). Architectural Styles Dataset [Data set]. Kaggle. https://www.kaggle.com/datasets/dumitrux/architectural-styles-dataset

- Downloaded: 5/5/2026
- Curated: 7/5/2026

## Curation Process
- Automated filters: corrupt, low-resolution (<224px), perceptual-hash duplicates
- Manual review: stratified random sample of 10 images per class
- Sample-check findings: no further images were removed manually

## Splits
- Stratified 70/15/15 train/val/test, fixed seed 42
- Building-level deduplication applied to all classes after detecting leakage via 
  nearest-neighbor analysis on CLIP embeddings
- Final counts: 
Split	  Images
train	  6,624
val	    1,414
test	  1,445
total	  9,483

## Known Limitations
- Geographic skew: heavily Western/European
- Temporal skew: pre-1980, no contemporary movements (Brutalism, Parametricism, Metabolism)
- Manual review was sample-based, not exhaustive
- Icon-dominated classes (Egyptian, Novelty) initially had building-level leakage; remediated via embedding-similarity grouping

## License
Inherits from Architectural styles source. Licensed under CC0 1.0 (Public Domain) — no restrictions on use, reproduction, or distribution.
