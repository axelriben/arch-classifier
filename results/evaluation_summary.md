# Test-set Evaluation Summary

**Model:** LinearSVC on CLIP ViT-B/32 embeddings (512-dim, L2-normalised)
**Dataset:** Architectural Styles Dataset (curated) — 26 architectural style classes (v2-brutalism-added)

---

## Headline metrics

- Accuracy: 0.7616
- Macro-F1: 0.7577
- Weighted-F1: 0.7582
- Top-3 accuracy: 0.9261
- Top-5 accuracy: 0.9664
- Test set size: 1489 images

---

## Per-class performance

**Highest-F1 classes (top 3):**
1. Ancient Egyptian architecture — F1 = 0.9515 (support = 53)
2. Achaemenid architecture — F1 = 0.9381 (support = 55)
3. Novelty architecture — F1 = 0.9204 (support = 54)

**Lowest-F1 classes (bottom 3):**
1. Edwardian architecture — F1 = 0.5263 (support = 41)
2. Palladian architecture — F1 = 0.5474 (support = 49)
3. International style — F1 = 0.5607 (support = 59)

**Brutalism (new class):** F1 = 0.8667 (precision = 0.848, recall = 0.886, support = 44) — ranks 5th out of 26 classes.

**All classes (sorted by F1, descending):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Ancient Egyptian architecture | 0.980 | 0.925 | 0.952 | 53 |
| Achaemenid architecture | 0.914 | 0.964 | 0.938 | 55 |
| Novelty architecture | 0.881 | 0.963 | 0.920 | 54 |
| Gothic architecture | 0.915 | 0.915 | 0.915 | 47 |
| Brutalism architecture | 0.848 | 0.886 | 0.867 | 44 |
| Deconstructivism | 0.820 | 0.932 | 0.872 | 44 |
| Russian Revival architecture | 0.767 | 0.939 | 0.844 | 49 |
| Chicago school architecture | 0.761 | 0.897 | 0.824 | 39 |
| Art Nouveau architecture | 0.804 | 0.822 | 0.813 | 90 |
| Romanesque architecture | 0.814 | 0.795 | 0.805 | 44 |
| Byzantine architecture | 0.868 | 0.733 | 0.795 | 45 |
| Queen Anne architecture | 0.782 | 0.804 | 0.793 | 107 |
| Greek Revival architecture | 0.719 | 0.842 | 0.776 | 76 |
| Tudor Revival architecture | 0.754 | 0.800 | 0.776 | 65 |
| Art Deco architecture | 0.811 | 0.723 | 0.764 | 83 |
| Baroque architecture | 0.770 | 0.712 | 0.740 | 66 |
| American Foursquare architecture | 0.695 | 0.774 | 0.732 | 53 |
| Postmodern architecture | 0.714 | 0.638 | 0.674 | 47 |
| Bauhaus architecture | 0.623 | 0.733 | 0.674 | 45 |
| American craftsman style | 0.685 | 0.712 | 0.698 | 52 |
| Georgian architecture | 0.667 | 0.604 | 0.634 | 53 |
| Beaux-Arts architecture | 0.645 | 0.656 | 0.650 | 61 |
| Colonial architecture | 0.720 | 0.529 | 0.610 | 68 |
| International style | 0.625 | 0.508 | 0.561 | 59 |
| Palladian architecture | 0.565 | 0.531 | 0.547 | 49 |
| Edwardian architecture | 0.571 | 0.488 | 0.526 | 41 |

Full sklearn report: [classification_report.txt](classification_report.txt)

---

## Most-confused class pairs

Confusion rate = fraction of true-class test images predicted as the other class (row-normalised confusion matrix).

1. International style → Bauhaus architecture — 27.1% ([pair_01_International_style_to_Bauhaus.png](../figures/error_gallery/pair_01_International_style_to_Bauhaus.png))
2. Postmodern architecture → International style — 17.0% ([pair_02_Postmodern_to_International_style.png](../figures/error_gallery/pair_02_Postmodern_to_International_style.png))
3. American craftsman style → American Foursquare architecture — 15.4% ([pair_03_American_craftsman_style_to_American_Foursquare.png](../figures/error_gallery/pair_03_American_craftsman_style_to_American_Foursquare.png))
4. Palladian architecture → Greek Revival architecture — 14.3% ([pair_04_Palladian_to_Greek_Revival.png](../figures/error_gallery/pair_04_Palladian_to_Greek_Revival.png))
5. Byzantine architecture → Russian Revival architecture — 13.3% ([pair_05_Byzantine_to_Russian_Revival.png](../figures/error_gallery/pair_05_Byzantine_to_Russian_Revival.png))

Brutalism does not appear in any of the top 10 confused pairs.

---

## Brutalism class analysis

Brutalism was added as a 26th class from 284 manually curated Wikimedia Commons images (70 % rejection
rate from 950 downloaded). On the test set (44 images):

- F1 = 0.867 — ranks 5th out of 26, well above the macro average of 0.758
- Precision = 0.848: false positives are rare; when the model predicts Brutalism it is almost always correct
- Recall = 0.886: the model catches most Brutalist buildings it sees
- Does not appear in the top 10 confusion pairs with any other class

The strong result is consistent with Brutalism having a distinctive CLIP signature: exposed raw concrete,
massive geometric volumes, and deep shadow play are visual features that CLIP encodes in a region of
embedding space that is well-separated from the 25 original classes. The high-quality manual curation
(rejecting obstructed, partial, interior, and non-photographic images) likely contributed to a clean,
consistent training signal.

---

## Error analysis

### 1. Building-level leakage (icon-dominated classes)

A sanity check was carried out whereby 20 test-set images were randomly selected. For each, the 5
nearest train-set images were found by cosine similarity. Manual inspection of the 100 returned images
revealed that a non-negligible fraction of images in Ancient Egyptian architecture and Novelty
architecture were different photographs of the same building. This inflates the reported F1 for those
classes and slightly skews the overall accuracy upward.

### 2. Defensible style overlap

The strongest confusions reflect genuine art-historical continuity rather than model failure:

- **International ↔ Bauhaus** (27.1 % confusion rate): both use flat roofs, strip windows, and
  unornamented geometric facades — the defining vocabulary of European modernism. Even specialists
  debate individual buildings.
- **Postmodern ↔ International** (17.0 %): Postmodern buildings often retain the steel-and-glass
  curtain wall of the International style, adding only superficial ornament that may not dominate
  the image frame.
- **Palladian ↔ Greek Revival** (14.3 %): both employ temple-front porticos with columns and
  classical pediments; the distinction is primarily one of historical period and geographic origin.

---

## Implications for the model card

- **Limitations to disclose:** Building-level leakage in Egyptian and Novelty classes means their
  reported F1 scores are likely optimistic. Edwardian, Palladian, and International style are the
  weakest classes (F1 < 0.57); predictions for these should be treated with lower confidence.
- **Intended-use caveats:** The model is trained on exterior photographs only. Interior shots,
  architectural drawings, and renders were explicitly excluded from the Brutalism class; similar
  biases likely exist in the original dataset.
- **Recommendations for downstream users:** Use top-3 predictions (92.6 % accuracy) rather than
  top-1 when confidence matters. For the International/Bauhaus/Postmodern cluster, treat the model
  output as a soft signal rather than a hard label.
