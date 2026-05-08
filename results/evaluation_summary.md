# Test-set Evaluation Summary

**Model:** LinearSVC on CLIP ViT-B/32 embeddings (512-dim, L2-normalised)
**Dataset:** arcDataset (curated) — 25 architectural style classes

---

## Headline metrics

- Accuracy: 0.7612
- Macro-F1: 0.7568
- Weighted-F1: 0.7581
- Top-3 accuracy: 0.9287
- Top-5 accuracy: 0.9696
- Test set size: 1445 images

---

## Per-class performance

**Highest-F1 classes (top 3):**
1. Ancient Egyptian architecture — F1 = 0.9515 (support = 53)
2. Achaemenid architecture — F1 = 0.9474 (support = 55)
3. Novelty architecture — F1 = 0.9286 (support = 54)

**Lowest-F1 classes (bottom 3):**
1. Edwardian architecture — F1 = 0.5333 (support = 41)
2. Palladian architecture — F1 = 0.5474 (support = 49)
3. International style — F1 = 0.5614 (support = 59)

Full breakdown: [classification_report.txt](classification_report.txt)

---

## Most-confused class pairs

Confusion rate = fraction of true-class test images predicted as the other class (row-normalised confusion matrix).

1. International style → Bauhaus architecture — 28.8% ([pair_01_International_style_to_Bauhaus.png](../figures/error_gallery/pair_01_International_style_to_Bauhaus.png))
2. Postmodern architecture → International style — 19.1% ([pair_02_Postmodern_to_International_style.png](../figures/error_gallery/pair_02_Postmodern_to_International_style.png))
3. American craftsman style → American Foursquare architecture — 15.4% ([pair_03_American_craftsman_style_to_American_Foursquare.png](../figures/error_gallery/pair_03_American_craftsman_style_to_American_Foursquare.png))
4. Palladian architecture → Greek Revival architecture — 14.3% ([pair_04_Palladian_to_Greek_Revival.png](../figures/error_gallery/pair_04_Palladian_to_Greek_Revival.png))
5. Byzantine architecture → Russian Revival architecture — 13.3% ([pair_05_Byzantine_to_Russian_Revival.png](../figures/error_gallery/pair_05_Byzantine_to_Russian_Revival.png))

---

## Error analysis

Three categories of errors observed in the error gallery and the leakage check (placeholders — to fill in by hand):

### 1. Different pictures of the same buildings

After the embeddings were trained, a sanity check was carried out whereby 20 test-set images were randomly selected. For each, the 5 nearest train-set images were found by cosine similarity. Manual inspection of the 100 returned images revealed that a non-negligible fraction of the images in Ancient Egyptian architecture and Novelty architecture were different pictures of the same building. This means the stats are likely too optimistic with regards to these classes, which slightly slants the estimated accuracy of the model as a whole.



### 1. Defensible style overlap

*Examples to add: ...*

Brief commentary on which confusions reflect genuine art-historical continuity rather than model failure.
International ↔ Bauhaus and Postmodern ↔ International are strong candidates here — both pairs share
a visual grammar (flat roofs, geometric facades, absence of ornament) that even trained historians
sometimes debate. Similarly, Palladian and Greek Revival both use temple-front porticos with columns.

### 2. Modality mismatch (interior vs exterior, etc.)

*Examples to add: ...*

### 3. Spurious feature fixation

*Examples to add: ...*

---

## Implications for the model card

*To fill in by hand based on the above:*

- **Limitations to disclose:**
- **Intended-use caveats:**
- **Recommendations for downstream users:**
