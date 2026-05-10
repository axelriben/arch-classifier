import os
import joblib
import numpy as np
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ── Load models ───────────────────────────────────────────────────────────────
REPO_ID = "axelriben/clip-arch-classifier"

def _get_path(filename):
    local_dir = os.environ.get("LOCAL_MODEL_DIR")
    if local_dir:
        return os.path.join(local_dir, filename)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=REPO_ID, filename=filename)

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cpu")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model.eval()

svc   = joblib.load(_get_path("linearsvc.joblib"))
le    = joblib.load(_get_path("label_encoder.joblib"))
platt = joblib.load(_get_path("platt_calibrator.joblib"))

# ── Inference ─────────────────────────────────────────────────────────────────
def predict(image: Image.Image) -> dict:
    image = image.convert("RGB")
    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = clip_model.get_image_features(**inputs)
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output
    emb = F.normalize(features, dim=-1).cpu().numpy()   # (1, 512)

    scores = svc.decision_function(emb)                 # (1, n_classes)
    probs  = platt.predict_proba(scores)[0]             # (n_classes,)

    top5 = np.argsort(probs)[::-1][:5]
    return {platt.classes_[i]: float(probs[i]) for i in top5}

# ── Interface ─────────────────────────────────────────────────────────────────
DESCRIPTION = """\
Upload a photograph of a building exterior and the model will predict its architectural style.

**Model:** LinearSVC on frozen [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) embeddings (512-dim, L2-normalised)
**Classes:** 26 styles — Achaemenid, American Craftsman, American Foursquare, Ancient Egyptian,
Art Deco, Art Nouveau, Baroque, Bauhaus, Beaux-Arts, Brutalism, Byzantine, Chicago school,
Colonial, Deconstructivism, Edwardian, Georgian, Gothic, Greek Revival, International style,
Novelty, Palladian, Postmodern, Queen Anne, Romanesque, Russian Revival, Tudor Revival
**Test accuracy:** 76.2 % top-1 · 92.6 % top-3 (1 489-image held-out test set)

> Best results with exterior photographs where the building fills most of the frame.
> Confidence scores are Platt-calibrated probabilities (logistic regression fitted on LinearSVC
> decision scores).
"""

_example_dir = "./examples"
_examples = (
    sorted(
        os.path.join(_example_dir, f)
        for f in os.listdir(_example_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    if os.path.isdir(_example_dir)
    else []
)

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a building photo"),
    outputs=gr.Label(num_top_classes=5, label="Predicted style"),
    title="Architectural Style Classifier",
    description=DESCRIPTION,
    examples=_examples or None,
)

if __name__ == "__main__":
    iface.launch()
