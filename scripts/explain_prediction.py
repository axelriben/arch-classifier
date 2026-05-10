"""
Show the 10 nearest training-set neighbors for a query image.

Usage (from arch-classifier/):
    python3 scripts/explain_prediction.py path/to/image.jpg
    python3 scripts/explain_prediction.py path/to/image.jpg --no-plot
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

EMB_FILE = Path("embeddings/clip_vitb32.npz")
MODEL_ID = "openai/clip-vit-base-patch32"
TOP_K    = 10


def embed_image(image_path: Path) -> np.ndarray:
    """Return a (1, 512) L2-normalised CLIP embedding, matching embed.py exactly."""
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model     = CLIPModel.from_pretrained(MODEL_ID).to("cpu")
    model.eval()

    image  = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        features = model.get_image_features(**inputs)
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output

    return F.normalize(features, dim=-1).cpu().float().numpy()   # (1, 512)


def find_neighbors(query_emb: np.ndarray, k: int = TOP_K):
    """
    Return the k nearest training-split images by cosine similarity.
    query_emb: (1, 512), already L2-normalised.
    Returns list of dicts: {rank, filepath, label, similarity}.
    """
    data   = np.load(EMB_FILE, allow_pickle=True)
    emb    = data["embeddings"]   # (N, 512), already normalised
    labels = data["labels"]
    splits = data["splits"]
    paths  = data["filepaths"]

    mask   = splits == "train"
    emb_tr = emb[mask]
    lab_tr = labels[mask]
    pth_tr = paths[mask]

    # Cosine similarity: both sides are L2-normalised, so dot product suffices
    sims = (emb_tr @ query_emb.T).squeeze()   # (N_train,)
    top  = np.argsort(sims)[::-1][:k]

    return [
        {
            "rank":       i + 1,
            "filepath":   pth_tr[idx],
            "label":      lab_tr[idx],
            "similarity": float(sims[idx]),
        }
        for i, idx in enumerate(top)
    ]


def plot_neighbors(query_path: Path, neighbors: list):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    fig.suptitle(f"10 nearest training neighbors — {query_path.name}", fontsize=13)

    # Distinct border colours per class label
    unique_labels = list(dict.fromkeys(n["label"] for n in neighbors))
    palette = plt.cm.tab10.colors
    colour_map = {lab: palette[i % len(palette)] for i, lab in enumerate(unique_labels)}

    for ax, nb in zip(axes.flat, neighbors):
        img_path = Path(nb["filepath"])
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            ax.set_facecolor("#dddddd")
            ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
            img = None

        if img:
            ax.imshow(img)

        # Coloured border by class
        for spine in ax.spines.values():
            spine.set_edgecolor(colour_map[nb["label"]])
            spine.set_linewidth(4)

        label_short = nb["label"].replace(" architecture", "").replace(" style", "")
        ax.set_title(
            f"#{nb['rank']}  {label_short}\nsim={nb['similarity']:.3f}",
            fontsize=9,
        )
        ax.axis("off")

    # Legend
    handles = [
        patches.Patch(color=colour_map[lab], label=lab.replace(" architecture", ""))
        for lab in unique_labels
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(unique_labels),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    out = Path("figures") / f"neighbors_{query_path.stem}.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved → {out}")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, help="Path to query image")
    parser.add_argument("--no-plot", action="store_true", help="Print results only, skip matplotlib")
    parser.add_argument("--k", type=int, default=TOP_K, help="Number of neighbors (default 10)")
    args = parser.parse_args()

    if not args.image.exists():
        sys.exit(f"File not found: {args.image}")
    if not EMB_FILE.exists():
        sys.exit(f"Embeddings not found: {EMB_FILE}  (run embed.py first)")

    print(f"Embedding {args.image.name} ...")
    query_emb = embed_image(args.image)

    print(f"Searching {args.k} nearest neighbors in training split ...")
    neighbors = find_neighbors(query_emb, k=args.k)

    print(f"\n{'Rank':<5} {'Similarity':<11} {'Label':<40} File")
    print("─" * 100)
    for nb in neighbors:
        print(f"{nb['rank']:<5} {nb['similarity']:<11.4f} {nb['label']:<40} {nb['filepath']}")

    if not args.no_plot:
        plot_neighbors(args.image, neighbors)


if __name__ == "__main__":
    main()
