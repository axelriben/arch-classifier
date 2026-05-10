"""
Manual curation app for wikimedia_brutalism_raw/.
Run from arch-classifier/:
    streamlit run dataset_curation/curate_brutalism.py
"""

import json
import shutil
import streamlit as st
import streamlit.components.v1 as components
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────────────
RAW_DIR    = Path("data/wikimedia_brutalism_raw")
REJECTED   = RAW_DIR / "_rejected"
STATE_FILE = Path("dataset_curation/curation_state.json")
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# ── Reject reasons: (key, label, shortcut) ────────────────────────────────────
REASONS = [
    ("not_brutalism",          "not_brutalism",          "1"),
    ("low_quality",            "low_quality",            "2"),
    ("obstructed",             "obstructed",             "3"),
    ("interior_uninformative", "interior_uninformative", "4"),
    ("duplicate_building",     "duplicate_building",     "5"),
    ("not_a_photograph",       "not_a_photograph",       "6"),
    ("partial_or_detail",      "Building only partially visible, or detail/close-up shot", "7"),
    ("other",                  "other",                  "0"),
]

# ── State helpers ─────────────────────────────────────────────────────────────
def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    images = sorted(
        str(p) for p in RAW_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and "_rejected" not in p.parts
    )
    state = {"all_files": images, "decisions": {}, "current_index": 0}
    save_state(state)
    return state

def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))

def do_keep(state, filepath):
    state["decisions"][filepath] = {
        "decision": "keep", "reason": "", "new_path": None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

def do_reject(state, filepath, reason):
    dest_dir = REJECTED / reason
    dest_dir.mkdir(parents=True, exist_ok=True)
    src = Path(filepath)
    dst = dest_dir / src.name
    if src.exists():
        shutil.move(str(src), dst)
    state["decisions"][filepath] = {
        "decision": "reject", "reason": reason, "new_path": str(dst),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

def undo_decision(state, filepath):
    dec = state["decisions"].pop(filepath, None)
    if dec and dec["decision"] == "reject" and dec.get("new_path"):
        src = Path(dec["new_path"])
        dst = Path(filepath)
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dst)

def current_path(state, filepath):
    """Return the actual current location of a file (may have been moved)."""
    dec = state["decisions"].get(filepath)
    if dec and dec["decision"] == "reject" and dec.get("new_path"):
        return Path(dec["new_path"])
    return Path(filepath)

# ── App ───────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Brutalism Curator", layout="wide")

# Toggle: review only previously kept images
review_kept = st.sidebar.checkbox("Review kept images only (second-pass filtering)",
                                  value=False)
show_gallery = st.sidebar.checkbox("Gallery view of kept images", value=False)

if "state" not in st.session_state:
    st.session_state.state = load_state()

state     = st.session_state.state
decisions = state["decisions"]

# ── Gallery mode ──────────────────────────────────────────────────────────────
if show_gallery:
    kept_files = [f for f in state["all_files"]
                  if decisions.get(f, {}).get("decision") == "keep"]
    n_kept_g = len(kept_files)
    st.markdown(f"### Gallery — {n_kept_g} kept images")
    if not kept_files:
        st.info("No kept images yet.")
    else:
        cols_per_row = st.sidebar.slider("Columns", min_value=2, max_value=8, value=5)
        for row_start in range(0, n_kept_g, cols_per_row):
            row_files = kept_files[row_start : row_start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, fpath in zip(cols, row_files):
                actual = current_path(state, fpath)
                with col:
                    try:
                        img = Image.open(actual)
                        img.thumbnail((300, 300))
                        st.image(img, caption=Path(fpath).name, use_container_width=True)
                    except Exception:
                        st.warning(Path(fpath).name)
    st.stop()

if review_kept:
    all_files = [f for f in state["all_files"]
                 if decisions.get(f, {}).get("decision") == "keep"]
    if not all_files:
        st.info("No kept images to review yet."); st.stop()
    # Use a separate index key so it doesn't interfere with the main pass
    idx_key = "review_index"
    if idx_key not in st.session_state:
        st.session_state[idx_key] = 0
    idx_source = idx_key
else:
    all_files = state["all_files"]
    idx_key   = None
    idx_source = None

total = len(all_files)
if total == 0:
    st.error(f"No images found in {RAW_DIR}"); st.stop()

if review_kept:
    idx = min(st.session_state.review_index, total - 1)
else:
    idx = min(state["current_index"], total - 1)

filepath  = all_files[idx]
n_kept    = sum(1 for d in decisions.values() if d["decision"] == "keep")
n_rejected= sum(1 for d in decisions.values() if d["decision"] == "reject")
decided   = decisions.get(filepath)

# ── Keyboard shortcuts ────────────────────────────────────────────────────────
components.html("""
<script>
window.parent.document.addEventListener('keydown', function(e) {
    if (e.repeat) return;
    const tag = e.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA') return;
    const map = {
        'k': 'Keep',
        '1': 'not_brutalism',
        '2': 'low_quality',
        '3': 'obstructed',
        '4': 'interior_uninformative',
        '5': 'duplicate_building',
        '6': 'not_a_photograph',
        '7': 'partially visible',
        '0': 'other'
    };
    const text = map[e.key];
    if (!text) return;
    const buttons = window.parent.document.querySelectorAll('button');
    for (const btn of buttons) {
        if (btn.innerText.includes(text)) {
            btn.click();
            return;
        }
    }
});
</script>
""", height=0)

# ── Header ────────────────────────────────────────────────────────────────────
img_path = current_path(state, filepath)

try:
    img = Image.open(img_path)
    w, h = img.size
except Exception:
    img, w, h = None, 0, 0

mode_label = "Second-pass review (kept images)" if review_kept else "First pass"
st.markdown(
    f"### {mode_label} &nbsp;·&nbsp; Image {idx + 1} of {total} &nbsp;·&nbsp; "
    f"{n_kept} kept, {n_rejected} rejected"
)
st.progress(min((n_kept + n_rejected) / total, 1.0))

if decided:
    label = "✅ Kept" if decided["decision"] == "keep" else f"❌ Rejected: {decided['reason']}"
    st.info(f"Already decided: {label}")

# ── Image ─────────────────────────────────────────────────────────────────────
if img:
    st.image(img, width=800, caption=f"{Path(filepath).name}  ({w}×{h}px)")
else:
    st.warning(f"Could not load image: {img_path}")

# ── Buttons ───────────────────────────────────────────────────────────────────
st.markdown("---")

def advance():
    if review_kept:
        st.session_state.review_index = min(idx + 1, total - 1)
    else:
        state["current_index"] = min(idx + 1, total - 1)
        save_state(state)

def go_back():
    if review_kept:
        st.session_state.review_index = max(idx - 1, 0)
    else:
        undo_decision(state, all_files[idx - 1])
        state["current_index"] = idx - 1
        save_state(state)

def act(fn):
    fn(state, filepath)
    save_state(state)
    advance()
    st.rerun()

col_back, col_keep, *reason_cols = st.columns([1, 2] + [2] * len(REASONS))

with col_back:
    if st.button("← Back", disabled=(idx == 0)):
        go_back()
        st.rerun()

with col_keep:
    if st.button("✓ Keep  [k]", type="primary", use_container_width=True,
                 key="__keep__"):
        act(do_keep)

for col, (key, label, shortcut) in zip(reason_cols, REASONS):
    with col:
        btn_key = f"__r{REASONS.index((key, label, shortcut))}__"
        if st.button(f"{label}  [{shortcut}]", use_container_width=True, key=btn_key):
            act(lambda s, f, k=key: do_reject(s, f, k))

# ── Done ──────────────────────────────────────────────────────────────────────
if n_kept + n_rejected == total:
    st.success(f"All {total} images curated! {n_kept} kept, {n_rejected} rejected.")
