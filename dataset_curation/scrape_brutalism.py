"""
Scrape image metadata from Wikimedia Commons for Brutalist architecture categories.
Recursively walks subcategories up to --max-depth levels.

Usage:
    python scrape_brutalism.py [--limit N] [--max-depth N] [--output PATH]
"""

import argparse
import json
import re
import time
from pathlib import Path

import requests

CATEGORIES = [
    "Brutalist architecture in the United Kingdom",
    "Brutalist architecture in the United States",
    "Brutalist architecture in Germany",
    "Brutalist architecture in Japan",
    "Brutalist architecture in France",
    "Brutalist architecture in Brazil",
    "Brutalist architecture in Russia",
    "Brutalist architecture in Serbia",
    "Brutalist architecture in Croatia",
    "Brutalist architecture in Bosnia and Herzegovina",
    "Brutalist architecture in Slovakia",
    "Brutalist architecture in the Czech Republic",
    "Brutalist architecture in Poland",
    "Brutalist architecture in Italy",
    "Brutalist architecture in Canada",
    "Brutalist architecture in Australia",
    "Brutalist architecture in Mexico",
    "Brutalist architecture in Argentina",
    "Brutalist architecture in Spain",
    "Brutalist architecture in Portugal",
    "Brutalist architecture in Belgium",
    "Brutalist architecture in the Netherlands",
    "Brutalist architecture in Switzerland",
    "Brutalist architecture in Austria",
    "Brutalist architecture in Sweden",
    "Brutalist architecture in Norway",
    "Brutalist architecture in Denmark",
    "Brutalist architecture in Finland",
    "Brutalist architecture in Hungary",
    "Brutalist architecture in Romania",
    "Brutalist architecture in Bulgaria",
    "Brutalist architecture in Ukraine",
    "Brutalist architecture in India",
    "Brutalist architecture in Israel",
    "Brutalist architecture in New Zealand",
    "Brutalist architecture in South Africa",
    "Brutalist architecture in Singapore",
    "Brutalist architecture in Hong Kong",
    "Brutalist architecture in Lebanon",
    "Brutalist architecture in Turkey",
]

API_URL        = "https://commons.wikimedia.org/w/api.php"
HEADERS        = {"User-Agent": "arch-classifier-research/1.0 (educational project)"}
SLEEP          = 2.0
SLEEP_CATEGORY = 5.0
MAX_RETRIES    = 5


# ── HTTP ──────────────────────────────────────────────────────────────────────

def get_json(params):
    delay = 5.0
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 429:
                wait = delay * (2 ** attempt)
                print(f"  [429] waiting {wait:.0f}s (retry {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError as e:
            print(f"  [HTTP error] {e}")
            return None
        except Exception as e:
            print(f"  [error] {e}")
            return None
    print(f"  [failed after {MAX_RETRIES} retries]")
    return None


# ── Category walking ──────────────────────────────────────────────────────────

def fetch_all_members(category, limit=None):
    """Return (file_titles, subcat_names) from a category, paginating fully."""
    params = {
        "action":  "query",
        "list":    "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmtype":  "file|subcat",
        "cmlimit": "500",
        "format":  "json",
    }
    files, subcats = [], []
    while True:
        data = get_json(params)
        if data is None:
            break
        for m in data.get("query", {}).get("categorymembers", []):
            if m["ns"] == 6:    # File namespace
                files.append(m["title"])
                if limit and len(files) >= limit:
                    return files, subcats
            elif m["ns"] == 14: # Category namespace
                # Strip "Category:" prefix
                subcats.append(m["title"].removeprefix("Category:"))
        cont = data.get("continue", {}).get("cmcontinue")
        if not cont:
            break
        params["cmcontinue"] = cont
        time.sleep(SLEEP)
    return files, subcats


def fetch_imageinfo(titles):
    params = {
        "action":  "query",
        "titles":  "|".join(titles),
        "prop":    "imageinfo",
        "iiprop":  "url|size|mime|extmetadata",
        "format":  "json",
    }
    data = get_json(params)
    if data is None:
        return {}
    return data.get("query", {}).get("pages", {})


def extract_meta(extmeta, key):
    val = extmeta.get(key, {}).get("value", "")
    return re.sub(r"<[^>]+>", "", str(val)).strip()


# ── Recursive scrape ──────────────────────────────────────────────────────────

def scrape_recursive(category, out_file, depth, max_depth, limit, visited):
    if category in visited:
        return 0
    visited.add(category)

    indent = "  " * depth
    file_titles, subcats = fetch_all_members(category, limit)

    subcat_str = f", {len(subcats)} subcats" if subcats else ""
    print(f"{indent}{category} ({len(file_titles)} files{subcat_str})")

    # Write file records in batches of 50
    written = 0
    for i in range(0, len(file_titles), 50):
        batch = file_titles[i : i + 50]
        pages = fetch_imageinfo(batch)
        for page in pages.values():
            if page.get("ns", 0) == -1 or "imageinfo" not in page:
                continue
            info    = page["imageinfo"][0]
            extmeta = info.get("extmetadata", {})
            record  = {
                "filename":        page.get("title", ""),
                "url":             info.get("url", ""),
                "width":           info.get("width", 0),
                "height":          info.get("height", 0),
                "mime":            info.get("mime", ""),
                "license":         extract_meta(extmeta, "LicenseUrl"),
                "license_short":   extract_meta(extmeta, "LicenseShortName"),
                "artist":          extract_meta(extmeta, "Artist"),
                "source_category": category,
                "target_label":    "Brutalism",
            }
            out_file.write(json.dumps(record) + "\n")
            written += 1
        time.sleep(SLEEP)

    # Recurse only into style/geography subcategories, not building-specific ones
    if depth < max_depth:
        for subcat in subcats:
            if "brutali" not in subcat.lower():
                indent2 = "  " * (depth + 1)
                print(f"{indent2}[skipped — not a style/geography category] {subcat}")
                continue
            time.sleep(SLEEP_CATEGORY)
            written += scrape_recursive(subcat, out_file, depth + 1, max_depth, limit, visited)

    return written


# ── Dedup ─────────────────────────────────────────────────────────────────────

def dedup_jsonl(path):
    lines  = path.read_text(encoding="utf-8").splitlines()
    seen, kept = set(), []
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        fn = rec.get("filename", "")
        if fn not in seen:
            seen.add(fn)
            kept.append(line)
    removed = len(lines) - len(kept)
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return len(kept), removed


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",     type=int, default=None,
                        help="Max files per category node (for testing)")
    parser.add_argument("--max-per-node", type=int, default=50,
                        help="Max images taken from any single category node (default 50)")
    parser.add_argument("--max-depth", type=int, default=2,
                        help="Max subcategory recursion depth (default 2)")
    parser.add_argument("--output",    type=str,
                        default="dataset_curation/manifests/brutalism_raw.jsonl")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    visited = set()
    totals  = {}
    node_limit = args.limit or args.max_per_node

    with out_path.open("w", encoding="utf-8") as f:
        for i, cat in enumerate(CATEGORIES):
            if i > 0:
                time.sleep(SLEEP_CATEGORY)
            print(f"\n[{i+1}/{len(CATEGORIES)}] {cat}")
            n = scrape_recursive(cat, f, depth=0, max_depth=args.max_depth,
                                 limit=node_limit, visited=visited)
            totals[cat] = n

    # Dedup
    print("\nDeduplicating...")
    kept, removed = dedup_jsonl(out_path)
    print(f"  {removed} duplicates removed, {kept} unique records kept")

    # Summary
    print("\n── Summary ──────────────────────────────────────────────────────")
    for cat, n in totals.items():
        print(f"  {n:>5}  {cat}")
    print(f"  {'─'*5}")
    print(f"  {sum(totals.values()):>5}  TOTAL (before dedup)")
    print(f"  {kept:>5}  TOTAL (after dedup)")
    print(f"\nOutput → {out_path}")


if __name__ == "__main__":
    main()
