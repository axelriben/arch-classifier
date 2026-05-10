"""
Download images from brutalism_raw.jsonl with filtering and parallelism.
Usage:
    python download_brutalism.py [--input PATH] [--output-dir PATH] [--manifest PATH]
"""

import argparse
import json
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

HEADERS     = {"User-Agent": "arch-classifier-research/1.0 (https://github.com/axelriben/arch-classifier; contact: axel.riben2@gmail.com)"}
WORKERS     = 1
SLEEP       = 1.0
RETRY_WAIT  = 10.0   # fallback if Retry-After header is missing
MAX_RETRIES = 6

ALLOWED_MIME = {"image/jpeg", "image/png"}
SKIP_KEYWORDS = {
    "plan", "drawing", "blueprint", "model", "sketch",
    "diagram", "logo", "map", "demolition", "construction",
}


def safe_filename(title):
    """Strip 'File:' prefix, replace spaces, remove unsafe characters."""
    name = title.removeprefix("File:").replace(" ", "_")
    return re.sub(r"[^\w.]", "", name)


def should_skip(entry):
    """Return skip_reason string if entry should be filtered, else None."""
    mime = entry.get("mime", "")
    if mime not in ALLOWED_MIME:
        return f"mime:{mime}"

    w, h = entry.get("width", 0), entry.get("height", 0)
    if min(w, h) < 224:
        return "min_dim<224"
    if max(w, h) > 8000:
        return "max_dim>8000"

    filename_lower = entry.get("filename", "").lower()
    for kw in SKIP_KEYWORDS:
        if kw in filename_lower:
            return f"keyword:{kw}"

    return None


def parse_retry_after(header_value):
    """Parse Retry-After header — either seconds or HTTP-date. Returns float seconds."""
    try:
        return float(header_value)
    except (TypeError, ValueError):
        pass
    try:
        then = parsedate_to_datetime(header_value)
        delta = (then - __import__("datetime").datetime.now(__import__("datetime").timezone.utc)).total_seconds()
        return max(delta, 0.0)
    except Exception:
        return None


def download_one(entry, out_dir, results, lock):
    skip_reason = should_skip(entry)
    local_name  = safe_filename(entry.get("filename", "unknown"))
    local_path  = out_dir / local_name
    url         = entry.get("url", "")

    base_record = {
        "filename":   entry.get("filename", ""),
        "local_path": str(local_path),
        "license":    entry.get("license_short", entry.get("license", "")),
        "url":        url,
    }

    if skip_reason:
        record = {**base_record, "status": "skipped", "skip_reason": skip_reason}
        with lock:
            results.append(record)
        return

    if local_path.exists():
        record = {**base_record, "status": "skipped", "skip_reason": "already_exists"}
        with lock:
            results.append(record)
        return

    time.sleep(SLEEP)

    last_error = ""
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)

            if r.status_code == 403:
                last_error = f"403 blocked: {url}"
                record = {**base_record, "status": "blocked", "skip_reason": last_error}
                with lock:
                    results.append(record)
                return

            if r.status_code in (429, 503):
                raw_ra = r.headers.get("Retry-After")
                wait   = parse_retry_after(raw_ra)
                if wait is None:
                    wait = RETRY_WAIT * (2 ** attempt)
                wait += random.uniform(0.5, 2.0)   # jitter
                print(f"\n  [{r.status_code}] Retry-After={raw_ra!r} → waiting {wait:.1f}s "
                      f"(attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
                continue

            r.raise_for_status()
            local_path.write_bytes(r.content)
            record = {**base_record, "status": "ok", "skip_reason": ""}
            with lock:
                results.append(record)
            return

        except requests.exceptions.HTTPError as e:
            last_error = str(e)[:200]
            break
        except Exception as e:
            last_error = str(e)[:200]
            time.sleep(RETRY_WAIT)

    record = {**base_record, "status": "failed", "skip_reason": last_error}
    with lock:
        results.append(record)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",    default="dataset_curation/manifests/brutalism_raw.jsonl")
    parser.add_argument("--output-dir", default="data/wikimedia_brutalism_raw")
    parser.add_argument("--manifest", default="dataset_curation/manifests/brutalism_downloaded.jsonl")
    args = parser.parse_args()

    in_path  = Path(args.input)
    out_dir  = Path(args.output_dir)
    man_path = Path(args.manifest)

    out_dir.mkdir(parents=True, exist_ok=True)
    man_path.parent.mkdir(parents=True, exist_ok=True)

    entries = []
    with in_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    print(f"Loaded {len(entries)} entries from {in_path}")

    results = []
    lock    = threading.Lock()
    done    = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(download_one, e, out_dir, results, lock): e
            for e in entries
        }
        for fut in as_completed(futures):
            fut.result()   # surface any unexpected exceptions
            done += 1
            if done % 20 == 0 or done == len(entries):
                print(f"  {done}/{len(entries)} processed", end="\r")

    print()

    # Write manifest
    with man_path.open("w", encoding="utf-8") as f:
        for rec in results:
            f.write(json.dumps(rec) + "\n")

    # Summary
    ok      = [r for r in results if r["status"] == "ok"]
    skipped = [r for r in results if r["status"] == "skipped"]
    blocked = [r for r in results if r["status"] == "blocked"]
    failed  = [r for r in results if r["status"] == "failed"]

    skip_counts = defaultdict(int)
    for r in skipped:
        skip_counts[r["skip_reason"]] += 1

    print(f"\n── Summary ──────────────────────────────────────────")
    print(f"  {len(ok):>5}  downloaded successfully")
    print(f"  {len(skipped):>5}  skipped")
    for reason, n in sorted(skip_counts.items(), key=lambda x: -x[1]):
        print(f"           {n:>5}  {reason}")
    print(f"  {len(blocked):>5}  blocked (403 — policy, not retried)")
    print(f"  {len(failed):>5}  failed")
    if failed:
        print(f"           sample error: {failed[0]['skip_reason']}")
    print(f"\nManifest → {man_path}")


if __name__ == "__main__":
    main()
