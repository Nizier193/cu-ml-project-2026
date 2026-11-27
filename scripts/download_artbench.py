#!/usr/bin/env python
"""Download ArtBench-10 and unpack it into an ImageFolder layout.

The official ArtBench-10 download host (artbench.eecs.berkeley.edu) has been
retired: every file URL listed in the paper / GitHub repo now answers 404.
This script therefore pulls the byte-identical 256x256 release from the public
Hugging Face mirror `zguo0525/ArtBench` (60 000 images, 10 styles, 50 000 / 10 000
train/test split, Parquet shards with an embedded `image` + `label` column) and
converts it to the layout the original `artbench-10-imagefolder-split.tar`
used, so `torchvision.datasets.ImageFolder` and the repo's own `artbench.py`
keep working unchanged. The mirror already stores JPEG payloads, so images are
written byte-for-byte (no re-encoding, no generation loss).

    data/artbench10_256/
        train/<style>/<id>.jpg
        test/<style>/<id>.jpg
        metadata.csv

Usage
-----
    python scripts/download_artbench.py                  # download + unpack
    python scripts/download_artbench.py --workers 8      # parallel unpack
    python scripts/download_artbench.py --delete-raw     # drop the parquet after

Only numpy-free, dependency-light imports are used: `pyarrow` (parquet) and
`Pillow` (decode / re-encode).
"""

from __future__ import annotations

import argparse
import csv
import io
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# --- Dataset identity -------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "artbench10_256"

HF_BASE = "https://huggingface.co/datasets/zguo0525/ArtBench/resolve/main/data"

# (filename, split, expected size in bytes) -- sizes are checked to detect
# truncated downloads and resume them.
SHARDS = [
    ("train-00000-of-00004.parquet", "train", 418_121_604),
    ("train-00001-of-00004.parquet", "train", 408_080_534),
    ("train-00002-of-00004.parquet", "train", 385_436_752),
    ("train-00003-of-00004.parquet", "train", 406_405_980),
    ("test-00000-of-00001.parquet", "test", 322_938_495),
]
TOTAL_BYTES = sum(s for _, _, s in SHARDS)

# Label order as declared in the dataset card / Hugging Face `ClassLabel`.
CLASSES = [
    "expressionism",
    "art_nouveau",
    "renaissance",
    "ukiyo_e",
    "realism",
    "romanticism",
    "surrealism",
    "impressionism",
    "baroque",
    "post_impressionism",
]

EXPECTED = {"train": 50_000, "test": 10_000}


# --- Download ---------------------------------------------------------------


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def download(raw_dir: Path, force: bool = False) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    print(f"Downloading {len(SHARDS)} shard(s), {human(TOTAL_BYTES)} total -> {raw_dir}")
    for i, (name, split, size) in enumerate(SHARDS, 1):
        dest = raw_dir / name
        paths.append(dest)
        if dest.exists() and dest.stat().st_size == size and not force:
            print(f"[{i}/{len(SHARDS)}] {name}: already complete, skipping")
            continue
        # Resume a partial file if the server supports ranges.
        have = dest.stat().st_size if dest.exists() and not force else 0
        if force and dest.exists():
            dest.unlink()
            have = 0
        req = urllib.request.Request(f"{HF_BASE}/{name}")
        if have:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "ab") as fh:
            done = have
            next_report = 0.0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                pct = 100 * done / size
                if pct >= next_report:
                    rate = done / max(time.time() - t0, 1e-6)
                    print(
                        f"[{i}/{len(SHARDS)}] {name}: {pct:5.1f}% "
                        f"({human(done)}/{human(size)}, {human(rate)}/s)",
                        flush=True,
                    )
                    next_report = pct + 10
        got = dest.stat().st_size
        if got != size:
            raise RuntimeError(f"{name}: size mismatch {got} != {size}; re-run to resume")
        print(f"[{i}/{len(SHARDS)}] {name}: OK ({human(got)})")
    return paths


# --- Unpack -----------------------------------------------------------------


def _save_one(job: tuple[bytes, str, int]) -> tuple[bool, int]:
    """Write one image blob to disk. Runs in a worker process.

    The mirror stores JPEG payloads, so the normal case is a byte-for-byte copy:
    no generation loss and no decode/encode cost. Anything else (PNG and friends)
    is decoded and re-encoded at the requested quality.
    """
    blob, out_path, quality = job
    dest = Path(out_path)
    try:
        if blob[:3] == b"\xff\xd8\xff":
            dest.write_bytes(blob)
            return True, len(blob)

        from PIL import Image

        with Image.open(io.BytesIO(blob)) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(out_path, "JPEG", quality=quality, subsampling=0)
        return True, dest.stat().st_size
    except Exception as exc:  # pragma: no cover - defensive
        print(f"  !! failed {out_path}: {exc}", flush=True)
        return False, 0


def unpack(
    raw_dir: Path, out_dir: Path, shards: list[Path], workers: int, quality: int
) -> None:
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    counters: dict[tuple[str, int], int] = {}
    rows: list[dict] = []
    failures = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path, (_name, split, _size) in zip(shards, SHARDS):
            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(path)
            pf = pq.ParquetFile(path)
            print(f"Unpacking {path.name} ({pf.metadata.num_rows:,} rows)")
            for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
                blobs = batch.column("image").to_pylist()
                labels = batch.column("label").to_pylist()
                jobs = []
                for blob, label in zip(blobs, labels):
                    style = CLASSES[int(label)]
                    key = (split, int(label))
                    idx = counters.get(key, 0)
                    counters[key] = idx + 1
                    style_dir = out_dir / split / style
                    style_dir.mkdir(parents=True, exist_ok=True)
                    name = f"{style}_{idx:05d}.jpg"
                    dest = style_dir / name
                    data = blob["bytes"] if isinstance(blob, dict) else blob
                    if data is None:  # image stored by path instead of bytes
                        failures += 1
                        continue
                    jobs.append((data, str(dest), quality))
                    rows.append(
                        {
                            "image_id": f"{split}/{style}/{style}_{idx:05d}",
                            "split": split,
                            "label": int(label),
                            "style": style,
                            "filename": f"{style}/{name}",
                        }
                    )
                results = list(pool.map(_save_one, jobs, chunksize=32))
                failures += sum(0 if ok else 1 for ok, _ in results)

    meta_path = out_dir / "metadata.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["image_id", "split", "label", "style", "filename"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows):,} images, {failures} failure(s)")
    print(f"Metadata: {meta_path}")

    # --- verification -------------------------------------------------------
    ok = True
    for split, expected in EXPECTED.items():
        total = sum(1 for r in rows if r["split"] == split)
        flag = "OK" if total == expected else "MISMATCH"
        if total != expected:
            ok = False
        print(f"  {split:5s}: {total:>6,} / {expected:,}  {flag}")
    per_style: dict[str, int] = {}
    for r in rows:
        per_style[r["style"]] = per_style.get(r["style"], 0) + 1
    for style in CLASSES:
        n = per_style.get(style, 0)
        print(f"  {style:20s} {n:>6,}")
    if not ok:
        raise SystemExit("Dataset counts do not match ArtBench-10 (60k images).")


# --- CLI --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="where parquet shards live")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR, help="ImageFolder output root")
    p.add_argument("--workers", type=int, default=4, help="parallel JPEG encoders")
    p.add_argument("--quality", type=int, default=95,
                   help="JPEG quality for non-JPEG sources (JPEG blobs are copied as-is)")
    p.add_argument("--force-download", action="store_true", help="re-download shards")
    p.add_argument("--delete-raw", action="store_true", help="delete parquet after unpacking")
    p.add_argument("--skip-download", action="store_true", help="assume shards are present")
    args = p.parse_args(argv)

    if not args.skip_download:
        shards = download(args.raw_dir, force=args.force_download)
    else:
        shards = [args.raw_dir / name for name, _, _ in SHARDS]

    unpack(args.raw_dir, args.out_dir, shards, args.workers, args.quality)

    if args.delete_raw:
        print(f"Removing {args.raw_dir} (--delete-raw)")
        shutil.rmtree(args.raw_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
