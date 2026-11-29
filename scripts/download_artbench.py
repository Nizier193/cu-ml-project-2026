#!/usr/bin/env python
"""Download the 256x256 ArtBench-10 mirror and write images plus metadata.csv."""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "artbench10_256"

HF_REVISION = "79212fb0483da6041833057c1c8fb1ea11075997"
HF_BASE = f"https://huggingface.co/datasets/zguo0525/ArtBench/resolve/{HF_REVISION}/data"

# Filename, split, size in bytes.
SHARDS = [
    ("train-00000-of-00004.parquet", "train", 418_121_604),
    ("train-00001-of-00004.parquet", "train", 408_080_534),
    ("train-00002-of-00004.parquet", "train", 385_436_752),
    ("train-00003-of-00004.parquet", "train", 406_405_980),
    ("test-00000-of-00001.parquet", "test", 322_938_495),
]
TOTAL_BYTES = sum(s for _, _, s in SHARDS)

# Hugging Face ClassLabel order.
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
    for i, (name, _, size) in enumerate(SHARDS, 1):
        dest = raw_dir / name
        paths.append(dest)
        have = dest.stat().st_size if dest.exists() else 0
        if have == size and not force:
            print(f"[{i}/{len(SHARDS)}] {name}: already complete, skipping")
            continue
        if force or have > size:
            have = 0
        req = urllib.request.Request(f"{HF_BASE}/{name}")
        if have:
            req.add_header("Range", f"bytes={have}-")
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status == 200:
                have = 0
            elif (resp.status != 206 or not have
                  or resp.headers.get("Content-Range") != f"bytes {have}-{size - 1}/{size}"):
                raise RuntimeError(f"{name}: unexpected response for byte offset {have}")
            done = have
            next_report = 0.0
            with dest.open("ab" if have else "wb") as fh:
                while chunk := resp.read(1 << 20):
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


def _save_one(job: tuple[bytes, str, int]) -> bool:
    """Copy JPEG bytes or convert other formats to RGB JPEG."""
    blob, out_path, quality = job
    dest = Path(out_path)
    try:
        if blob[:3] == b"\xff\xd8\xff":
            dest.write_bytes(blob)
            return True

        from PIL import Image

        with Image.open(io.BytesIO(blob)) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            img.save(out_path, "JPEG", quality=quality, subsampling=0)
        return True
    except (OSError, ValueError) as exc:
        print(f"  !! failed {out_path}: {exc}", flush=True)
        return False


def unpack(out_dir: Path, shards: list[Path], workers: int, quality: int) -> None:
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    counters: dict[tuple[str, int], int] = {}
    rows: list[dict] = []
    failures = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path, (_, split, size) in zip(shards, SHARDS, strict=True):
            if path.stat().st_size != size:
                raise RuntimeError(f"{path}: incomplete shard")
            pf = pq.ParquetFile(path)
            print(f"Unpacking {path.name} ({pf.metadata.num_rows:,} rows)")
            for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
                blobs = batch.column("image").to_pylist()
                labels = batch.column("label").to_pylist()
                jobs = []
                batch_rows = []
                for blob, label in zip(blobs, labels):
                    if label is None or not 0 <= label < len(CLASSES):
                        raise ValueError(f"{path}: invalid label {label}")
                    style = CLASSES[label]
                    key = (split, label)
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
                    batch_rows.append(
                        {
                            "image_id": f"{split}/{style}/{style}_{idx:05d}",
                            "split": split,
                            "label": label,
                            "style": style,
                            "filename": f"{style}/{name}",
                        }
                    )
                for row, ok in zip(batch_rows, pool.map(_save_one, jobs, chunksize=32), strict=True):
                    if ok:
                        rows.append(row)
                    else:
                        failures += 1

    print(f"\nWrote {len(rows):,} images, {failures} failure(s)")
    ok = failures == 0
    for split, expected in EXPECTED.items():
        total = sum(1 for r in rows if r["split"] == split)
        flag = "OK" if total == expected else "MISMATCH"
        if total != expected:
            ok = False
        print(f"  {split:5s}: {total:>6,} / {expected:,}  {flag}")
    for label, style in enumerate(CLASSES):
        train = counters.get(("train", label), 0)
        test = counters.get(("test", label), 0)
        print(f"  {style:20s} {train:>6,} train / {test:>6,} test")
        ok &= train == EXPECTED["train"] // len(CLASSES)
        ok &= test == EXPECTED["test"] // len(CLASSES)
    if not ok:
        raise SystemExit("ArtBench-10 unpacking failed. Check the counts and errors above.")

    meta_path = out_dir / "metadata.csv"
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                            dir=out_dir, delete=False) as fh:
        temp_path = Path(fh.name)
        writer = csv.DictWriter(
            fh, fieldnames=["image_id", "split", "label", "style", "filename"]
        )
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(meta_path)
    print(f"Metadata: {meta_path}")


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

    unpack(args.out_dir, shards, args.workers, args.quality)

    if args.delete_raw:
        for path in shards:
            path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
