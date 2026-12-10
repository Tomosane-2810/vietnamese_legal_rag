"""
Fetch `content` (full Markdown legal text) for the 469 filtered documents in `data/doanh_nghiep_metadata.json`
and join them into `data/doanh_nghiep_corpus.jsonl`.

How it works efficiently & safely:
1. Uses local `data/metadata.parquet` to compute the exact shard index (`row_idx // 50000`, from `00` to `10`)
   for every target `id` in milliseconds.
2. Checkpoints after every shard into `data/doanh_nghiep_corpus.jsonl` so it is 100% resumable
   (any shard whose target IDs are already saved is skipped automatically).
3. Queries one shard at a time via DuckDB (`SELECT id, content FROM read_parquet(url) WHERE id IN (...)`)
   so peak RAM stays under ~500 MB.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import duckdb

DATASET_ID = "vohuutridung/vietnamese-legal-documents"
SHARD_URL_TEMPLATE = (
    f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/content/data-{{shard:05d}}-of-00011.parquet"
)


def load_filtered_metadata(meta_path: Path) -> dict[int, dict]:
    """Load filtered metadata JSON and index by integer `id`."""
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {meta_path}. Hãy chạy `python scripts/explore_metadata.py` trước."
        )
    rows = json.loads(meta_path.read_text(encoding="utf-8"))
    return {int(r["id"]): r for r in rows if "id" in r}


def load_existing_ids(out_path: Path) -> set[int]:
    """Read already-fetched document IDs from the output JSONL file for resumability."""
    if not out_path.exists():
        return set()
    done: set[int] = set()
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj and obj.get("content"):
                    done.add(int(obj["id"]))
            except json.JSONDecodeError:
                continue
    return done


def map_ids_to_shards(parquet_path: Path, target_ids: set[int]) -> dict[int, list[int]]:
    """Use local `metadata.parquet` row positions (`row_idx // 50000`) to map each target ID to its shard 0..10."""
    con = duckdb.connect()
    p_str = str(parquet_path).replace("\\", "/")
    rows = con.execute(
        f"""
        SELECT id, (row_number() OVER () - 1) AS row_idx
        FROM read_parquet('{p_str}')
        """
    ).fetchall()

    shards: dict[int, list[int]] = defaultdict(list)
    for doc_id, r_idx in rows:
        doc_id_int = int(doc_id)
        if doc_id_int in target_ids:
            shards[int(r_idx) // 50000].append(doc_id_int)
    return dict(sorted(shards.items()))


def fetch_all_shards(
    meta_by_id: dict[int, dict],
    metadata_parquet: Path,
    out_path: Path,
    max_shards: int | None = None,
) -> None:
    """Fetch matching `content` rows shard-by-shard and append to `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    already_done = load_existing_ids(out_path)
    remaining_ids = set(meta_by_id.keys()) - already_done

    print(
        f"Tổng số văn bản cần lấy: {len(meta_by_id)} | "
        f"Đã có sẵn trong file: {len(already_done)} | "
        f"Còn phải tải: {len(remaining_ids)}"
    )
    if not remaining_ids:
        print(f"Tất cả {len(meta_by_id)} văn bản đã có đủ `content` tại {out_path}!")
        return

    shards_map = map_ids_to_shards(metadata_parquet, remaining_ids)
    con = duckdb.connect()
    total_fetched = len(already_done)
    processed_shards = 0

    for shard_idx, shard_ids in shards_map.items():
        if max_shards is not None and processed_shards >= max_shards:
            print(f"Đã dừng sau {processed_shards} mảnh theo giới hạn `--max-shards={max_shards}`.")
            break

        url = SHARD_URL_TEMPLATE.format(shard=shard_idx)
        id_sql = ", ".join(str(i) for i in shard_ids)
        t0 = time.time()
        print(
            f"\n[Mảnh {shard_idx:02d}/10] Đang rút trích {len(shard_ids)} văn bản từ Hugging Face...",
            flush=True,
        )

        rows = con.execute(
            f"SELECT id, content FROM read_parquet('{url}') WHERE id IN ({id_sql})"
        ).fetchall()

        with out_path.open("a", encoding="utf-8") as f:
            for doc_id, content in rows:
                doc_id_int = int(doc_id)
                record = {**meta_by_id[doc_id_int], "content": content}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        total_fetched += len(rows)
        processed_shards += 1
        elapsed = time.time() - t0
        print(
            f"[Mảnh {shard_idx:02d}/10] Hoàn tất {len(rows)}/{len(shard_ids)} văn bản "
            f"trong {elapsed:.1f}s (Tổng tiến độ: {total_fetched}/{len(meta_by_id)})",
            flush=True,
        )

    print(f"\nHoàn tất! Đã lưu {total_fetched}/{len(meta_by_id)} văn bản tại: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch content for filtered Vietnamese legal documents.")
    parser.add_argument(
        "--meta",
        default="data/doanh_nghiep_metadata.json",
        help="File metadata đã lọc (mặc định: data/doanh_nghiep_metadata.json)",
    )
    parser.add_argument(
        "--parquet",
        default="data/metadata.parquet",
        help="File metadata.parquet dùng để định vị shard cho từng ID",
    )
    parser.add_argument(
        "--out",
        default="data/doanh_nghiep_corpus.jsonl",
        help="File JSONL đầu ra chứa cả metadata + content",
    )
    parser.add_argument(
        "--max-shards",
        type=int,
        default=None,
        help="Giới hạn số mảnh Parquet tải trong 1 lần chạy (mặc định: tải hết 11 mảnh)",
    )
    args = parser.parse_args()

    meta_by_id = load_filtered_metadata(Path(args.meta))
    fetch_all_shards(meta_by_id, Path(args.parquet), Path(args.out), args.max_shards)


if __name__ == "__main__":
    main()
