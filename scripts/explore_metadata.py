"""
Explore and filter metadata from `vohuutridung/vietnamese-legal-documents` using DuckDB.

- Caches `metadata/data-00000-of-00001.parquet` (~81.8 MB) locally at `data/metadata.parquet`
  so all subsequent SQL queries run in milliseconds offline.
- Computes exact counts for Level 3 (all), Level 2 (core legal types, all years),
  and Level 1 (core legal types, year >= min_year).
- Exports the Level 1 filtered metadata records to JSON.
"""

import argparse
import json
from pathlib import Path
import urllib.request
import duckdb

DATASET_ID = "vohuutridung/vietnamese-legal-documents"
METADATA_URL = (
    f"https://huggingface.co/datasets/{DATASET_ID}/resolve/main/metadata/data-00000-of-00001.parquet"
)
CORE_LEGAL_TYPES = ("Bộ luật", "Luật", "Nghị định", "Thông tư", "Nghị quyết")


def ensure_metadata_parquet(local_path: Path) -> Path:
    """Download the 81.8 MB metadata parquet file once and cache it locally."""
    if local_path.exists() and local_path.stat().st_size > 80_000_000:
        print(f"[Cache] Sử dụng file metadata đã tải sẵn: {local_path} ({local_path.stat().st_size / 1e6:.1f} MB)")
        return local_path

    local_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Download] Đang tải metadata parquet (~81.8 MB) từ Hugging Face về {local_path}...")
    req = urllib.request.Request(METADATA_URL, headers={"User-Agent": "ez-rag/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, local_path.open("wb") as out_file:
        downloaded = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            if downloaded % (10 * 1024 * 1024) == 0:
                print(f"  ... đã tải {downloaded / 1e6:.1f} MB")
    print(f"[Download] Hoàn tất tải {local_path.stat().st_size / 1e6:.1f} MB.")
    return local_path


def run_duckdb_filter(
    parquet_path: Path,
    sector_keyword: str,
    min_year: int,
    output_path: Path,
) -> None:
    """Query the cached metadata parquet with DuckDB and save Level 1 filtered rows."""
    con = duckdb.connect()
    p_str = str(parquet_path).replace("\\", "/")
    types_sql = ", ".join(f"'{t}'" for t in CORE_LEGAL_TYPES)

    # Create an enriched view with extracted 4-digit year from DD/MM/YYYY issuance_date
    con.execute(
        f"""
        CREATE VIEW meta AS
        SELECT
            id,
            document_number,
            title,
            url,
            legal_type,
            legal_sectors,
            issuing_authority,
            issuance_date,
            signers,
            TRY_CAST( SPLIT_PART(issuance_date, '/', 3) AS INTEGER ) AS year
        FROM read_parquet('{p_str}')
        """
    )

    total_docs = con.execute("SELECT COUNT(*) FROM meta").fetchone()[0]
    level3_count = con.execute(
        "SELECT COUNT(*) FROM meta WHERE legal_sectors ILIKE ?",
        [f"%{sector_keyword}%"],
    ).fetchone()[0]
    level2_count = con.execute(
        f"SELECT COUNT(*) FROM meta WHERE legal_sectors ILIKE ? AND legal_type IN ({types_sql})",
        [f"%{sector_keyword}%"],
    ).fetchone()[0]
    level1_count = con.execute(
        f"""
        SELECT COUNT(*) FROM meta
        WHERE legal_sectors ILIKE ?
          AND legal_type IN ({types_sql})
          AND year >= ?
        """,
        [f"%{sector_keyword}%", min_year],
    ).fetchone()[0]

    print("\n=== THỐNG KÊ METADATA TRÊN TOÀN DATASET ===")
    print(f"Tổng số văn bản toàn dataset            : {total_docs:,}")
    print(f"Mức 3 (Mọi văn bản '{sector_keyword}')          : {level3_count:,}")
    print(f"Mức 2 (Chỉ Luật/NĐ/TT/NQ, mọi năm)      : {level2_count:,}")
    print(f"Mức 1 (Chỉ Luật/NĐ/TT/NQ, năm >= {min_year})  : {level1_count:,}")

    print(f"\n=== PHÂN BỐ MỨC 1 THEO LOẠI VĂN BẢN (năm >= {min_year}) ===")
    by_type = con.execute(
        f"""
        SELECT legal_type, COUNT(*) AS cnt
        FROM meta
        WHERE legal_sectors ILIKE ?
          AND legal_type IN ({types_sql})
          AND year >= ?
        GROUP BY legal_type
        ORDER BY cnt DESC
        """,
        [f"%{sector_keyword}%", min_year],
    ).fetchall()
    for ltype, cnt in by_type:
        print(f"  - {ltype:<15}: {cnt:,}")

    print(f"\n=== PHÂN BỐ MỨC 1 THEO NĂM BAN HÀNH ===")
    by_year = con.execute(
        f"""
        SELECT year, COUNT(*) AS cnt
        FROM meta
        WHERE legal_sectors ILIKE ?
          AND legal_type IN ({types_sql})
          AND year >= ?
        GROUP BY year
        ORDER BY year DESC
        """,
        [f"%{sector_keyword}%", min_year],
    ).fetchall()
    for yr, cnt in by_year:
        print(f"  - Năm {yr}: {cnt:,}")

    # Fetch all Level 1 rows ordered by year DESC, id DESC
    cols = [
        "id",
        "document_number",
        "title",
        "url",
        "legal_type",
        "legal_sectors",
        "issuing_authority",
        "issuance_date",
        "signers",
        "year",
    ]
    rows = con.execute(
        f"""
        SELECT {", ".join(cols)}
        FROM meta
        WHERE legal_sectors ILIKE ?
          AND legal_type IN ({types_sql})
          AND year >= ?
        ORDER BY CASE WHEN legal_type = 'Luật' THEN 0 ELSE 1 END, year DESC, id DESC
        """,
        [f"%{sector_keyword}%", min_year],
    ).fetchall()

    records = [dict(zip(cols, r)) for r in rows]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu {len(records):,} bản ghi Mức 1 vào: {output_path}")

    print("\n=== CÁC VĂN BẢN 'LUẬT' TIÊU BIỂU TRONG MỨC 1 ===")
    law_samples = [r for r in records if r["legal_type"] in ("Luật", "Bộ luật")][:10]
    for s in law_samples:
        print(f"  * [id={s['id']}] ({s['issuance_date']}) {s['document_number']} - {s['title'][:85]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter Vietnamese legal metadata with DuckDB.")
    parser.add_argument("--sector", default="Doanh nghiệp", help="Từ khóa lĩnh vực")
    parser.add_argument("--min-year", type=int, default=2020, help="Năm ban hành tối thiểu")
    parser.add_argument(
        "--parquet",
        default="data/metadata.parquet",
        help="Đường dẫn cache file metadata parquet",
    )
    parser.add_argument(
        "--out",
        default="data/doanh_nghiep_metadata.json",
        help="Đường dẫn file JSON lưu metadata Mức 1",
    )
    args = parser.parse_args()

    parquet_file = ensure_metadata_parquet(Path(args.parquet))
    run_duckdb_filter(parquet_file, args.sector, args.min_year, Path(args.out))


if __name__ == "__main__":
    main()
