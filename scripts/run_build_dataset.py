"""CLI script for building the final dataset."""

from __future__ import annotations

import argparse

import pyarrow.parquet as pq

from src.dataset.builder import DatasetBuilder
from src.dataset.deduplication import deduplicate
from src.dataset.validation import validate_dataset
from src.utils.logging_config import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the final failures dataset")
    parser.add_argument("--min-quality", type=float, default=0.0, help="Minimum data_quality_score (0.0-1.0)")
    parser.add_argument("--export-csv", action="store_true", help="Also export as CSV")
    parser.add_argument("--skip-dedup", action="store_true", help="Skip deduplication step")
    parser.add_argument("--skip-validation", action="store_true", help="Skip validation step")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level")
    args = parser.parse_args()

    setup_logging(args.log_level)

    print("=" * 60)
    print("Building final dataset")
    print("=" * 60)

    # Step 1: Build (normalize + enrich)
    builder = DatasetBuilder()
    output_path = builder.build(min_quality=args.min_quality)
    print(f"\nInitial dataset: {output_path}")

    # Load for post-processing
    table = pq.read_table(output_path)
    df = table.to_pandas()
    print(f"Records after build: {len(df):,}")

    # Step 2: Deduplication
    if not args.skip_dedup:
        print("\n--- Deduplication ---")
        df = deduplicate(df)
        print(f"Records after dedup: {len(df):,}")

    # Step 3: Validation
    if not args.skip_validation:
        print("\n--- Validation ---")
        df = validate_dataset(df)
        print(f"Records after validation: {len(df):,}")

    # Save final
    import pyarrow as pa

    final_table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(final_table, output_path, compression="snappy")
    print(f"\nFinal dataset saved: {output_path} ({len(df):,} records)")

    # Export CSV
    if args.export_csv:
        csv_path = output_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False, encoding="utf-8")
        print(f"CSV exported: {csv_path}")

    # Summary
    print(f"\n{'=' * 60}")
    print("Dataset summary:")
    print(f"  Total records: {len(df):,}")
    if "source" in df.columns:
        print(f"  Sources: {df['source'].nunique()}")
        for src, cnt in df["source"].value_counts().items():
            print(f"    {src}: {cnt:,}")
    if "brand" in df.columns:
        print(f"  Unique brands: {df['brand'].nunique()}")
    if "data_quality_score" in df.columns:
        print(f"  Avg quality score: {df['data_quality_score'].mean():.2f}")


if __name__ == "__main__":
    main()
