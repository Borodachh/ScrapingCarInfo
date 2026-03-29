"""CLI script for running NLP processing on collected data."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.processing.pipeline import ProcessingPipeline
from src.storage.raw_store import RawStore
from src.storage.schemas import RawRecord
from src.utils.logging_config import setup_logging

BATCH_SIZE = 100


def table_to_records(table: pa.Table) -> list[RawRecord]:
    """Convert a PyArrow Table back to a list of RawRecord."""
    records: list[RawRecord] = []
    for batch in table.to_batches():
        for i in range(batch.num_rows):
            row = {col: batch.column(col)[i].as_py() for col in table.column_names}

            # Parse JSON fields back
            if isinstance(row.get("tags"), str):
                row["tags"] = json.loads(row["tags"])
            if isinstance(row.get("extra"), str):
                row["extra"] = json.loads(row["extra"])

            records.append(RawRecord(**row))
    return records


def save_processed(records: list[dict[str, object]], source: str, output_dir: str = "data/processed") -> None:
    """Save processed records to Parquet."""
    if not records:
        return

    out_path = Path(output_dir) / source
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / f"{date.today().isoformat()}.parquet"

    table = pa.Table.from_pylist(records)

    if file_path.exists():
        existing = pq.read_table(file_path)
        table = pa.concat_tables([existing, table])

    pq.write_table(table, file_path, compression="snappy")
    print(f"Saved {len(records)} processed records to {file_path}")


def load_llm_config() -> dict[str, object] | None:
    """Load LLM config from sources.yaml. Returns None if not configured."""
    config_path = Path("config/sources.yaml")
    if not config_path.exists():
        return None
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config.get("llm")


async def run(sources: list[str], use_llm: bool = False) -> None:
    """Run processing for given sources."""
    store = RawStore()
    llm_config = load_llm_config() if use_llm else None
    pipeline = ProcessingPipeline(llm_config=llm_config)

    try:
        for source in sources:
            print(f"\n{'='*60}")
            print(f"Processing: {source}")
            print(f"{'='*60}")

            table = store.load_source(source)
            if table.num_rows == 0:
                print(f"No data found for source: {source}")
                continue

            raw_records = table_to_records(table)
            print(f"Loaded {len(raw_records)} raw records")

            all_processed: list[dict[str, object]] = []
            for i in range(0, len(raw_records), BATCH_SIZE):
                batch = raw_records[i : i + BATCH_SIZE]
                processed = await pipeline.process_batch(batch)
                all_processed.extend(r.model_dump() for r in processed)
                print(f"  Processed batch {i // BATCH_SIZE + 1}: {len(processed)}/{len(batch)} records")

            save_processed(all_processed, source)
            print(f"Total processed: {len(all_processed)}/{len(raw_records)}")
    finally:
        await pipeline.close()


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run NLP processing on raw data")
    parser.add_argument("--source", type=str, help="Source name to process")
    parser.add_argument("--all", action="store_true", help="Process all sources")
    parser.add_argument("--reprocess", action="store_true", help="Reprocess all records (ignore previous results)")
    parser.add_argument("--use-llm", action="store_true", help="Enable LLM classification (requires API key)")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level")
    args = parser.parse_args()

    setup_logging(args.log_level)

    store = RawStore()

    if args.all:
        stats = store.get_stats()
        sources = list(stats.keys())
    elif args.source:
        sources = [args.source]
    else:
        parser.print_help()
        sys.exit(1)

    asyncio.run(run(sources, use_llm=args.use_llm))


if __name__ == "__main__":
    main()
