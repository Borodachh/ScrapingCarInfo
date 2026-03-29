"""Raw data storage in Parquet format with partitioning by source and date."""

import json
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import structlog

from src.storage.schemas import CheckpointData, RawRecord

logger = structlog.get_logger()


def _records_to_table(records: list[RawRecord]) -> pa.Table:
    """Convert a list of RawRecord to a PyArrow Table."""
    data: dict[str, list[object]] = {
        "source": [],
        "source_url": [],
        "collected_at": [],
        "car_brand": [],
        "car_model": [],
        "car_year": [],
        "car_engine": [],
        "car_transmission": [],
        "mileage_km": [],
        "ownership_months": [],
        "title": [],
        "text": [],
        "category": [],
        "tags": [],
        "extra": [],
    }
    for r in records:
        data["source"].append(r.source)
        data["source_url"].append(r.source_url)
        data["collected_at"].append(r.collected_at)
        data["car_brand"].append(r.car_brand)
        data["car_model"].append(r.car_model)
        data["car_year"].append(r.car_year)
        data["car_engine"].append(r.car_engine)
        data["car_transmission"].append(r.car_transmission)
        data["mileage_km"].append(r.mileage_km)
        data["ownership_months"].append(r.ownership_months)
        data["title"].append(r.title)
        data["text"].append(r.text)
        data["category"].append(r.category)
        data["tags"].append(json.dumps(r.tags, ensure_ascii=False))
        data["extra"].append(json.dumps(r.extra, ensure_ascii=False))

    schema = pa.schema([
        ("source", pa.string()),
        ("source_url", pa.string()),
        ("collected_at", pa.timestamp("us")),
        ("car_brand", pa.string()),
        ("car_model", pa.string()),
        ("car_year", pa.int32()),
        ("car_engine", pa.string()),
        ("car_transmission", pa.string()),
        ("mileage_km", pa.int32()),
        ("ownership_months", pa.int32()),
        ("title", pa.string()),
        ("text", pa.string()),
        ("category", pa.string()),
        ("tags", pa.string()),
        ("extra", pa.string()),
    ])
    return pa.table(data, schema=schema)


class RawStore:
    """Manager for raw data storage in Parquet files.

    Data is partitioned by source and collection date:
        data/raw/{source}/{YYYY-MM-DD}.parquet

    Args:
        base_path: Root directory for raw data storage.
    """

    def __init__(self, base_path: str = "data/raw") -> None:
        self.base_path = Path(base_path)

    def save_batch(self, records: list[RawRecord], source: str) -> Path:
        """Save a batch of records to Parquet, partitioned by date.

        Args:
            records: List of raw records to save.
            source: Source name for directory partitioning.

        Returns:
            Path to the written Parquet file.
        """
        if not records:
            raise ValueError("Cannot save empty batch")

        today = date.today().isoformat()
        source_dir = self.base_path / source
        source_dir.mkdir(parents=True, exist_ok=True)

        file_path = source_dir / f"{today}.parquet"
        table = _records_to_table(records)

        if file_path.exists():
            existing = pq.read_table(file_path)
            table = pa.concat_tables([existing, table])

        pq.write_table(table, file_path, compression="snappy")
        logger.info("batch_saved", source=source, records=len(records), path=str(file_path))
        return file_path

    def load_source(
        self,
        source: str,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> pa.Table:
        """Load data for a source, optionally filtered by date range.

        Args:
            source: Source name.
            date_from: Start date (inclusive).
            date_to: End date (inclusive).

        Returns:
            PyArrow Table with all matching records.
        """
        source_dir = self.base_path / source
        if not source_dir.exists():
            return pa.table({})

        tables: list[pa.Table] = []
        for file_path in sorted(source_dir.glob("*.parquet")):
            file_date_str = file_path.stem
            try:
                file_date = date.fromisoformat(file_date_str)
            except ValueError:
                continue
            if date_from and file_date < date_from:
                continue
            if date_to and file_date > date_to:
                continue
            tables.append(pq.read_table(file_path))

        if not tables:
            return pa.table({})
        return pa.concat_tables(tables)

    def get_stats(self) -> dict[str, int]:
        """Get record counts per source.

        Returns:
            Dict mapping source name to total record count.
        """
        stats: dict[str, int] = {}
        if not self.base_path.exists():
            return stats

        for source_dir in self.base_path.iterdir():
            if not source_dir.is_dir():
                continue
            total = 0
            for file_path in source_dir.glob("*.parquet"):
                meta = pq.read_metadata(file_path)
                total += meta.num_rows
            stats[source_dir.name] = total
        return stats

    def save_checkpoint(self, source: str, checkpoint: CheckpointData) -> Path:
        """Save collector checkpoint for incremental collection."""
        source_dir = self.base_path / source
        source_dir.mkdir(parents=True, exist_ok=True)
        cp_path = source_dir / ".checkpoint.json"
        cp_path.write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")
        return cp_path

    def load_checkpoint(self, source: str) -> CheckpointData | None:
        """Load collector checkpoint. Returns None if no checkpoint exists."""
        cp_path = self.base_path / source / ".checkpoint.json"
        if not cp_path.exists():
            return None
        return CheckpointData.model_validate_json(cp_path.read_text(encoding="utf-8"))
