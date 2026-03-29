"""Tests for storage layer — RawStore round-trip and checkpoint."""

from __future__ import annotations

from datetime import date, datetime

import pyarrow as pa

from src.storage.raw_store import RawStore
from src.storage.schemas import CheckpointData, RawRecord


class TestRawStore:
    def test_save_and_load_single(self, tmp_store: RawStore, sample_record: RawRecord) -> None:
        """Save a single record and load it back."""
        tmp_store.save_batch([sample_record], source="test")
        table = tmp_store.load_source("test")

        assert table.num_rows == 1
        assert table.column("source")[0].as_py() == "test"
        assert table.column("car_brand")[0].as_py() == "Hyundai"
        assert table.column("text")[0].as_py() == sample_record.text

    def test_save_batch_appends(self, tmp_store: RawStore, sample_record: RawRecord) -> None:
        """Multiple save_batch calls to same source/date append data."""
        tmp_store.save_batch([sample_record], source="test")
        tmp_store.save_batch([sample_record], source="test")
        table = tmp_store.load_source("test")

        assert table.num_rows == 2

    def test_load_nonexistent_source(self, tmp_store: RawStore) -> None:
        """Loading a nonexistent source returns empty table."""
        table = tmp_store.load_source("nonexistent")
        assert isinstance(table, pa.Table)
        assert table.num_rows == 0

    def test_get_stats(self, tmp_store: RawStore, sample_record: RawRecord) -> None:
        """Stats should count records per source."""
        tmp_store.save_batch([sample_record], source="source_a")
        tmp_store.save_batch([sample_record, sample_record], source="source_b")
        stats = tmp_store.get_stats()

        assert stats["source_a"] == 1
        assert stats["source_b"] == 2

    def test_save_empty_batch_raises(self, tmp_store: RawStore) -> None:
        """Saving empty batch should raise ValueError."""
        import pytest

        with pytest.raises(ValueError, match="empty"):
            tmp_store.save_batch([], source="test")

    def test_checkpoint_save_load(self, tmp_store: RawStore) -> None:
        """Save and load a checkpoint."""
        cp = CheckpointData(
            last_collected_at=datetime(2026, 3, 29, 14, 30),
            last_page=42,
            last_url="http://example.com/page/42",
            total_records=1500,
        )
        tmp_store.save_checkpoint("test_source", cp)
        loaded = tmp_store.load_checkpoint("test_source")

        assert loaded is not None
        assert loaded.last_page == 42
        assert loaded.total_records == 1500
        assert loaded.last_url == "http://example.com/page/42"

    def test_checkpoint_not_found(self, tmp_store: RawStore) -> None:
        """Loading nonexistent checkpoint returns None."""
        assert tmp_store.load_checkpoint("nonexistent") is None

    def test_nullable_fields(self, tmp_store: RawStore) -> None:
        """Records with None fields should save and load correctly."""
        record = RawRecord(
            source="test",
            source_url="http://example.com/1",
            collected_at=datetime.now(),
            text="Simple text without car details.",
        )
        tmp_store.save_batch([record], source="test")
        table = tmp_store.load_source("test")

        assert table.num_rows == 1
        assert table.column("car_brand")[0].as_py() is None
        assert table.column("car_year")[0].as_py() is None
        assert table.column("mileage_km")[0].as_py() is None
