"""Scrapy item pipelines for converting items to RawRecord and saving to Parquet."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from src.storage.raw_store import RawStore
from src.storage.schemas import RawRecord

if TYPE_CHECKING:
    from scrapy import Spider

logger = structlog.get_logger()

BATCH_SIZE = 500


class RawStorePipeline:
    """Pipeline that converts Scrapy items to RawRecord and saves in batches to Parquet."""

    def __init__(self) -> None:
        self.store = RawStore()
        self.batch: list[RawRecord] = []

    def process_item(self, item: dict[str, Any], spider: Spider) -> dict[str, Any]:
        """Convert item to RawRecord and add to batch."""
        record = RawRecord(**item)
        self.batch.append(record)

        if len(self.batch) >= BATCH_SIZE:
            self._flush(spider.name)

        return item

    def close_spider(self, spider: Spider) -> None:
        """Flush remaining records on spider close."""
        if self.batch:
            self._flush(spider.name)

    def _flush(self, source: str) -> None:
        self.store.save_batch(self.batch, source=source)
        logger.info("batch_flushed", source=source, count=len(self.batch))
        self.batch = []
