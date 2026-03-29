"""NLP processing pipeline orchestrator."""

from __future__ import annotations

import hashlib
from datetime import datetime

import structlog

from src.processing.spacy_extractor import SpacyExtractor
from src.processing.text_cleaner import TextCleaner
from src.storage.raw_store import RawStore
from src.storage.schemas import ProcessedRecord, RawRecord

logger = structlog.get_logger()


class ProcessingPipeline:
    """Orchestrates the NLP processing pipeline.

    Pipeline stages:
    1. TextCleaner: clean and normalize text
    2. SpacyExtractor: extract entities (mileage, components, cost, etc.)
    3. LLM Classifier: classify component and failure type (Phase 2)

    Args:
        spacy_model: spaCy model name for entity extraction.
    """

    def __init__(self, spacy_model: str = "ru_core_news_lg") -> None:
        self.cleaner = TextCleaner()
        self.extractor = SpacyExtractor(default_model=spacy_model)
        self.store = RawStore()

    def process_record(self, record: RawRecord) -> ProcessedRecord | None:
        """Process a single raw record through the pipeline.

        Args:
            record: Raw record to process.

        Returns:
            ProcessedRecord if successful, None if text is invalid.
        """
        # Step 1: Clean text
        cleaned = self.cleaner.clean(record.text)
        if not cleaned.is_valid:
            return None

        # Step 2: Extract entities
        extraction = self.extractor.extract(cleaned.text, cleaned.language)

        # Determine component (use first extracted or OTHER)
        component = extraction.components[0] if extraction.components else "OTHER"

        # Merge mileage: prefer metadata, fallback to extracted
        mileage = record.mileage_km or extraction.mileage_km

        # Generate raw_id from source URL
        raw_id = hashlib.sha256(f"{record.source}:{record.source_url}".encode()).hexdigest()[:16]

        return ProcessedRecord(
            raw_id=raw_id,
            source=record.source,
            car_brand=record.car_brand,
            car_model=record.car_model,
            car_year=record.car_year,
            car_engine=record.car_engine,
            car_transmission=record.car_transmission,
            mileage_km=mileage,
            ownership_months=record.ownership_months or extraction.ownership_months,
            component=component,
            sub_component=None,
            failure_type="OTHER",  # Will be classified by LLM in Phase 2
            severity="MEDIUM",  # Will be classified by LLM in Phase 2
            is_warranty=extraction.is_warranty_mentioned or None,
            repair_cost_rub=extraction.repair_cost_rub,
            confidence=0.5,  # Base confidence without LLM
            text_language=cleaned.language,
            processed_at=datetime.now(),
        )

    def process_batch(self, records: list[RawRecord]) -> list[ProcessedRecord]:
        """Process a batch of raw records.

        Args:
            records: List of raw records.

        Returns:
            List of successfully processed records.
        """
        results: list[ProcessedRecord] = []
        for record in records:
            processed = self.process_record(record)
            if processed:
                results.append(processed)

        logger.info(
            "batch_processed",
            input_count=len(records),
            output_count=len(results),
            filtered_count=len(records) - len(results),
        )
        return results
