"""NLP processing pipeline orchestrator."""

from __future__ import annotations

import hashlib
from datetime import datetime

import structlog

from src.processing.llm_classifier import ClassificationResult, LLMClassifier
from src.processing.spacy_extractor import SpacyExtractor
from src.processing.text_cleaner import CleanedText, TextCleaner
from src.storage.raw_store import RawStore
from src.storage.schemas import ProcessedRecord, RawRecord

logger = structlog.get_logger()


class ProcessingPipeline:
    """Orchestrates the NLP processing pipeline.

    Pipeline stages:
    1. TextCleaner: clean and normalize text
    2. SpacyExtractor: extract entities (mileage, components, cost, etc.)
    3. LLM Classifier (optional): classify component and failure type

    When LLM is unavailable, falls back to spaCy-only extraction (degraded mode).

    Args:
        spacy_model: spaCy model name for entity extraction.
        llm_config: LLM configuration dict. None disables LLM classification.
    """

    def __init__(
        self,
        spacy_model: str = "ru_core_news_lg",
        llm_config: dict[str, object] | None = None,
    ) -> None:
        self.cleaner = TextCleaner()
        self.extractor = SpacyExtractor(default_model=spacy_model)
        self.store = RawStore()
        self.llm: LLMClassifier | None = None

        if llm_config:
            try:
                self.llm = LLMClassifier(llm_config)
                logger.info("llm_classifier_enabled", backend=llm_config.get("backend"))
            except (ValueError, RuntimeError) as e:
                logger.warning("llm_classifier_disabled", error=str(e))

    def process_record(
        self,
        record: RawRecord,
        llm_result: ClassificationResult | None = None,
    ) -> ProcessedRecord | None:
        """Process a single raw record through the pipeline.

        Args:
            record: Raw record to process.
            llm_result: Pre-computed LLM classification (from batch processing).

        Returns:
            ProcessedRecord if successful, None if text is invalid.
        """
        cleaned = self.cleaner.clean(record.text)
        if not cleaned.is_valid:
            return None

        extraction = self.extractor.extract(cleaned.text, cleaned.language)

        # Merge LLM result with spaCy extraction
        if llm_result and llm_result.confidence > 0.3:
            component = llm_result.component
            sub_component = llm_result.sub_component
            failure_type = llm_result.failure_type
            severity = llm_result.severity
            confidence = llm_result.confidence
            is_warranty = llm_result.is_warranty
            # LLM mileage/cost as fallback
            llm_mileage = llm_result.mileage_km
            llm_cost = llm_result.repair_cost_rub
        else:
            component = extraction.components[0] if extraction.components else "OTHER"
            sub_component = None
            failure_type = "OTHER"
            severity = "MEDIUM"
            confidence = 0.5
            is_warranty = extraction.is_warranty_mentioned or None
            llm_mileage = None
            llm_cost = None

        # Priority: record metadata > spaCy extraction > LLM extraction
        mileage = record.mileage_km or extraction.mileage_km or llm_mileage
        cost = extraction.repair_cost_rub or llm_cost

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
            sub_component=sub_component,
            failure_type=failure_type,
            severity=severity,
            is_warranty=is_warranty,
            repair_cost_rub=cost,
            confidence=confidence,
            text_language=cleaned.language,
            processed_at=datetime.now(),
        )

    async def process_batch(self, records: list[RawRecord]) -> list[ProcessedRecord]:
        """Process a batch of raw records, optionally with LLM classification.

        Args:
            records: List of raw records.

        Returns:
            List of successfully processed records.
        """
        # Step 1: Clean all texts
        cleaned_map: dict[int, CleanedText] = {}
        valid_indices: list[int] = []
        for i, record in enumerate(records):
            cleaned = self.cleaner.clean(record.text)
            cleaned_map[i] = cleaned
            if cleaned.is_valid:
                valid_indices.append(i)

        # Step 2: LLM classification (if available)
        llm_results: dict[int, ClassificationResult] = {}
        if self.llm and valid_indices:
            texts = [cleaned_map[i].text for i in valid_indices]
            try:
                batch_results = await self.llm.classify_batch(texts)
                for idx, result in zip(valid_indices, batch_results):
                    llm_results[idx] = result
            except Exception as e:
                logger.warning("llm_batch_failed", error=str(e))

        # Step 3: Process each record
        results: list[ProcessedRecord] = []
        for i in valid_indices:
            processed = self.process_record(records[i], llm_results.get(i))
            if processed:
                results.append(processed)

        logger.info(
            "batch_processed",
            input_count=len(records),
            output_count=len(results),
            filtered_count=len(records) - len(results),
            llm_used=bool(llm_results),
        )
        return results

    async def close(self) -> None:
        """Clean up resources."""
        if self.llm:
            await self.llm.close()
