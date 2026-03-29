"""Dataset builder — normalization, warranty enrichment, final assembly."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import structlog
import yaml

logger = structlog.get_logger()


def _load_taxonomy() -> dict[str, Any]:
    path = Path("config/taxonomy.yaml")
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class DatasetBuilder:
    """Transforms processed records into the final normalized dataset.

    Steps:
    1. Load all processed Parquet files
    2. Normalize brands, models, engines, transmissions
    3. Enrich with warranty period data
    4. Compute within_warranty flag
    5. Save to data/final/failures_dataset.parquet
    """

    def __init__(
        self,
        processed_dir: str = "data/processed",
        output_dir: str = "data/final",
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.output_dir = Path(output_dir)
        self._taxonomy = _load_taxonomy()
        self._brand_map = self._build_brand_map()
        self._transmission_map = self._build_transmission_map()
        self._fuel_map = self._build_fuel_map()
        self._warranty = self._taxonomy.get("warranty_periods", {})

    def _build_brand_map(self) -> dict[str, str]:
        raw = self._taxonomy.get("brand_normalization", {})
        return {k.lower(): v for k, v in raw.items()}

    def _build_transmission_map(self) -> dict[str, str]:
        result: dict[str, str] = {}
        mapping = self._taxonomy.get("transmission_mapping", {})
        for lang_map in mapping.values():
            for k, v in lang_map.items():
                result[k.lower()] = v
        return result

    def _build_fuel_map(self) -> dict[str, str]:
        result: dict[str, str] = {}
        mapping = self._taxonomy.get("engine_fuel_mapping", {})
        for lang_map in mapping.values():
            for k, v in lang_map.items():
                result[k.lower()] = v
        return result

    def build(self, min_quality: float = 0.0) -> Path:
        """Build the final dataset.

        Args:
            min_quality: Minimum data_quality_score to include (0.0-1.0).

        Returns:
            Path to the output Parquet file.
        """
        tables = self._load_processed()
        if not tables:
            raise ValueError("No processed data found")

        combined = pa.concat_tables(tables)
        df = combined.to_pandas()
        logger.info("loaded_processed", rows=len(df))

        # Normalize
        df["brand"] = df["car_brand"].apply(self.normalize_brand)
        df["model"] = df["car_model"].apply(self.normalize_model)
        df["year"] = df["car_year"]
        df["transmission"] = df["car_transmission"].apply(self.normalize_transmission)
        df["engine_fuel"] = df["car_engine"].apply(self.detect_fuel_type)
        df["engine_type"] = df["car_engine"]
        df["country"] = df["source"].apply(lambda s: "US" if s == "nhtsa" else "RU")

        # Record ID
        df["record_id"] = [str(uuid.uuid4()) for _ in range(len(df))]

        # Warranty enrichment
        df["warranty_period_months"] = df["brand"].apply(
            lambda b: self._warranty.get(b, {}).get("months") if b else None
        )
        warranty_mileage = df["brand"].apply(
            lambda b: self._warranty.get(b, {}).get("mileage_km") if b else None
        )

        # Compute car_age_months (approximate from year)
        current_year = datetime.now().year
        df["car_age_months"] = df["year"].apply(
            lambda y: (current_year - int(y)) * 12 if y and y > 1990 else None
        )

        # within_warranty
        df["within_warranty"] = False
        for idx in df.index:
            wp_months = df.at[idx, "warranty_period_months"]
            wp_mileage = warranty_mileage.get(idx)  # type: ignore[union-attr]
            age = df.at[idx, "car_age_months"]
            mileage = df.at[idx, "mileage_km"]

            if wp_months is not None and age is not None:
                age_ok = age <= wp_months
                mileage_ok = mileage <= wp_mileage if (mileage is not None and wp_mileage is not None) else True
                df.at[idx, "within_warranty"] = age_ok and mileage_ok

        # Compute data_quality_score
        df["data_quality_score"] = df.apply(self._compute_quality_score, axis=1)

        # Filter by min_quality
        if min_quality > 0:
            before = len(df)
            df = df[df["data_quality_score"] >= min_quality]
            logger.info("quality_filtered", before=before, after=len(df), min_quality=min_quality)

        # Select final columns
        final_columns = [
            "record_id", "source", "brand", "model", "year",
            "engine_type", "engine_fuel", "transmission",
            "mileage_km", "car_age_months",
            "component", "sub_component", "failure_type", "severity",
            "is_warranty", "warranty_period_months", "within_warranty",
            "repair_cost_rub", "country", "data_quality_score",
        ]
        existing_cols = [c for c in final_columns if c in df.columns]
        df_final = df[existing_cols]

        # Save
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / "failures_dataset.parquet"
        table = pa.Table.from_pandas(df_final, preserve_index=False)
        pq.write_table(table, output_path, compression="snappy")

        logger.info("dataset_built", rows=len(df_final), path=str(output_path))
        return output_path

    def _load_processed(self) -> list[pa.Table]:
        tables: list[pa.Table] = []
        if not self.processed_dir.exists():
            return tables
        for source_dir in self.processed_dir.iterdir():
            if not source_dir.is_dir():
                continue
            for parquet_file in source_dir.glob("*.parquet"):
                tables.append(pq.read_table(parquet_file))
        return tables

    def normalize_brand(self, brand: str | None) -> str | None:
        """Normalize brand name using taxonomy mapping."""
        if not brand:
            return None
        lower = brand.strip().lower()
        if lower in self._brand_map:
            return self._brand_map[lower]
        # Try to match capitalized form
        capitalized = brand.strip().title()
        if capitalized in self._warranty:
            return capitalized
        return brand.strip()

    def normalize_model(self, model: str | None) -> str | None:
        """Basic model normalization — strip and title case."""
        if not model:
            return None
        return model.strip().title()

    def normalize_transmission(self, transmission: str | None) -> str | None:
        """Normalize transmission using taxonomy mapping."""
        if not transmission:
            return None
        lower = transmission.strip().lower()
        return self._transmission_map.get(lower, transmission.strip().upper())

    def detect_fuel_type(self, engine: str | None) -> str | None:
        """Detect fuel type from engine description."""
        if not engine:
            return None
        lower = engine.strip().lower()
        for keyword, fuel in self._fuel_map.items():
            if keyword in lower:
                return fuel
        # Heuristics
        if "tsi" in lower or "tfsi" in lower or "mpi" in lower or "gdi" in lower:
            return "PETROL"
        if "tdi" in lower or "cdi" in lower or "crdi" in lower or "hdi" in lower:
            return "DIESEL"
        return None

    def _compute_quality_score(self, row: Any) -> float:
        """Compute data quality score (0.0-1.0) for a record."""
        import pandas as pd

        score = 0.0
        if pd.notna(row.get("mileage_km")):
            score += 0.3
        if pd.notna(row.get("year")):
            score += 0.2
        if pd.notna(row.get("engine_type")):
            score += 0.15
        if pd.notna(row.get("transmission")):
            score += 0.15
        confidence = row.get("confidence", 0)
        if pd.notna(confidence) and confidence > 0.8:
            score += 0.1
        if pd.notna(row.get("repair_cost_rub")):
            score += 0.1
        return round(score, 2)
