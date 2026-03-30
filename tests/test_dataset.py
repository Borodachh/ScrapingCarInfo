"""Tests for dataset builder, deduplication, and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.dataset.builder import DatasetBuilder
from src.dataset.deduplication import deduplicate, exact_dedup, fuzzy_dedup
from src.dataset.validation import (
    ValidationResult,
    validate_dataset,
    validate_record,
)


class TestDatasetBuilder:
    def setup_method(self) -> None:
        self.builder = DatasetBuilder()

    def test_normalize_brand_russian(self) -> None:
        assert self.builder.normalize_brand("хендай") == "Hyundai"
        assert self.builder.normalize_brand("тойота") == "Toyota"
        assert self.builder.normalize_brand("бмв") == "BMW"
        assert self.builder.normalize_brand("ваз") == "Lada"

    def test_normalize_brand_english(self) -> None:
        assert self.builder.normalize_brand("BMW") == "BMW"
        assert self.builder.normalize_brand("Toyota") == "Toyota"

    def test_normalize_brand_none(self) -> None:
        assert self.builder.normalize_brand(None) is None
        assert self.builder.normalize_brand("") is None

    def test_normalize_transmission(self) -> None:
        assert self.builder.normalize_transmission("механика") == "MT"
        assert self.builder.normalize_transmission("автомат") == "AT"
        assert self.builder.normalize_transmission("вариатор") == "CVT"
        assert self.builder.normalize_transmission("дсг") == "DSG"

    def test_normalize_transmission_none(self) -> None:
        assert self.builder.normalize_transmission(None) is None

    def test_detect_fuel_petrol(self) -> None:
        assert self.builder.detect_fuel_type("2.0 TSI") == "PETROL"
        assert self.builder.detect_fuel_type("1.6 MPI") == "PETROL"
        assert self.builder.detect_fuel_type("бензиновый 1.4") == "PETROL"

    def test_detect_fuel_diesel(self) -> None:
        assert self.builder.detect_fuel_type("2.0 TDI") == "DIESEL"
        assert self.builder.detect_fuel_type("дизель 1.5") == "DIESEL"

    def test_detect_fuel_hybrid(self) -> None:
        assert self.builder.detect_fuel_type("гибрид") == "HYBRID"

    def test_detect_fuel_none(self) -> None:
        assert self.builder.detect_fuel_type(None) is None
        assert self.builder.detect_fuel_type("unknown engine") is None

    def test_compute_quality_score_full(self) -> None:
        row = pd.Series({
            "mileage_km": 50000,
            "year": 2022,
            "engine_type": "2.0 TSI",
            "transmission": "AT",
            "confidence": 0.9,
            "repair_cost_rub": 30000,
        })
        score = self.builder._compute_quality_score(row)
        assert score == 1.0

    def test_compute_quality_score_empty(self) -> None:
        row = pd.Series({
            "mileage_km": None,
            "year": None,
            "engine_type": None,
            "transmission": None,
            "confidence": 0.3,
            "repair_cost_rub": None,
        })
        score = self.builder._compute_quality_score(row)
        assert score == 0.0


class TestDeduplication:
    def test_exact_dedup_removes_duplicates(self) -> None:
        df = pd.DataFrame({
            "source": ["a", "a", "b"],
            "source_url": ["http://1", "http://1", "http://2"],
            "text": ["foo", "foo", "bar"],
        })
        result = exact_dedup(df)
        assert len(result) == 2

    def test_exact_dedup_no_duplicates(self) -> None:
        df = pd.DataFrame({
            "source": ["a", "b"],
            "source_url": ["http://1", "http://2"],
        })
        result = exact_dedup(df)
        assert len(result) == 2

    def test_fuzzy_dedup_close_mileage(self) -> None:
        df = pd.DataFrame({
            "brand": ["Toyota", "Toyota"],
            "model": ["Camry", "Camry"],
            "year": [2022, 2022],
            "component": ["ENGINE", "ENGINE"],
            "failure_type": ["BREAKAGE", "BREAKAGE"],
            "mileage_km": [50000, 52000],
        })
        result = fuzzy_dedup(df, mileage_tolerance=5000)
        assert len(result) == 1

    def test_fuzzy_dedup_far_mileage_kept(self) -> None:
        df = pd.DataFrame({
            "brand": ["Toyota", "Toyota"],
            "model": ["Camry", "Camry"],
            "year": [2022, 2022],
            "component": ["ENGINE", "ENGINE"],
            "failure_type": ["BREAKAGE", "BREAKAGE"],
            "mileage_km": [50000, 80000],
        })
        result = fuzzy_dedup(df, mileage_tolerance=5000)
        assert len(result) == 2

    def test_deduplicate_full_pipeline(self) -> None:
        df = pd.DataFrame({
            "source": ["a", "a", "b"],
            "source_url": ["http://1", "http://1", "http://2"],
            "brand": ["Toyota", "Toyota", "Kia"],
            "model": ["Camry", "Camry", "Rio"],
            "year": [2022, 2022, 2023],
            "component": ["ENGINE", "ENGINE", "BRAKES"],
            "failure_type": ["BREAKAGE", "BREAKAGE", "WEAR"],
            "mileage_km": [50000, 50000, 30000],
        })
        result = deduplicate(df)
        assert len(result) == 2


class TestValidation:
    def test_valid_record(self) -> None:
        row = pd.Series({
            "year": 2022,
            "mileage_km": 50000,
            "car_age_months": 36,
            "component": "ENGINE",
            "failure_type": "BREAKAGE",
            "severity": "HIGH",
        })
        result = validate_record(row)
        assert result.is_valid
        assert len(result.errors) == 0

    def test_invalid_year(self) -> None:
        row = pd.Series({"year": 1950})
        result = validate_record(row)
        assert not result.is_valid

    def test_invalid_mileage(self) -> None:
        row = pd.Series({"mileage_km": 2_000_000})
        result = validate_record(row)
        assert not result.is_valid

    def test_implausible_km_per_month(self) -> None:
        row = pd.Series({
            "mileage_km": 500000,
            "car_age_months": 12,
        })
        result = validate_record(row)
        assert not result.is_valid
        assert any("km/month" in e for e in result.errors)

    def test_unknown_component(self) -> None:
        row = pd.Series({"component": "SPACESHIP"})
        result = validate_record(row)
        assert not result.is_valid

    def test_unknown_failure_type(self) -> None:
        row = pd.Series({"failure_type": "EXPLOSION"})
        result = validate_record(row)
        assert not result.is_valid

    def test_validate_dataset_filters(self) -> None:
        df = pd.DataFrame({
            "year": [2022, 1900, 2023],
            "mileage_km": [50000, 50000, 30000],
            "component": ["ENGINE", "ENGINE", "BRAKES"],
            "failure_type": ["BREAKAGE", "BREAKAGE", "WEAR"],
            "severity": ["HIGH", "HIGH", "LOW"],
        })
        result = validate_dataset(df)
        assert len(result) == 2

    def test_all_records_valid(self) -> None:
        df = pd.DataFrame({
            "year": [2022, 2023],
            "mileage_km": [50000, 30000],
            "component": ["ENGINE", "BRAKES"],
            "failure_type": ["BREAKAGE", "WEAR"],
            "severity": ["HIGH", "LOW"],
        })
        result = validate_dataset(df)
        assert len(result) == 2
