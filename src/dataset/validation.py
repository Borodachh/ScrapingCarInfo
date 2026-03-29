"""Data validation rules and quality scoring for the final dataset."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import structlog

logger = structlog.get_logger()

VALID_COMPONENTS = {
    "ENGINE", "TRANSMISSION", "SUSPENSION", "BRAKES", "ELECTRICAL",
    "BODY", "INTERIOR", "COOLING", "FUEL_SYSTEM", "EXHAUST",
    "STEERING", "CLIMATE", "WHEELS_TIRES", "OTHER",
}

VALID_FAILURE_TYPES = {
    "WEAR", "BREAKAGE", "LEAK", "ELECTRICAL_FAULT", "CORROSION",
    "MANUFACTURING_DEFECT", "SOFTWARE_BUG", "NOISE", "VIBRATION", "OTHER",
}

VALID_SEVERITY = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

YEAR_MIN = 2000
YEAR_MAX = 2027
MILEAGE_MIN = 0
MILEAGE_MAX = 1_000_000
AGE_MAX_MONTHS = 312  # 26 years
MAX_KM_PER_MONTH = 5000


@dataclass
class ValidationResult:
    """Result of validating a single record."""

    is_valid: bool = True
    errors: list[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.is_valid = False


def validate_record(row: pd.Series) -> ValidationResult:
    """Validate a single dataset record.

    Args:
        row: pandas Series representing one record.

    Returns:
        ValidationResult with errors if any.
    """
    result = ValidationResult()

    # Year range
    year = row.get("year")
    if pd.notna(year):
        if not (YEAR_MIN <= int(year) <= YEAR_MAX):
            result.add_error(f"year {year} out of range [{YEAR_MIN}, {YEAR_MAX}]")

    # Mileage range
    mileage = row.get("mileage_km")
    if pd.notna(mileage):
        if not (MILEAGE_MIN <= int(mileage) <= MILEAGE_MAX):
            result.add_error(f"mileage_km {mileage} out of range")

    # Age range
    age = row.get("car_age_months")
    if pd.notna(age):
        if int(age) < 0 or int(age) > AGE_MAX_MONTHS:
            result.add_error(f"car_age_months {age} out of range [0, {AGE_MAX_MONTHS}]")

    # Mileage vs age plausibility
    if pd.notna(mileage) and pd.notna(age) and age > 0:
        km_per_month = int(mileage) / int(age)
        if km_per_month > MAX_KM_PER_MONTH:
            result.add_error(f"implausible {km_per_month:.0f} km/month")

    # Component must be in valid set
    component = row.get("component")
    if pd.notna(component) and str(component) not in VALID_COMPONENTS:
        result.add_error(f"unknown component: {component}")

    # Failure type
    failure_type = row.get("failure_type")
    if pd.notna(failure_type) and str(failure_type) not in VALID_FAILURE_TYPES:
        result.add_error(f"unknown failure_type: {failure_type}")

    # Severity
    severity = row.get("severity")
    if pd.notna(severity) and str(severity) not in VALID_SEVERITY:
        result.add_error(f"unknown severity: {severity}")

    # Confidence threshold
    confidence = row.get("confidence") or row.get("data_quality_score")
    if pd.notna(confidence) and float(confidence) < 0.0:
        result.add_error(f"negative confidence: {confidence}")

    return result


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate all records in the dataset.

    Adds '_valid' and '_errors' columns. Removes invalid records.

    Args:
        df: Dataset DataFrame.

    Returns:
        DataFrame with only valid records.
    """
    before = len(df)
    valid_mask = []
    all_errors: list[str] = []

    for _, row in df.iterrows():
        result = validate_record(row)
        valid_mask.append(result.is_valid)
        if not result.is_valid:
            all_errors.extend(result.errors)

    df_valid = df[valid_mask].copy()
    after = len(df_valid)

    # Log error summary
    if all_errors:
        from collections import Counter

        error_counts = Counter(e.split(":")[0].strip() for e in all_errors)
        logger.info("validation_errors", counts=dict(error_counts.most_common(10)))

    logger.info("validation_complete", before=before, after=after, removed=before - after)
    return df_valid
