"""Pydantic schemas for data validation."""

from datetime import datetime

from pydantic import BaseModel, Field


class RawRecord(BaseModel):
    """Raw record from any data source."""

    source: str
    source_url: str
    collected_at: datetime
    car_brand: str | None = None
    car_model: str | None = None
    car_year: int | None = None
    car_engine: str | None = None
    car_transmission: str | None = None
    mileage_km: int | None = None
    ownership_months: int | None = None
    title: str | None = None
    text: str
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    extra: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ProcessedRecord(BaseModel):
    """Record after NLP processing."""

    raw_id: str
    source: str
    car_brand: str | None = None
    car_model: str | None = None
    car_year: int | None = None
    car_engine: str | None = None
    car_transmission: str | None = None
    mileage_km: int | None = None
    ownership_months: int | None = None
    component: str
    sub_component: str | None = None
    failure_type: str
    severity: str
    is_warranty: bool | None = None
    repair_cost_rub: float | None = None
    confidence: float
    text_language: str
    processed_at: datetime


class CheckpointData(BaseModel):
    """Collector checkpoint for incremental collection."""

    last_collected_at: datetime
    last_page: int = 0
    last_url: str = ""
    total_records: int = 0
