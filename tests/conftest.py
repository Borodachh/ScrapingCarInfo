"""Shared test fixtures."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from src.storage.raw_store import RawStore
from src.storage.schemas import RawRecord


@pytest.fixture
def sample_record() -> RawRecord:
    """A sample RawRecord for testing."""
    return RawRecord(
        source="test",
        source_url="http://example.com/review/1",
        collected_at=datetime(2026, 3, 29, 12, 0, 0),
        car_brand="Hyundai",
        car_model="Solaris",
        car_year=2021,
        car_engine="1.6 MPI",
        car_transmission="AT",
        mileage_km=45000,
        text="Замена турбины на пробеге 85 тыс км, обошлось в 45000 руб. Ремонт по гарантии.",
        category="repair",
        tags=["ремонт", "турбина"],
        extra={"rating": "3"},
    )


@pytest.fixture
def sample_records() -> list[RawRecord]:
    """Multiple sample records for batch testing."""
    return [
        RawRecord(
            source="test",
            source_url=f"http://example.com/review/{i}",
            collected_at=datetime(2026, 3, 29, 12, 0, i),
            car_brand="Toyota",
            car_model="Camry",
            car_year=2020,
            text=text,
        )
        for i, text in enumerate(
            [
                "Замена турбины на пробеге 85 тыс км, обошлось в 45000 руб.",
                "Стук в подвеске на 30000 км, заменили стойки стабилизатора по гарантии.",
                "Течь антифриза из радиатора, замена за 12000 руб на 60 тысяч пробега.",
                "Проблема с АКПП — дёргается при переключении на 2 передачу.",
                "Too short",  # should be filtered by TextCleaner
            ]
        )
    ]


@pytest.fixture
def tmp_store(tmp_path: Path) -> RawStore:
    """RawStore backed by a temporary directory."""
    return RawStore(base_path=str(tmp_path / "raw"))


@pytest.fixture
def nhtsa_complaint_json() -> dict[str, object]:
    """Sample NHTSA complaint JSON response item."""
    return {
        "odiNumber": "12345678",
        "make": "TOYOTA",
        "model": "CAMRY",
        "modelYear": 2022,
        "summary": "Engine stalls at low speed. Vehicle loses power steering and braking.",
        "components": "ENGINE",
        "mileage": 15000,
        "dateOfIncident": "2024-01-15",
        "dateComplaintFiled": "2024-02-01",
        "numberOfDeaths": 0,
        "numberOfInjuries": 0,
    }
