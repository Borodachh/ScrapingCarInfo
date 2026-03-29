"""Tests for collectors — NHTSA API parsing."""

from __future__ import annotations

from src.collectors.nhtsa import NHTSACollector
from src.storage.schemas import RawRecord
from src.utils.rate_limiter import RateLimiter


class TestNHTSACollector:
    def _make_collector(self) -> NHTSACollector:
        config = {"rate_limit_rps": 5, "year_range": [2020, 2025]}
        return NHTSACollector(config=config, rate_limiter=RateLimiter(requests_per_second=100))

    def test_parse_complaint(self, nhtsa_complaint_json: dict[str, object]) -> None:
        """Test complaint JSON to RawRecord conversion."""
        collector = self._make_collector()
        record = collector._parse_complaint(nhtsa_complaint_json, "TOYOTA", "CAMRY", 2022)

        assert isinstance(record, RawRecord)
        assert record.source == "nhtsa"
        assert record.car_brand == "TOYOTA"
        assert record.car_model == "CAMRY"
        assert record.car_year == 2022
        assert "stalls" in record.text.lower()
        assert record.category == "ENGINE"

    def test_parse_complaint_mileage_conversion(self, nhtsa_complaint_json: dict[str, object]) -> None:
        """Test miles to km conversion."""
        collector = self._make_collector()
        record = collector._parse_complaint(nhtsa_complaint_json, "TOYOTA", "CAMRY", 2022)

        # 15000 miles * 1.60934 ≈ 24140 km
        assert record.mileage_km is not None
        assert 24000 <= record.mileage_km <= 24200

    def test_parse_complaint_no_mileage(self, nhtsa_complaint_json: dict[str, object]) -> None:
        """Complaint with no mileage should produce None."""
        collector = self._make_collector()
        nhtsa_complaint_json["mileage"] = None
        record = collector._parse_complaint(nhtsa_complaint_json, "TOYOTA", "CAMRY", 2022)

        assert record.mileage_km is None

    def test_parse_complaint_extra_fields(self, nhtsa_complaint_json: dict[str, object]) -> None:
        """Extra fields should be preserved."""
        collector = self._make_collector()
        record = collector._parse_complaint(nhtsa_complaint_json, "TOYOTA", "CAMRY", 2022)

        assert "odi_number" in record.extra
        assert record.extra["odi_number"] == "12345678"

    def test_source_name(self) -> None:
        """Source name should be 'nhtsa'."""
        collector = self._make_collector()
        assert collector.get_source_name() == "nhtsa"
