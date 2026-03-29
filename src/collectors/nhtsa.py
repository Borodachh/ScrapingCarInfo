"""NHTSA Complaints API collector."""

from datetime import datetime

import httpx
import structlog

from src.collectors.base import BaseCollector
from src.storage.schemas import CheckpointData, RawRecord

logger = structlog.get_logger()

NHTSA_BASE_URL = "https://api.nhtsa.gov"
MAKES_URL = f"{NHTSA_BASE_URL}/products/vehicle/makes?issueType=c"
MODELS_URL = f"{NHTSA_BASE_URL}/products/vehicle/models/makeId/{{make_id}}?issueType=c"
MODEL_YEARS_URL = f"{NHTSA_BASE_URL}/products/vehicle/modelYears/makeId/{{make_id}}/modelId/{{model_id}}?issueType=c"
COMPLAINTS_URL = (
    f"{NHTSA_BASE_URL}/complaints/complaintsByVehicle"
    "?make={{make}}&model={{model}}&modelYear={{year}}"
)


class NHTSACollector(BaseCollector):
    """Collector for NHTSA vehicle complaints via REST API.

    Iterates: makes -> models -> years -> complaints.
    Filters by year_range from config (default 2015-2025).
    """

    def get_source_name(self) -> str:
        return "nhtsa"

    async def collect(self, max_records: int | None = None, incremental: bool = False) -> list[RawRecord]:
        """Collect complaints from NHTSA API.

        Args:
            max_records: Stop after collecting this many records.
            incremental: Resume from last checkpoint.

        Returns:
            List of RawRecord objects.
        """
        year_range = self.config.get("year_range", [2015, 2025])
        min_year, max_year = int(year_range[0]), int(year_range[1])  # type: ignore[index]

        checkpoint = self.store.load_checkpoint("nhtsa") if incremental else None
        skip_until = checkpoint.last_url if checkpoint else None
        found_checkpoint = skip_until is None

        records: list[RawRecord] = []
        total_collected = checkpoint.total_records if checkpoint else 0

        async with httpx.AsyncClient(timeout=30.0) as client:
            makes = await self._get_makes(client)
            self.logger.info("makes_loaded", count=len(makes))

            for make_info in makes:
                make_id = make_info["makeId"]
                make_name = make_info["make"]

                models = await self._get_models(client, make_id)

                for model_info in models:
                    model_id = model_info["modelId"]
                    model_name = model_info["model"]

                    years = await self._get_years(client, make_id, model_id)

                    for year_info in years:
                        year = int(year_info["modelYear"])
                        if year < min_year or year > max_year:
                            continue

                        combo_key = f"{make_name}/{model_name}/{year}"

                        if not found_checkpoint:
                            if combo_key == skip_until:
                                found_checkpoint = True
                            continue

                        complaints = await self._get_complaints(client, make_name, model_name, year)

                        for complaint in complaints:
                            record = self._parse_complaint(complaint, make_name, model_name, year)
                            records.append(record)
                            total_collected += 1

                            if max_records and len(records) >= max_records:
                                self._save_progress(records, total_collected, combo_key)
                                return records

                        if records and len(records) % 500 == 0:
                            self._save_progress(records, total_collected, combo_key)
                            records = []

            if records:
                self._save_progress(records, total_collected, "")

        return records

    async def _get_makes(self, client: httpx.AsyncClient) -> list[dict[str, object]]:
        resp = await self._request(client, "GET", MAKES_URL)
        data = resp.json()
        return data.get("results", [])  # type: ignore[no-any-return]

    async def _get_models(self, client: httpx.AsyncClient, make_id: int) -> list[dict[str, object]]:
        url = MODELS_URL.format(make_id=make_id)
        resp = await self._request(client, "GET", url)
        data = resp.json()
        return data.get("results", [])  # type: ignore[no-any-return]

    async def _get_years(self, client: httpx.AsyncClient, make_id: int, model_id: int) -> list[dict[str, object]]:
        url = MODEL_YEARS_URL.format(make_id=make_id, model_id=model_id)
        resp = await self._request(client, "GET", url)
        data = resp.json()
        return data.get("results", [])  # type: ignore[no-any-return]

    async def _get_complaints(
        self, client: httpx.AsyncClient, make: str, model: str, year: int
    ) -> list[dict[str, object]]:
        url = COMPLAINTS_URL.format(make=make, model=model, year=year)
        resp = await self._request(client, "GET", url)
        data = resp.json()
        return data.get("results", [])  # type: ignore[no-any-return]

    def _parse_complaint(self, complaint: dict[str, object], make: str, model: str, year: int) -> RawRecord:
        odi_number = str(complaint.get("odiNumber", ""))
        summary = str(complaint.get("summary", ""))
        components = str(complaint.get("components", ""))
        mileage = complaint.get("mileage")
        date_complaint = complaint.get("dateComplaintFiled", "")

        return RawRecord(
            source="nhtsa",
            source_url=f"https://www.nhtsa.gov/vehicle/{year}/{make}/{model}/complaints#{odi_number}",
            collected_at=datetime.now(),
            car_brand=make,
            car_model=model,
            car_year=year,
            mileage_km=int(float(str(mileage)) * 1.60934) if mileage else None,
            text=summary,
            category=components,
            extra={
                "odi_number": odi_number,
                "date_complaint_filed": str(date_complaint),
                "num_deaths": str(complaint.get("numberOfDeaths", 0)),
                "num_injuries": str(complaint.get("numberOfInjuries", 0)),
            },
        )

    def _save_progress(self, records: list[RawRecord], total: int, last_key: str) -> None:
        self.store.save_batch(records, source="nhtsa")
        self.store.save_checkpoint(
            "nhtsa",
            CheckpointData(
                last_collected_at=datetime.now(),
                total_records=total,
                last_url=last_key,
            ),
        )
        self.logger.info("progress_saved", total_records=total, last_key=last_key)
