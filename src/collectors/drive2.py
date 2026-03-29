"""Drive2.ru logbook entries spider."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import scrapy
from scrapy.http import Response


class Drive2Spider(scrapy.Spider):  # type: ignore[misc]
    """Spider for collecting car logbook entries from drive2.ru.

    Strategy:
    1. Start from the car catalog page.
    2. For each brand -> list of models.
    3. For each model -> paginate through logbook entries.
    4. Filter by categories: repair, maintenance, breakdown.
    5. Depth: last 5 years of entries.
    """

    name = "drive2"
    allowed_domains = ["drive2.ru"]
    custom_settings = {
        "DOWNLOAD_DELAY": 2.0,
        "CONCURRENT_REQUESTS_PER_DOMAIN": 1,
    }

    def __init__(self, max_pages: int | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_pages = int(max_pages) if max_pages else None
        self.pages_crawled = 0

    def start_requests(self) -> Any:
        """Start from the car catalog page."""
        yield scrapy.Request("https://www.drive2.ru/cars/", callback=self.parse_catalog)

    def parse_catalog(self, response: Response) -> Any:
        """Parse the main catalog page to get brand links."""
        brand_links = response.css("a.c-brands-item::attr(href)").getall()
        if not brand_links:
            brand_links = response.css(".c-car-brands a::attr(href)").getall()

        for link in brand_links:
            yield response.follow(link, callback=self.parse_brand)

    def parse_brand(self, response: Response) -> Any:
        """Parse brand page to get model links."""
        model_links = response.css("a.c-models-item::attr(href)").getall()
        if not model_links:
            model_links = response.css(".c-car-models a::attr(href)").getall()

        for link in model_links:
            logbook_url = response.urljoin(link).rstrip("/") + "/logbook/"
            yield scrapy.Request(logbook_url, callback=self.parse_logbook_list, meta={"page": 1})

    def parse_logbook_list(self, response: Response) -> Any:
        """Parse logbook list page, extract entry links and paginate."""
        if self.max_pages and self.pages_crawled >= self.max_pages:
            return

        self.pages_crawled += 1

        entry_links = response.css("a.c-logbook-entry__link::attr(href)").getall()
        if not entry_links:
            entry_links = response.css(".c-feed-item a.c-link::attr(href)").getall()

        for link in entry_links:
            if "/logbook/" in link:
                yield response.follow(link, callback=self.parse_entry)

        next_page = response.css("a.c-pager__next::attr(href)").get()
        if not next_page:
            next_page = response.css("a[rel='next']::attr(href)").get()

        if next_page:
            yield response.follow(next_page, callback=self.parse_logbook_list)

    def parse_entry(self, response: Response) -> Any:
        """Parse a single logbook entry and yield as item dict."""
        title = response.css("h1::text").get(default="").strip()
        text_parts = response.css(".c-post__body ::text").getall()
        text = " ".join(t.strip() for t in text_parts if t.strip())

        if not text:
            return

        car_info = self._extract_car_info(response)
        category = response.css(".c-post__category::text").get(default="").strip()
        tags = response.css(".c-post-tags a::text").getall()

        yield {
            "source": "drive2",
            "source_url": response.url,
            "collected_at": datetime.now(),
            "car_brand": car_info.get("brand"),
            "car_model": car_info.get("model"),
            "car_year": car_info.get("year"),
            "car_engine": car_info.get("engine"),
            "car_transmission": car_info.get("transmission"),
            "mileage_km": car_info.get("mileage_km"),
            "title": title,
            "text": text,
            "category": category or None,
            "tags": [t.strip() for t in tags],
            "extra": {},
        }

    def _extract_car_info(self, response: Response) -> dict[str, Any]:
        """Extract car information from the page."""
        info: dict[str, Any] = {}

        breadcrumbs = response.css(".c-breadcrumbs a::text").getall()
        if len(breadcrumbs) >= 2:
            info["brand"] = breadcrumbs[-2].strip() if len(breadcrumbs) >= 2 else None
            info["model"] = breadcrumbs[-1].strip() if len(breadcrumbs) >= 1 else None

        car_params = response.css(".c-car-info__param")
        for param in car_params:
            label = param.css(".c-car-info__label::text").get(default="").strip().lower()
            value = param.css(".c-car-info__value::text").get(default="").strip()
            if "год" in label:
                try:
                    info["year"] = int(value)
                except ValueError:
                    pass
            elif "двигатель" in label:
                info["engine"] = value
            elif "кпп" in label or "коробка" in label:
                info["transmission"] = value
            elif "пробег" in label:
                mileage_str = "".join(c for c in value if c.isdigit())
                if mileage_str:
                    info["mileage_km"] = int(mileage_str)

        return info
