"""Drom.ru owner reviews spider."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import scrapy
from scrapy.http import Response


class DromSpider(scrapy.Spider):  # type: ignore[misc]
    """Spider for collecting car owner reviews from drom.ru.

    Strategy:
    1. Start from the reviews catalog.
    2. For each brand -> list of models.
    3. For each model -> paginate through reviews.
    4. Extract structured review blocks: pros, cons, overall impression.
    """

    name = "drom"
    allowed_domains = ["www.drom.ru"]
    custom_settings = {
        "DOWNLOAD_DELAY": 3.0,
        "CONCURRENT_REQUESTS_PER_DOMAIN": 1,
    }

    def __init__(self, max_pages: int | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_pages = int(max_pages) if max_pages else None
        self.pages_crawled = 0

    def start_requests(self) -> Any:
        """Start from the reviews catalog page."""
        yield scrapy.Request("https://www.drom.ru/reviews/", callback=self.parse_catalog)

    def parse_catalog(self, response: Response) -> Any:
        """Parse catalog to get brand links."""
        brand_links = response.css("a.b-link-list__link::attr(href)").getall()
        if not brand_links:
            brand_links = response.css(".b-reviews-brands a::attr(href)").getall()

        for link in brand_links:
            if "/reviews/" in link:
                yield response.follow(link, callback=self.parse_brand)

    def parse_brand(self, response: Response) -> Any:
        """Parse brand page to get model links."""
        model_links = response.css("a.b-link-list__link::attr(href)").getall()
        if not model_links:
            model_links = response.css(".b-review-models a::attr(href)").getall()

        for link in model_links:
            if "/reviews/" in link:
                yield response.follow(link, callback=self.parse_model_reviews)

    def parse_model_reviews(self, response: Response) -> Any:
        """Parse reviews list and paginate."""
        if self.max_pages and self.pages_crawled >= self.max_pages:
            return

        self.pages_crawled += 1

        review_links = response.css("a.b-fix-wordwrap::attr(href)").getall()
        if not review_links:
            review_links = response.css(".b-review-list a.b-link::attr(href)").getall()

        for link in review_links:
            if "/reviews/" in link and link.count("/") >= 4:
                yield response.follow(link, callback=self.parse_review)

        next_page = response.css("a.b-pagination__item_next::attr(href)").get()
        if not next_page:
            next_page = response.css("a[rel='next']::attr(href)").get()

        if next_page:
            yield response.follow(next_page, callback=self.parse_model_reviews)

    def parse_review(self, response: Response) -> Any:
        """Parse a single review page."""
        # Extract car info from header/breadcrumbs
        car_info = self._extract_car_info(response)

        # Extract review sections
        pros = self._extract_section(response, "plus")
        cons = self._extract_section(response, "minus")
        general = self._extract_section(response, "general")

        # Main text: combine cons (primary failure source) + general
        text_parts = []
        if cons:
            text_parts.append(f"Недостатки: {cons}")
        if pros:
            text_parts.append(f"Достоинства: {pros}")
        if general:
            text_parts.append(f"Общее: {general}")

        text = "\n".join(text_parts)
        if not text:
            # Fallback: try full review body
            body_parts = response.css(".b-review-main ::text").getall()
            text = " ".join(t.strip() for t in body_parts if t.strip())

        if not text:
            return

        title = response.css("h1::text").get(default="").strip()

        yield {
            "source": "drom",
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
            "category": "review",
            "tags": [],
            "extra": {
                "pros": pros or "",
                "cons": cons or "",
            },
        }

    def _extract_car_info(self, response: Response) -> dict[str, Any]:
        """Extract car info from the review page."""
        info: dict[str, Any] = {}

        breadcrumbs = response.css(".b-breadcrumbs a::text, .breadcrumbs a::text").getall()
        if len(breadcrumbs) >= 3:
            info["brand"] = breadcrumbs[-3].strip()
            info["model"] = breadcrumbs[-2].strip()

        # Extract from structured params table
        params = response.css(".b-review-params tr, .b-car-params tr")
        for param in params:
            label = param.css("th::text, td:first-child::text").get(default="").strip().lower()
            value = param.css("td:last-child::text, td:nth-child(2)::text").get(default="").strip()
            if "год" in label:
                try:
                    info["year"] = int("".join(c for c in value if c.isdigit())[:4])
                except ValueError:
                    pass
            elif "двигатель" in label or "мотор" in label:
                info["engine"] = value
            elif "коробка" in label or "кпп" in label:
                info["transmission"] = value
            elif "пробег" in label:
                mileage_str = "".join(c for c in value if c.isdigit())
                if mileage_str:
                    info["mileage_km"] = int(mileage_str)

        return info

    def _extract_section(self, response: Response, section_type: str) -> str | None:
        """Extract a review section (plus/minus/general)."""
        selectors = [
            f".b-review-{section_type} ::text",
            f".review-{section_type} ::text",
            f"[class*='{section_type}'] ::text",
        ]
        for sel in selectors:
            parts = response.css(sel).getall()
            if parts:
                text = " ".join(t.strip() for t in parts if t.strip())
                if text:
                    return text
        return None
