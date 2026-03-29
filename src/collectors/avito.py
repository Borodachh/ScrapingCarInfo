"""Avito.ru car listings collector using Playwright."""

from __future__ import annotations

import asyncio
import random
from datetime import datetime
from typing import Any

import structlog

from src.collectors.base import BaseCollector, CollectorError
from src.storage.schemas import RawRecord

logger = structlog.get_logger()

AVITO_BASE_URL = "https://www.avito.ru"
SEARCH_URL = f"{AVITO_BASE_URL}/rossiya/avtomobili"


class AvitoCollector(BaseCollector):
    """Collector for car listings from avito.ru via Playwright.

    Uses headless Chromium with anti-bot measures:
    - Proxy rotation (required)
    - Random delays (3-7 sec between pages)
    - Scroll simulation
    - User-Agent rotation

    Note: Avito has anti-bot protection. Proxy is strongly recommended.
    """

    def get_source_name(self) -> str:
        return "avito"

    async def collect(self, max_records: int | None = None, incremental: bool = False) -> list[RawRecord]:
        """Collect car listings from avito.ru.

        Args:
            max_records: Stop after collecting this many records.
            incremental: Resume from last checkpoint.

        Returns:
            List of RawRecord objects.
        """
        try:
            from playwright.async_api import async_playwright
        except ImportError as e:
            raise CollectorError("Playwright not installed. Run: uv sync --extra playwright") from e

        delay_range = self.config.get("random_delay", [3, 7])
        min_delay = float(delay_range[0])  # type: ignore[index]
        max_delay = float(delay_range[1])  # type: ignore[index]

        records: list[RawRecord] = []

        async with async_playwright() as pw:
            proxy_conf = self._get_proxy_config()
            browser = await pw.chromium.launch(
                headless=True,
                proxy=proxy_conf,
            )

            context = await browser.new_context(
                user_agent=self.user_agent.get_random(),
                viewport={"width": 1920, "height": 1080},
                locale="ru-RU",
            )
            page = await context.new_page()

            try:
                page_num = 1
                while True:
                    url = f"{SEARCH_URL}?p={page_num}" if page_num > 1 else SEARCH_URL
                    self.logger.info("fetching_page", url=url, page=page_num)

                    await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                    await self._random_scroll(page)
                    await asyncio.sleep(random.uniform(min_delay, max_delay))

                    listing_urls = await self._extract_listing_urls(page)
                    if not listing_urls:
                        self.logger.info("no_more_listings", page=page_num)
                        break

                    for listing_url in listing_urls:
                        if max_records and len(records) >= max_records:
                            break

                        record = await self._parse_listing(page, listing_url, min_delay, max_delay)
                        if record:
                            records.append(record)

                    if max_records and len(records) >= max_records:
                        break

                    # Save periodically
                    if records and len(records) % 100 == 0:
                        self.store.save_batch(records, source="avito")
                        self.logger.info("progress_saved", count=len(records))
                        records = []

                    page_num += 1

            finally:
                await browser.close()

        if records:
            self.store.save_batch(records, source="avito")

        return records

    def _get_proxy_config(self) -> dict[str, str] | None:
        """Get Playwright proxy config from proxy manager."""
        if not self.proxy_manager:
            return None
        proxy = self.proxy_manager.get_next()
        if not proxy:
            return None
        return {"server": proxy.url}

    async def _random_scroll(self, page: Any) -> None:
        """Simulate human-like scrolling."""
        for _ in range(random.randint(2, 5)):
            await page.mouse.wheel(0, random.randint(200, 600))
            await asyncio.sleep(random.uniform(0.3, 1.0))

    async def _extract_listing_urls(self, page: Any) -> list[str]:
        """Extract listing URLs from search results page."""
        links = await page.eval_on_selector_all(
            "[data-marker='item'] a[itemprop='url'], .iva-item-titleStep-pdebR a",
            "els => els.map(el => el.href)",
        )
        # Deduplicate and filter
        seen: set[str] = set()
        result: list[str] = []
        for link in links:
            if link and link not in seen and "/avtomobili/" in link:
                seen.add(link)
                result.append(link)
        return result

    async def _parse_listing(
        self, page: Any, url: str, min_delay: float, max_delay: float
    ) -> RawRecord | None:
        """Navigate to a listing and extract data."""
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await asyncio.sleep(random.uniform(min_delay, max_delay))

            title = await page.text_content("h1") or ""
            title = title.strip()

            # Extract description
            desc_el = await page.query_selector("[itemprop='description'], .style-item-description-text")
            description = ""
            if desc_el:
                description = (await desc_el.text_content() or "").strip()

            if not description:
                return None

            # Extract car params
            car_info = await self._extract_car_params(page)

            return RawRecord(
                source="avito",
                source_url=url,
                collected_at=datetime.now(),
                car_brand=car_info.get("brand"),
                car_model=car_info.get("model"),
                car_year=car_info.get("year"),
                car_engine=car_info.get("engine"),
                car_transmission=car_info.get("transmission"),
                mileage_km=car_info.get("mileage_km"),
                title=title,
                text=description,
                category="listing",
                extra={
                    "price": str(car_info.get("price", "")),
                },
            )

        except Exception as e:
            self.logger.warning("listing_parse_error", url=url, error=str(e))
            return None

    async def _extract_car_params(self, page: Any) -> dict[str, Any]:
        """Extract car parameters from the listing page."""
        info: dict[str, Any] = {}

        params = await page.query_selector_all(
            ".params-paramsList__item, li.params-list__item, [class*='param']"
        )
        for param in params:
            text = (await param.text_content() or "").strip().lower()
            if "год" in text:
                digits = "".join(c for c in text if c.isdigit())[:4]
                if digits:
                    info["year"] = int(digits)
            elif "пробег" in text:
                digits = "".join(c for c in text if c.isdigit())
                if digits:
                    info["mileage_km"] = int(digits)
            elif "двигатель" in text:
                info["engine"] = text.split(":")[-1].strip() if ":" in text else text
            elif "коробка" in text or "кпп" in text:
                info["transmission"] = text.split(":")[-1].strip() if ":" in text else text

        # Try to extract brand/model from breadcrumbs
        breadcrumbs = await page.eval_on_selector_all(
            ".breadcrumbs-link, .breadcrumbs a",
            "els => els.map(el => el.textContent.trim())",
        )
        if len(breadcrumbs) >= 4:
            info["brand"] = breadcrumbs[-2]
            info["model"] = breadcrumbs[-1]

        # Price
        price_el = await page.query_selector("[itemprop='price'], .style-item-price-text-_w_rJ")
        if price_el:
            price_text = (await price_el.text_content() or "").strip()
            price_digits = "".join(c for c in price_text if c.isdigit())
            if price_digits:
                info["price"] = int(price_digits)

        return info
