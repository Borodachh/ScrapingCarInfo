"""Auto.ru collector using Playwright.

Low priority — auto.ru has aggressive anti-bot protection (captcha, fingerprinting).
May require premium proxies or may not work at all.
"""

from __future__ import annotations

import asyncio
import random
from datetime import datetime
from typing import Any

import structlog

from src.collectors.base import BaseCollector, CollectorError
from src.storage.schemas import RawRecord

logger = structlog.get_logger()

AUTO_RU_REVIEWS_URL = "https://auto.ru/reviews"


class AutoRuCollector(BaseCollector):
    """Collector for car reviews from auto.ru via Playwright.

    WARNING: Auto.ru has aggressive bot protection. This collector
    is best-effort and may require premium proxies to work reliably.
    """

    def get_source_name(self) -> str:
        return "auto_ru"

    async def collect(self, max_records: int | None = None, incremental: bool = False) -> list[RawRecord]:
        """Collect car reviews from auto.ru.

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
                    url = f"{AUTO_RU_REVIEWS_URL}/?page={page_num}" if page_num > 1 else AUTO_RU_REVIEWS_URL
                    self.logger.info("fetching_page", url=url, page=page_num)

                    try:
                        await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                    except Exception as e:
                        self.logger.error("page_load_error", url=url, error=str(e))
                        break

                    await asyncio.sleep(random.uniform(3, 7))

                    # Check for captcha
                    captcha = await page.query_selector(".Captcha, [class*='captcha']")
                    if captcha:
                        self.logger.error("captcha_detected", page=page_num)
                        break

                    review_urls = await self._extract_review_urls(page)
                    if not review_urls:
                        break

                    for review_url in review_urls:
                        if max_records and len(records) >= max_records:
                            break

                        record = await self._parse_review(page, review_url)
                        if record:
                            records.append(record)

                    if max_records and len(records) >= max_records:
                        break

                    if records and len(records) % 50 == 0:
                        self.store.save_batch(records, source="auto_ru")
                        records = []

                    page_num += 1

            finally:
                await browser.close()

        if records:
            self.store.save_batch(records, source="auto_ru")

        return records

    def _get_proxy_config(self) -> dict[str, str] | None:
        if not self.proxy_manager:
            return None
        proxy = self.proxy_manager.get_next()
        if not proxy:
            return None
        return {"server": proxy.url}

    async def _extract_review_urls(self, page: Any) -> list[str]:
        """Extract review URLs from the listing page."""
        links = await page.eval_on_selector_all(
            "a[href*='/reviews/']",
            "els => els.map(el => el.href)",
        )
        seen: set[str] = set()
        result: list[str] = []
        for link in links:
            if link and link not in seen and "/reviews/" in link and link.count("/") >= 5:
                seen.add(link)
                result.append(link)
        return result

    async def _parse_review(self, page: Any, url: str) -> RawRecord | None:
        """Parse a single review page."""
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await asyncio.sleep(random.uniform(2, 5))

            captcha = await page.query_selector(".Captcha, [class*='captcha']")
            if captcha:
                self.logger.warning("captcha_on_review", url=url)
                return None

            title = await page.text_content("h1") or ""
            title = title.strip()

            # Collect text from review body
            text_parts: list[str] = []
            body_selectors = [
                ".ReviewBody",
                "[class*='review-body']",
                "[class*='ReviewText']",
                ".card-review__text",
            ]
            for sel in body_selectors:
                el = await page.query_selector(sel)
                if el:
                    text = (await el.text_content() or "").strip()
                    if text:
                        text_parts.append(text)
                        break

            # Try pros/cons
            for label, sel in [("Достоинства", "[class*='plus'], [class*='Pro']"),
                               ("Недостатки", "[class*='minus'], [class*='Contra']")]:
                el = await page.query_selector(sel)
                if el:
                    text = (await el.text_content() or "").strip()
                    if text:
                        text_parts.append(f"{label}: {text}")

            full_text = "\n".join(text_parts)
            if not full_text:
                return None

            car_info = await self._extract_car_info(page, title)

            return RawRecord(
                source="auto_ru",
                source_url=url,
                collected_at=datetime.now(),
                car_brand=car_info.get("brand"),
                car_model=car_info.get("model"),
                car_year=car_info.get("year"),
                car_engine=car_info.get("engine"),
                car_transmission=car_info.get("transmission"),
                mileage_km=car_info.get("mileage_km"),
                title=title,
                text=full_text,
                category="review",
            )

        except Exception as e:
            self.logger.warning("review_parse_error", url=url, error=str(e))
            return None

    async def _extract_car_info(self, page: Any, title: str) -> dict[str, Any]:
        """Extract car info from the review page."""
        info: dict[str, Any] = {}

        breadcrumbs = await page.eval_on_selector_all(
            ".Breadcrumbs a, [class*='breadcrumb'] a",
            "els => els.map(el => el.textContent.trim())",
        )
        if len(breadcrumbs) >= 3:
            info["brand"] = breadcrumbs[-3]
            info["model"] = breadcrumbs[-2]

        params = await page.query_selector_all("[class*='CardInfo'] li, .card-info__item")
        for param in params:
            text = (await param.text_content() or "").strip().lower()
            if "год" in text:
                digits = "".join(c for c in text if c.isdigit())[:4]
                if digits:
                    info["year"] = int(digits)
            elif "двигатель" in text:
                info["engine"] = text.split(":")[-1].strip() if ":" in text else text
            elif "коробка" in text or "кпп" in text:
                info["transmission"] = text.split(":")[-1].strip() if ":" in text else text
            elif "пробег" in text:
                digits = "".join(c for c in text if c.isdigit())
                if digits:
                    info["mileage_km"] = int(digits)

        return info
