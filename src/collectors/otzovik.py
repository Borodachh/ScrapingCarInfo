"""Otzovik.com car reviews collector using aiohttp + BeautifulSoup."""

from __future__ import annotations

import asyncio
from datetime import datetime

import aiohttp
import structlog
from bs4 import BeautifulSoup

from src.collectors.base import BaseCollector, CollectorError
from src.storage.schemas import RawRecord

logger = structlog.get_logger()

OTZOVIK_BASE_URL = "https://otzovik.com"
CATALOG_URL = f"{OTZOVIK_BASE_URL}/reviews/avtomobili/"


class OtzovikCollector(BaseCollector):
    """Collector for car reviews from otzovik.com.

    Uses aiohttp + BeautifulSoup with limited concurrency.
    """

    def get_source_name(self) -> str:
        return "otzovik"

    async def collect(self, max_records: int | None = None, incremental: bool = False) -> list[RawRecord]:
        """Collect car reviews from otzovik.com.

        Args:
            max_records: Stop after collecting this many records.
            incremental: Resume from last checkpoint.

        Returns:
            List of RawRecord objects.
        """
        concurrent = int(self.config.get("concurrent_requests", 3))  # type: ignore[arg-type]
        semaphore = asyncio.Semaphore(concurrent)

        records: list[RawRecord] = []

        async with aiohttp.ClientSession() as session:
            brand_urls = await self._get_brand_urls(session, semaphore)
            self.logger.info("brands_found", count=len(brand_urls))

            for brand_url in brand_urls:
                if max_records and len(records) >= max_records:
                    break

                model_urls = await self._get_model_urls(session, semaphore, brand_url)

                for model_url in model_urls:
                    if max_records and len(records) >= max_records:
                        break

                    page = 1
                    while True:
                        page_url = f"{model_url}?page={page}" if page > 1 else model_url
                        review_urls = await self._get_review_urls(session, semaphore, page_url)

                        if not review_urls:
                            break

                        for review_url in review_urls:
                            if max_records and len(records) >= max_records:
                                break

                            record = await self._parse_review(session, semaphore, review_url)
                            if record:
                                records.append(record)

                        page += 1

                # Save batch periodically
                if records and len(records) % 200 == 0:
                    self.store.save_batch(records, source="otzovik")
                    self.logger.info("progress_saved", count=len(records))
                    records = []

        if records:
            self.store.save_batch(records, source="otzovik")

        return records

    async def _fetch_html(
        self, session: aiohttp.ClientSession, semaphore: asyncio.Semaphore, url: str
    ) -> str | None:
        """Fetch HTML with rate limiting and semaphore."""
        async with semaphore:
            async with self.rate_limiter:
                headers = {"User-Agent": self.user_agent.get_random()}
                try:
                    async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                        if resp.status != 200:
                            self.logger.warning("fetch_error", url=url, status=resp.status)
                            return None
                        return await resp.text()
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    self.logger.warning("fetch_exception", url=url, error=str(e))
                    return None

    async def _get_brand_urls(
        self, session: aiohttp.ClientSession, semaphore: asyncio.Semaphore
    ) -> list[str]:
        """Get list of brand page URLs from catalog."""
        html = await self._fetch_html(session, semaphore, CATALOG_URL)
        if not html:
            return []

        soup = BeautifulSoup(html, "lxml")
        links: list[str] = []
        for a in soup.select("a[href*='/reviews/']"):
            href = a.get("href", "")
            if isinstance(href, str) and "/reviews/" in href and href.count("/") >= 3:
                full_url = href if href.startswith("http") else f"{OTZOVIK_BASE_URL}{href}"
                links.append(full_url)
        return links

    async def _get_model_urls(
        self, session: aiohttp.ClientSession, semaphore: asyncio.Semaphore, brand_url: str
    ) -> list[str]:
        """Get list of model page URLs from a brand page."""
        html = await self._fetch_html(session, semaphore, brand_url)
        if not html:
            return []

        soup = BeautifulSoup(html, "lxml")
        links: list[str] = []
        for a in soup.select("a[href*='/reviews/']"):
            href = a.get("href", "")
            if isinstance(href, str) and href.startswith(brand_url.rstrip("/")):
                full_url = href if href.startswith("http") else f"{OTZOVIK_BASE_URL}{href}"
                if full_url != brand_url:
                    links.append(full_url)
        return links

    async def _get_review_urls(
        self, session: aiohttp.ClientSession, semaphore: asyncio.Semaphore, page_url: str
    ) -> list[str]:
        """Get review URLs from a model reviews listing page."""
        html = await self._fetch_html(session, semaphore, page_url)
        if not html:
            return []

        soup = BeautifulSoup(html, "lxml")
        links: list[str] = []
        for a in soup.select("a.review-title, a[href*='review_']"):
            href = a.get("href", "")
            if isinstance(href, str) and href:
                full_url = href if href.startswith("http") else f"{OTZOVIK_BASE_URL}{href}"
                links.append(full_url)
        return links

    async def _parse_review(
        self, session: aiohttp.ClientSession, semaphore: asyncio.Semaphore, url: str
    ) -> RawRecord | None:
        """Parse a single review page."""
        html = await self._fetch_html(session, semaphore, url)
        if not html:
            return None

        soup = BeautifulSoup(html, "lxml")

        title = ""
        title_tag = soup.select_one("h1")
        if title_tag:
            title = title_tag.get_text(strip=True)

        # Extract review text
        text_parts: list[str] = []
        for selector in [".review-body", ".review-text", "[itemprop='reviewBody']"]:
            el = soup.select_one(selector)
            if el:
                text_parts.append(el.get_text(separator=" ", strip=True))

        # Extract pros/cons
        pros = self._extract_block(soup, "plus")
        cons = self._extract_block(soup, "minus")
        if cons:
            text_parts.append(f"Недостатки: {cons}")
        if pros:
            text_parts.append(f"Достоинства: {pros}")

        text = "\n".join(text_parts)
        if not text:
            return None

        # Extract car info from breadcrumbs/title
        brand, model = self._extract_brand_model(soup, title)

        return RawRecord(
            source="otzovik",
            source_url=url,
            collected_at=datetime.now(),
            car_brand=brand,
            car_model=model,
            title=title,
            text=text,
            category="review",
            extra={
                "pros": pros or "",
                "cons": cons or "",
            },
        )

    def _extract_block(self, soup: BeautifulSoup, block_type: str) -> str | None:
        """Extract pros/cons block from review."""
        for selector in [f".review-{block_type}", f"[class*='{block_type}']"]:
            el = soup.select_one(selector)
            if el:
                text = el.get_text(separator=" ", strip=True)
                if text:
                    return text
        return None

    def _extract_brand_model(self, soup: BeautifulSoup, title: str) -> tuple[str | None, str | None]:
        """Try to extract brand and model from breadcrumbs or title."""
        breadcrumbs = soup.select(".breadcrumb a, .breadcrumbs a")
        texts = [b.get_text(strip=True) for b in breadcrumbs]
        if len(texts) >= 3:
            return texts[-2], texts[-1]
        # Fallback: try to split title
        parts = title.replace(" - ", " ").split()
        if len(parts) >= 2:
            return parts[0], parts[1]
        return None, None
