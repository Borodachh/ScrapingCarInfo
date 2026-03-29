"""Abstract base collector with shared infrastructure."""

from abc import ABC, abstractmethod

import httpx
import structlog

from src.storage.raw_store import RawStore
from src.storage.schemas import RawRecord
from src.utils.proxy_manager import ProxyManager
from src.utils.rate_limiter import RateLimiter
from src.utils.user_agent import UserAgentRotator

MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0


class CollectorError(Exception):
    """Base exception for collector errors."""


class BaseCollector(ABC):
    """Abstract base class for all async collectors (non-Scrapy).

    Provides shared infrastructure: rate limiting, proxy rotation,
    User-Agent rotation, HTTP client with retries, and raw data storage.

    Args:
        config: Source-specific configuration dict from sources.yaml.
        rate_limiter: Rate limiter instance.
        proxy_manager: Optional proxy manager for proxy rotation.
        user_agent: Optional User-Agent rotator.
        store: Optional RawStore instance (created if not provided).
    """

    def __init__(
        self,
        config: dict[str, object],
        rate_limiter: RateLimiter,
        proxy_manager: ProxyManager | None = None,
        user_agent: UserAgentRotator | None = None,
        store: RawStore | None = None,
    ) -> None:
        self.config = config
        self.rate_limiter = rate_limiter
        self.proxy_manager = proxy_manager
        self.user_agent = user_agent or UserAgentRotator()
        self.store = store or RawStore()
        self.logger = structlog.get_logger(collector=self.get_source_name())

    @abstractmethod
    async def collect(self, max_records: int | None = None, incremental: bool = False) -> list[RawRecord]:
        """Collect records from the source.

        Args:
            max_records: Maximum number of records to collect. None for unlimited.
            incremental: If True, resume from last checkpoint.

        Returns:
            List of collected raw records.
        """
        ...

    @abstractmethod
    def get_source_name(self) -> str:
        """Return the source identifier string (e.g. 'nhtsa', 'otzovik')."""
        ...

    async def _request(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        **kwargs: object,
    ) -> httpx.Response:
        """Make an HTTP request with rate limiting, proxy rotation, UA rotation, and retries.

        Args:
            client: httpx.AsyncClient instance.
            method: HTTP method (GET, POST, etc.).
            url: Request URL.
            **kwargs: Additional arguments passed to client.request().

        Returns:
            httpx.Response object.

        Raises:
            CollectorError: If all retries are exhausted.
        """
        last_error: Exception | None = None

        for attempt in range(MAX_RETRIES):
            async with self.rate_limiter:
                headers = dict(kwargs.pop("headers", {}) or {})  # type: ignore[arg-type]
                headers["User-Agent"] = self.user_agent.get_random()

                proxy = self.proxy_manager.get_next() if self.proxy_manager else None

                try:
                    request_kwargs: dict[str, object] = {**kwargs, "headers": headers}
                    if proxy:
                        request_kwargs["extensions"] = {"proxy": proxy.url}

                    resp = await client.request(method, url, **request_kwargs)  # type: ignore[arg-type]

                    if resp.status_code == 429:
                        wait = RETRY_BACKOFF_BASE ** (attempt + 1)
                        self.logger.warning("rate_limited", url=url, retry_in=wait)
                        import asyncio

                        await asyncio.sleep(wait)
                        continue

                    resp.raise_for_status()

                    if proxy:
                        self.proxy_manager.mark_success(proxy)  # type: ignore[union-attr]

                    return resp

                except httpx.HTTPStatusError as e:
                    last_error = e
                    if proxy and self.proxy_manager:
                        self.proxy_manager.mark_failed(proxy)
                    if e.response.status_code in (403, 503):
                        wait = RETRY_BACKOFF_BASE ** (attempt + 1)
                        self.logger.warning("http_error_retry", status=e.response.status_code, url=url, retry_in=wait)
                        import asyncio

                        await asyncio.sleep(wait)
                        continue
                    raise CollectorError(f"HTTP {e.response.status_code} for {url}") from e

                except (httpx.RequestError, httpx.TimeoutException) as e:
                    last_error = e
                    if proxy and self.proxy_manager:
                        self.proxy_manager.mark_failed(proxy)
                    wait = RETRY_BACKOFF_BASE ** (attempt + 1)
                    self.logger.warning("request_error_retry", error=str(e), url=url, attempt=attempt + 1)
                    import asyncio

                    await asyncio.sleep(wait)

        raise CollectorError(f"All {MAX_RETRIES} retries exhausted for {url}") from last_error
