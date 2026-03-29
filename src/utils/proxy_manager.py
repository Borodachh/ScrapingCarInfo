"""Proxy rotation manager with health checking."""

import itertools
from datetime import datetime
from pathlib import Path

import httpx
import structlog
from pydantic import BaseModel

logger = structlog.get_logger()

HEALTH_CHECK_URL = "https://httpbin.org/ip"
HEALTH_CHECK_TIMEOUT = 10.0


class Proxy(BaseModel):
    """Single proxy entry."""

    url: str
    protocol: str = "http"
    is_alive: bool = True
    fail_count: int = 0
    last_checked: datetime | None = None


class ProxyManager:
    """Manages a pool of proxies with rotation and health checking.

    Args:
        proxy_file: Path to a file with one proxy URL per line.
        proxy_url: URL to fetch proxy list from.
        max_fails: Max consecutive failures before disabling a proxy.
    """

    def __init__(
        self,
        proxy_file: Path | None = None,
        proxy_url: str | None = None,
        max_fails: int = 3,
    ) -> None:
        self.proxy_file = proxy_file
        self.proxy_url = proxy_url
        self.max_fails = max_fails
        self.proxies: list[Proxy] = []
        self._cycle: itertools.cycle[Proxy] | None = None

    async def load_proxies(self) -> None:
        """Load proxies from file or URL."""
        raw_lines: list[str] = []

        if self.proxy_file and self.proxy_file.exists():
            raw_lines = self.proxy_file.read_text(encoding="utf-8").strip().splitlines()
            logger.info("proxies_loaded_from_file", count=len(raw_lines), file=str(self.proxy_file))

        if self.proxy_url:
            async with httpx.AsyncClient() as client:
                resp = await client.get(self.proxy_url, timeout=15.0)
                resp.raise_for_status()
                url_lines = resp.text.strip().splitlines()
                raw_lines.extend(url_lines)
                logger.info("proxies_loaded_from_url", count=len(url_lines), url=self.proxy_url)

        for line in raw_lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            protocol = "socks5" if "socks5" in line.lower() else "http"
            self.proxies.append(Proxy(url=line, protocol=protocol))

        self._rebuild_cycle()
        logger.info("proxies_total", count=len(self.proxies))

    def _rebuild_cycle(self) -> None:
        alive = [p for p in self.proxies if p.is_alive]
        self._cycle = itertools.cycle(alive) if alive else None

    def get_next(self) -> Proxy | None:
        """Get next alive proxy via round-robin. Returns None if no proxies available."""
        if self._cycle is None:
            return None
        alive_count = sum(1 for p in self.proxies if p.is_alive)
        if alive_count == 0:
            return None
        return next(self._cycle)

    def mark_failed(self, proxy: Proxy) -> None:
        """Increment fail count, disable proxy if max_fails exceeded."""
        proxy.fail_count += 1
        if proxy.fail_count >= self.max_fails:
            proxy.is_alive = False
            self._rebuild_cycle()
            logger.warning("proxy_disabled", proxy=proxy.url, fail_count=proxy.fail_count)

    def mark_success(self, proxy: Proxy) -> None:
        """Reset fail count on successful request."""
        proxy.fail_count = 0

    async def health_check(self, proxy: Proxy) -> bool:
        """Check if a proxy is alive."""
        try:
            async with httpx.AsyncClient(proxy=proxy.url, timeout=HEALTH_CHECK_TIMEOUT) as client:
                resp = await client.get(HEALTH_CHECK_URL)
                alive = resp.status_code == 200
        except Exception:
            alive = False

        proxy.is_alive = alive
        proxy.last_checked = datetime.now()
        return alive

    async def run_health_checks(self) -> dict[str, int]:
        """Check all proxies and return stats."""
        alive_count = 0
        dead_count = 0
        for proxy in self.proxies:
            is_alive = await self.health_check(proxy)
            if is_alive:
                alive_count += 1
            else:
                dead_count += 1

        self._rebuild_cycle()
        stats = {"alive": alive_count, "dead": dead_count, "total": len(self.proxies)}
        logger.info("health_check_complete", **stats)
        return stats
