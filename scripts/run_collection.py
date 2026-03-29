"""CLI script for running data collection from various sources."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import yaml

from src.collectors.auto_ru import AutoRuCollector
from src.collectors.avito import AvitoCollector
from src.collectors.base import BaseCollector
from src.collectors.nhtsa import NHTSACollector
from src.collectors.otzovik import OtzovikCollector
from src.collectors.telegram_collector import TelegramCollector
from src.utils.logging_config import setup_logging
from src.utils.proxy_manager import ProxyManager
from src.utils.rate_limiter import RateLimiter
from src.utils.user_agent import UserAgentRotator

SCRAPY_SOURCES = {"drive2", "drom"}

ASYNC_COLLECTORS: dict[str, type[BaseCollector]] = {
    "nhtsa": NHTSACollector,
    "otzovik": OtzovikCollector,
    "telegram": TelegramCollector,
    "avito": AvitoCollector,
    "auto_ru": AutoRuCollector,
}


def load_config() -> dict[str, object]:
    """Load sources.yaml configuration."""
    config_path = Path("config/sources.yaml")
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)  # type: ignore[no-any-return]


def run_scrapy_spider(source: str, max_pages: int | None = None) -> None:
    """Run a Scrapy spider by source name."""
    from scrapy.crawler import CrawlerProcess
    from scrapy.utils.project import get_project_settings

    settings = get_project_settings()
    settings.setmodule("src.collectors.scrapy_settings")

    process = CrawlerProcess(settings)

    kwargs: dict[str, object] = {}
    if max_pages:
        kwargs["max_pages"] = max_pages

    if source == "drive2":
        from src.collectors.drive2 import Drive2Spider

        process.crawl(Drive2Spider, **kwargs)
    elif source == "drom":
        from src.collectors.drom import DromSpider

        process.crawl(DromSpider, **kwargs)
    else:
        print(f"Unknown Scrapy source: {source}")
        return

    process.start()


async def run_async_collector(
    source: str,
    config: dict[str, object],
    max_records: int | None = None,
    incremental: bool = False,
) -> list[object]:
    """Run an async collector."""
    source_config = config.get("collectors", {}).get(source, {})  # type: ignore[union-attr]
    rps = float(source_config.get("rate_limit_rps", 1.0))  # type: ignore[union-attr]

    rate_limiter = RateLimiter(requests_per_second=rps)
    user_agent = UserAgentRotator()

    proxy_manager = None
    if source_config.get("use_proxy"):  # type: ignore[union-attr]
        proxy_manager = ProxyManager(proxy_file=Path("proxies.txt"))
        await proxy_manager.load_proxies()

    collector_cls = ASYNC_COLLECTORS[source]
    collector = collector_cls(
        config=source_config,  # type: ignore[arg-type]
        rate_limiter=rate_limiter,
        proxy_manager=proxy_manager,
        user_agent=user_agent,
    )

    records = await collector.collect(max_records=max_records, incremental=incremental)
    return records


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run data collection")
    parser.add_argument("--source", type=str, help="Source name (nhtsa, drive2, drom, etc.)")
    parser.add_argument("--all", action="store_true", help="Run all enabled sources")
    parser.add_argument("--max-records", type=int, default=None, help="Max records to collect")
    parser.add_argument("--incremental", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level")
    args = parser.parse_args()

    setup_logging(args.log_level)

    config = load_config()

    if args.all:
        collectors_config = config.get("collectors", {})
        sources = [
            name
            for name, cfg in collectors_config.items()  # type: ignore[union-attr]
            if cfg.get("enabled", False)  # type: ignore[union-attr]
        ]
    elif args.source:
        sources = [args.source]
    else:
        parser.print_help()
        sys.exit(1)

    for source in sources:
        print(f"\n{'='*60}")
        print(f"Collecting from: {source}")
        print(f"{'='*60}")

        if source in SCRAPY_SOURCES:
            run_scrapy_spider(source, max_pages=args.max_records)
        elif source in ASYNC_COLLECTORS:
            asyncio.run(
                run_async_collector(
                    source,
                    config,
                    max_records=args.max_records,
                    incremental=args.incremental,
                )
            )
        else:
            print(f"Unknown source: {source}. Available: {list(ASYNC_COLLECTORS.keys()) + list(SCRAPY_SOURCES)}")


if __name__ == "__main__":
    main()
