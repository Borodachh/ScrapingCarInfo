"""Telegram collector stub.

Requires Telethon and a personal Telegram account (api_id, api_hash).
Implementation deferred — will be completed when needed.
"""

from __future__ import annotations

from src.collectors.base import BaseCollector
from src.storage.schemas import RawRecord


class TelegramCollector(BaseCollector):
    """Stub collector for Telegram channels/chats via Telethon.

    TODO:
    - Connect via Telethon with api_id/api_hash from .env
    - Iterate messages with iter_messages() and pagination
    - Filter by keywords from config/sources.yaml
    - Handle FloodWait exceptions
    - Support incremental collection (last message id checkpoint)
    """

    def get_source_name(self) -> str:
        return "telegram"

    async def collect(self, max_records: int | None = None, incremental: bool = False) -> list[RawRecord]:
        """Not yet implemented.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Telegram collector is not yet implemented. "
            "Install telethon and configure TELEGRAM_API_ID/TELEGRAM_API_HASH in .env."
        )
