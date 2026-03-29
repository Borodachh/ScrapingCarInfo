"""Text cleaning and normalization for raw records."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MIN_TEXT_LENGTH = 20

EMOJI_PATTERN = re.compile(
    "["
    "\U0001f600-\U0001f64f"
    "\U0001f300-\U0001f5ff"
    "\U0001f680-\U0001f6ff"
    "\U0001f1e0-\U0001f1ff"
    "\U00002702-\U000027b0"
    "\U000024c2-\U0001f251"
    "]+",
    flags=re.UNICODE,
)

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
WHITESPACE_PATTERN = re.compile(r"\s+")
URL_PATTERN = re.compile(r"https?://\S+")


@dataclass
class CleanedText:
    """Result of text cleaning."""

    text: str
    language: str
    is_valid: bool


class TextCleaner:
    """Cleans and normalizes raw text from various sources.

    Operations:
    1. Remove HTML tags
    2. Normalize Unicode (NFKC)
    3. Remove emojis and special characters (preserving digits, units)
    4. Normalize whitespace
    5. Remove URLs
    6. Filter by minimum length
    7. Detect language (ru/en/other)
    """

    def __init__(self, min_length: int = MIN_TEXT_LENGTH) -> None:
        self.min_length = min_length

    def clean(self, text: str) -> CleanedText:
        """Clean and normalize text.

        Args:
            text: Raw text to clean.

        Returns:
            CleanedText with cleaned text, detected language, and validity flag.
        """
        cleaned = text

        # Remove HTML tags
        cleaned = HTML_TAG_PATTERN.sub(" ", cleaned)

        # Normalize Unicode
        cleaned = unicodedata.normalize("NFKC", cleaned)

        # Remove URLs
        cleaned = URL_PATTERN.sub("", cleaned)

        # Remove emojis
        cleaned = EMOJI_PATTERN.sub("", cleaned)

        # Normalize whitespace
        cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()

        # Detect language
        language = self._detect_language(cleaned)

        # Check validity
        is_valid = len(cleaned) >= self.min_length

        return CleanedText(text=cleaned, language=language, is_valid=is_valid)

    def _detect_language(self, text: str) -> str:
        """Simple language detection based on character analysis.

        Falls back to langdetect if installed, otherwise uses heuristic.
        """
        try:
            from langdetect import detect

            lang = detect(text)
            if lang in ("ru", "en"):
                return lang
            return "other"
        except (ImportError, Exception):
            pass

        # Heuristic fallback: count Cyrillic vs Latin characters
        cyrillic = sum(1 for c in text if "\u0400" <= c <= "\u04ff")
        latin = sum(1 for c in text if "a" <= c.lower() <= "z")

        if cyrillic > latin:
            return "ru"
        if latin > cyrillic:
            return "en"
        return "other"
