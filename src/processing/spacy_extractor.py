"""Entity extraction using spaCy and regex patterns."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

MILEAGE_PATTERNS = [
    re.compile(r"(\d[\d\s]*)\s*(?:тыс\.?\s*км|тысяч\s*км|тыс\s*километров)", re.IGNORECASE),
    re.compile(r"(?:пробег|пробеге|пробегом)\s*(?:около\s*)?(\d[\d\s]*)\s*(?:км|тыс)", re.IGNORECASE),
    re.compile(r"(\d{2,3})\s*k\s*(?:km|miles)", re.IGNORECASE),
    re.compile(r"at\s+(\d[\d,]*)\s*(?:miles|km)", re.IGNORECASE),
]

COST_PATTERNS = [
    re.compile(r"(\d[\d\s]*)\s*(?:руб|₽)", re.IGNORECASE),
    re.compile(r"(\d[\d\s]*)\s*(?:тыс\.?\s*руб|т\.р\.|тр)", re.IGNORECASE),
    re.compile(r"\$\s*(\d[\d,]*)", re.IGNORECASE),
]

OWNERSHIP_PATTERNS = [
    re.compile(r"(\d+)\s*(?:мес|месяц)", re.IGNORECASE),
    re.compile(r"(\d+)\s*(?:год|лет|года)", re.IGNORECASE),
    re.compile(r"(\d+)\s*(?:month|year)", re.IGNORECASE),
]

WARRANTY_KEYWORDS_RU = {"гарантия", "гарантийный", "по гарантии", "гарантийном", "гарантийного"}
WARRANTY_KEYWORDS_EN = {"warranty", "under warranty", "warranty claim", "warranty repair"}


@dataclass
class ExtractionResult:
    """Extracted entities from text."""

    mileage_km: int | None = None
    ownership_months: int | None = None
    repair_cost_rub: float | None = None
    components: list[str] = field(default_factory=list)
    is_warranty_mentioned: bool = False
    organizations: list[str] = field(default_factory=list)


@lru_cache(maxsize=2)
def _load_spacy_model(model_name: str) -> Any:
    """Lazily load a spaCy model with caching."""
    import spacy

    return spacy.load(model_name)


def _load_taxonomy() -> dict[str, Any]:
    """Load component taxonomy from config."""
    taxonomy_path = Path("config/taxonomy.yaml")
    if not taxonomy_path.exists():
        return {}
    with open(taxonomy_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class SpacyExtractor:
    """Extract structured entities from text using spaCy and regex patterns.

    Uses ru_core_news_lg for Russian texts and en_core_web_sm for English.
    Also applies regex patterns for mileage, cost, ownership duration.

    Args:
        default_model: Default spaCy model name. Overridden by language detection.
    """

    def __init__(self, default_model: str = "ru_core_news_lg") -> None:
        self.default_model = default_model
        self._taxonomy = _load_taxonomy()
        self._component_synonyms = self._build_synonym_index()

    def _build_synonym_index(self) -> dict[str, str]:
        """Build a mapping from synonym -> component name."""
        index: dict[str, str] = {}
        components = self._taxonomy.get("components", {})
        for comp_name, comp_data in components.items():
            synonyms = comp_data.get("synonyms", {})
            for lang_synonyms in synonyms.values():
                for syn in lang_synonyms:
                    index[syn.lower()] = comp_name
            index[comp_name.lower()] = comp_name
            label = comp_data.get("label", "")
            if label:
                index[label.lower()] = comp_name
        return index

    def extract(self, text: str, language: str = "ru") -> ExtractionResult:
        """Extract entities from cleaned text.

        Args:
            text: Cleaned text to analyze.
            language: Text language ('ru' or 'en').

        Returns:
            ExtractionResult with all extracted entities.
        """
        result = ExtractionResult()

        # Regex-based extraction (always works, no spaCy needed)
        result.mileage_km = self._extract_mileage(text)
        result.repair_cost_rub = self._extract_cost(text)
        result.ownership_months = self._extract_ownership(text)
        result.is_warranty_mentioned = self._check_warranty(text, language)
        result.components = self._extract_components(text)

        # spaCy NER for organizations (optional)
        try:
            model_name = "en_core_web_sm" if language == "en" else self.default_model
            nlp = _load_spacy_model(model_name)
            doc = nlp(text[:5000])  # limit text length for performance
            result.organizations = [ent.text for ent in doc.ents if ent.label_ == "ORG"]
        except (ImportError, OSError):
            pass

        return result

    def _extract_mileage(self, text: str) -> int | None:
        """Extract mileage in km from text."""
        for pattern in MILEAGE_PATTERNS:
            match = pattern.search(text)
            if match:
                num_str = match.group(1).replace(" ", "").replace(",", "")
                try:
                    value = int(num_str)
                    # If matched "тыс км" pattern, multiply by 1000
                    if "тыс" in match.group(0).lower() or "k" in match.group(0).lower():
                        value *= 1000
                    if 100 <= value <= 1_000_000:
                        return value
                except ValueError:
                    continue
        return None

    def _extract_cost(self, text: str) -> float | None:
        """Extract repair cost in rubles from text."""
        for pattern in COST_PATTERNS:
            match = pattern.search(text)
            if match:
                num_str = match.group(1).replace(" ", "").replace(",", "")
                try:
                    value = float(num_str)
                    if "тыс" in match.group(0).lower() or "т.р" in match.group(0).lower():
                        value *= 1000
                    if value > 0:
                        return value
                except ValueError:
                    continue
        return None

    def _extract_ownership(self, text: str) -> int | None:
        """Extract ownership duration in months."""
        for pattern in OWNERSHIP_PATTERNS:
            match = pattern.search(text)
            if match:
                try:
                    value = int(match.group(1))
                    if "год" in match.group(0).lower() or "лет" in match.group(0).lower() or "year" in match.group(0).lower():
                        value *= 12
                    if 1 <= value <= 360:
                        return value
                except ValueError:
                    continue
        return None

    def _check_warranty(self, text: str, language: str) -> bool:
        """Check if warranty is mentioned in text."""
        text_lower = text.lower()
        keywords = WARRANTY_KEYWORDS_RU if language == "ru" else WARRANTY_KEYWORDS_EN
        return any(kw in text_lower for kw in keywords)

    def _extract_components(self, text: str) -> list[str]:
        """Extract car component mentions using taxonomy synonyms."""
        text_lower = text.lower()
        found: set[str] = set()
        for synonym, component in self._component_synonyms.items():
            if synonym in text_lower:
                found.add(component)
        return sorted(found)
