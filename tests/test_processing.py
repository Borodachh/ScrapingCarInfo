"""Tests for NLP processing — TextCleaner and SpacyExtractor."""

from __future__ import annotations

import pytest

from src.processing.text_cleaner import TextCleaner
from src.processing.spacy_extractor import SpacyExtractor


class TestTextCleaner:
    def setup_method(self) -> None:
        self.cleaner = TextCleaner()

    def test_basic_clean(self) -> None:
        text = "Замена масла на пробеге 50 тыс км."
        result = self.cleaner.clean(text)
        assert result.is_valid
        assert result.language == "ru"
        assert "Замена масла" in result.text

    def test_html_removal(self) -> None:
        text = "<p>Сломалась <b>турбина</b> на 80 тыс км</p>"
        result = self.cleaner.clean(text)
        assert "<" not in result.text
        assert "турбина" in result.text

    def test_emoji_removal(self) -> None:
        text = "Замена подвески 😤😡 обошлась в 30000 руб"
        result = self.cleaner.clean(text)
        assert "😤" not in result.text
        assert "30000" in result.text

    def test_url_removal(self) -> None:
        text = "Подробности тут https://example.com/review замена за 15000 руб"
        result = self.cleaner.clean(text)
        assert "https" not in result.text
        assert "15000" in result.text

    def test_too_short_invalid(self) -> None:
        result = self.cleaner.clean("Ок")
        assert not result.is_valid

    def test_english_detection(self) -> None:
        text = "Engine stalls at low speed, loss of power steering and brakes."
        result = self.cleaner.clean(text)
        assert result.language == "en"

    def test_whitespace_normalization(self) -> None:
        text = "Замена   масла\n\nна   пробеге    50 тыс км"
        result = self.cleaner.clean(text)
        assert "  " not in result.text


class TestSpacyExtractor:
    def setup_method(self) -> None:
        self.extractor = SpacyExtractor()

    def test_mileage_extraction_tys_km(self) -> None:
        result = self.extractor.extract("Замена на пробеге 85 тыс км", "ru")
        assert result.mileage_km == 85000

    def test_mileage_extraction_probeg(self) -> None:
        result = self.extractor.extract("Пробег 120000 км, стук в подвеске", "ru")
        assert result.mileage_km == 120000

    def test_cost_extraction_rub(self) -> None:
        result = self.extractor.extract("Обошлось в 45000 руб", "ru")
        assert result.repair_cost_rub == 45000.0

    def test_cost_extraction_tys_rub(self) -> None:
        result = self.extractor.extract("Замена за 15 тыс руб", "ru")
        assert result.repair_cost_rub == 15000.0

    def test_ownership_months(self) -> None:
        result = self.extractor.extract("Через 8 месяцев владения начались проблемы", "ru")
        assert result.ownership_months == 8

    def test_ownership_years(self) -> None:
        result = self.extractor.extract("За 3 года владения заменил всё", "ru")
        assert result.ownership_months == 36

    def test_warranty_detection_ru(self) -> None:
        result = self.extractor.extract("Замена по гарантии у дилера", "ru")
        assert result.is_warranty_mentioned

    def test_warranty_detection_en(self) -> None:
        result = self.extractor.extract("Repaired under warranty at dealer", "en")
        assert result.is_warranty_mentioned

    def test_no_warranty(self) -> None:
        result = self.extractor.extract("Заменил сам в гараже за свой счёт", "ru")
        assert not result.is_warranty_mentioned

    def test_component_extraction(self) -> None:
        result = self.extractor.extract("Потёк радиатор охлаждения", "ru")
        assert "COOLING" in result.components

    def test_engine_synonyms(self) -> None:
        result = self.extractor.extract("Замена турбины — проблема с двс", "ru")
        assert "ENGINE" in result.components

    def test_no_mileage(self) -> None:
        result = self.extractor.extract("Просто плохая машина", "ru")
        assert result.mileage_km is None

    def test_multiple_components(self) -> None:
        result = self.extractor.extract("Проблемы с мотором и подвеской одновременно", "ru")
        assert "ENGINE" in result.components
        assert "SUSPENSION" in result.components
