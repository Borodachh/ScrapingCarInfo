"""Tests for LLM classifier — JSON parsing, result validation."""

from __future__ import annotations

import pytest

from src.processing.llm_classifier import (
    ClassificationResult,
    LLMClassifier,
    _extract_json,
)


class TestExtractJson:
    def test_extract_json_array(self) -> None:
        text = 'Here is the result: [{"component": "ENGINE"}]'
        result = _extract_json(text)
        assert result is not None
        assert result.startswith("[")

    def test_extract_json_object(self) -> None:
        text = 'Result: {"component": "ENGINE", "confidence": 0.9}'
        result = _extract_json(text)
        assert result is not None
        assert result.startswith("{")

    def test_extract_json_with_preamble(self) -> None:
        text = (
            "Based on the text, here is my analysis:\n\n"
            '{"component": "BRAKES", "failure_type": "WEAR"}\n\n'
            "Hope this helps!"
        )
        result = _extract_json(text)
        assert result is not None
        assert "BRAKES" in result

    def test_extract_json_no_json(self) -> None:
        text = "I cannot parse this text properly."
        result = _extract_json(text)
        assert result is None

    def test_extract_json_empty(self) -> None:
        result = _extract_json("")
        assert result is None


class TestClassificationResult:
    def test_defaults(self) -> None:
        r = ClassificationResult()
        assert r.component == "OTHER"
        assert r.failure_type == "OTHER"
        assert r.severity == "MEDIUM"
        assert r.confidence == 0.0

    def test_confidence_clamped(self) -> None:
        r = ClassificationResult(confidence=1.0)
        assert r.confidence == 1.0

        with pytest.raises(Exception):
            ClassificationResult(confidence=1.5)

        with pytest.raises(Exception):
            ClassificationResult(confidence=-0.1)


class TestLLMClassifierParsing:
    """Test the _parse_response method without making actual API calls."""

    def _make_classifier_parser(self) -> LLMClassifier:
        """Create a classifier just for testing parse logic.

        We bypass __init__ by creating the object without calling it.
        """
        obj = object.__new__(LLMClassifier)
        obj.config = {}
        obj.prompts = {}
        obj.batch_size = 5
        import structlog
        # Manually set logger for the parse method
        return obj

    def test_parse_single_object(self) -> None:
        classifier = self._make_classifier_parser()
        response = '{"component": "ENGINE", "failure_type": "BREAKAGE", "severity": "HIGH", "confidence": 0.85}'
        results = classifier._parse_response(response, expected_count=1)

        assert len(results) == 1
        assert results[0].component == "ENGINE"
        assert results[0].failure_type == "BREAKAGE"
        assert results[0].confidence == 0.85

    def test_parse_array(self) -> None:
        classifier = self._make_classifier_parser()
        response = (
            '[{"component": "ENGINE", "confidence": 0.9}, '
            '{"component": "BRAKES", "confidence": 0.7}]'
        )
        results = classifier._parse_response(response, expected_count=2)

        assert len(results) == 2
        assert results[0].component == "ENGINE"
        assert results[1].component == "BRAKES"

    def test_parse_with_preamble(self) -> None:
        classifier = self._make_classifier_parser()
        response = (
            "Here are the results:\n"
            '{"component": "SUSPENSION", "failure_type": "NOISE", "confidence": 0.6}'
        )
        results = classifier._parse_response(response, expected_count=1)

        assert len(results) == 1
        assert results[0].component == "SUSPENSION"

    def test_parse_invalid_json(self) -> None:
        classifier = self._make_classifier_parser()
        response = "This is not valid JSON at all"
        results = classifier._parse_response(response, expected_count=2)

        assert len(results) == 2
        assert all(r.component == "OTHER" for r in results)

    def test_parse_warranty_string(self) -> None:
        classifier = self._make_classifier_parser()
        response = '{"component": "ENGINE", "is_warranty": "true", "confidence": 0.8}'
        results = classifier._parse_response(response, expected_count=1)

        assert results[0].is_warranty is True

    def test_parse_warranty_unknown(self) -> None:
        classifier = self._make_classifier_parser()
        response = '{"component": "ENGINE", "is_warranty": "unknown", "confidence": 0.8}'
        results = classifier._parse_response(response, expected_count=1)

        assert results[0].is_warranty is None

    def test_parse_pads_to_expected_count(self) -> None:
        classifier = self._make_classifier_parser()
        response = '{"component": "ENGINE", "confidence": 0.9}'
        results = classifier._parse_response(response, expected_count=3)

        assert len(results) == 3
        assert results[0].component == "ENGINE"
        assert results[1].component == "OTHER"
        assert results[2].component == "OTHER"

    def test_parse_trims_to_expected_count(self) -> None:
        classifier = self._make_classifier_parser()
        response = (
            '[{"component": "ENGINE", "confidence": 0.9}, '
            '{"component": "BRAKES", "confidence": 0.7}, '
            '{"component": "BODY", "confidence": 0.5}]'
        )
        results = classifier._parse_response(response, expected_count=2)

        assert len(results) == 2
