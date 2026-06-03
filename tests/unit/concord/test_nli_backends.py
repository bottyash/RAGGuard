"""Unit tests for NLI backends (DeBERTa, Mistral) — offline mocked.

DeBERTa tests mock the HuggingFace pipeline entirely.
Mistral tests mock the Mistral API client entirely.
No model weights or API keys are required.

Covers:
- DeBERTaBackend: lazy loading, predict, predict_batch, health, ImportError
- DeBERTaBackend: label mapping from logit argmax
- MistralBackend: lazy client, predict, predict_batch with concurrency, health
- MistralBackend: JSON parse success and failure graceful fallback
- MistralBackend: all label strings mapped correctly
- Both backends inherit from NLIBackend
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from ragguard_concord.nli.deberta import _HF_LABEL_MAP, DeBERTaBackend
from ragguard_concord.nli.mistral import _LABEL_MAP, MistralBackend
from ragguard_core.backends.nli import NLIBackend, NLILabel, NLIPrediction

# ===========================================================================
# DeBERTaBackend
# ===========================================================================


def _make_deberta(device: str = "cpu") -> DeBERTaBackend:
    return DeBERTaBackend(model_name="test-model", device=device)


def _mock_hf_model(label_idx: int, score: float) -> MagicMock:
    """Build a mock HuggingFace model that returns specific logits."""

    logits = [0.0, 0.0, 0.0]
    logits[label_idx] = 5.0  # dominating logit

    mock_output = MagicMock()
    mock_output.logits = MagicMock()

    # Simulate torch tensor behaviour
    mock_logits_tensor = MagicMock()
    mock_logits_tensor.__getitem__ = lambda self, idx: MagicMock(item=lambda: score)
    mock_output.logits = mock_logits_tensor
    return mock_output


class TestDeBERTaBackendLazy:
    def test_not_loaded_on_init(self) -> None:
        b = _make_deberta()
        assert b._model is None
        assert b._tokenizer is None

    def test_inherits_nlibbackend(self) -> None:
        assert issubclass(DeBERTaBackend, NLIBackend)

    @pytest.mark.asyncio
    async def test_health_false_when_transformers_missing(self) -> None:
        b = _make_deberta()
        with patch.dict("sys.modules", {"transformers": None, "torch": None}):
            # _ensure_loaded raises ImportError → health returns False
            with patch.object(
                b,
                "_ensure_loaded",
                side_effect=ImportError("no transformers"),
            ):
                result = await b.health()
        assert result is False


class TestDeBERTaLabelMap:
    def test_label_map_has_three_entries(self) -> None:
        assert len(_HF_LABEL_MAP) == 3

    def test_label_map_contradiction(self) -> None:
        assert _HF_LABEL_MAP[0] == NLILabel.CONTRADICTION

    def test_label_map_entailment(self) -> None:
        assert _HF_LABEL_MAP[1] == NLILabel.ENTAILMENT

    def test_label_map_neutral(self) -> None:
        assert _HF_LABEL_MAP[2] == NLILabel.NEUTRAL


class TestDeBERTaInference:
    """Mock _infer_pair / _infer_batch to test async dispatch."""

    @pytest.mark.asyncio
    async def test_predict_returns_nliprediction(self) -> None:
        b = _make_deberta()
        expected = NLIPrediction(
            label=NLILabel.CONTRADICTION,
            score=0.9,
            premise="p",
            hypothesis="h",
        )
        with patch.object(b, "_infer_pair", return_value=expected):
            result = await b.predict("p", "h")
        assert result.label == NLILabel.CONTRADICTION
        assert result.score == pytest.approx(0.9)

    @pytest.mark.asyncio
    async def test_predict_batch_returns_list(self) -> None:
        b = _make_deberta()
        expected = [
            NLIPrediction(NLILabel.NEUTRAL, 0.5, "p1", "h1"),
            NLIPrediction(NLILabel.ENTAILMENT, 0.8, "p2", "h2"),
        ]
        with patch.object(b, "_infer_batch", return_value=expected):
            results = await b.predict_batch([("p1", "h1"), ("p2", "h2")])
        assert len(results) == 2
        assert results[0].label == NLILabel.NEUTRAL
        assert results[1].label == NLILabel.ENTAILMENT

    @pytest.mark.asyncio
    async def test_predict_batch_empty_returns_empty(self) -> None:
        b = _make_deberta()
        results = await b.predict_batch([])
        assert results == []

    @pytest.mark.asyncio
    async def test_health_true_when_loaded(self) -> None:
        b = _make_deberta()
        with patch.object(b, "_ensure_loaded", return_value=None):
            result = await b.health()
        assert result is True


# ===========================================================================
# MistralBackend
# ===========================================================================


def _make_mistral() -> MistralBackend:
    from ragguard_core.config import Settings

    return MistralBackend(
        settings=Settings(mistral_api_key="test-key"),
        model="mistral-small-latest",
        concurrency=2,
    )


class TestMistralBackendLazy:
    def test_client_none_on_init(self) -> None:
        b = _make_mistral()
        assert b._client is None

    def test_inherits_nlibbackend(self) -> None:
        assert issubclass(MistralBackend, NLIBackend)

    def test_import_error_when_mistralai_missing(self) -> None:
        b = _make_mistral()
        with patch.dict("sys.modules", {"mistralai": None}):
            with pytest.raises(ImportError, match="mistralai"):
                b._get_client()

    def test_health_true_when_client_created(self) -> None:
        b = _make_mistral()
        mock_client = MagicMock()
        with patch(
            "ragguard_concord.nli.mistral.MistralBackend._get_client",
            return_value=mock_client,
        ):
            import asyncio

            result = asyncio.run(b.health())
        assert result is True


class TestMistralJSONParsing:
    def test_valid_contradiction_label(self) -> None:
        raw = json.dumps({"label": "contradiction", "score": 0.92})
        pred = MistralBackend._parse(raw, "p", "h")
        assert pred.label == NLILabel.CONTRADICTION
        assert pred.score == pytest.approx(0.92)

    def test_valid_entailment_label(self) -> None:
        raw = json.dumps({"label": "entailment", "score": 0.88})
        pred = MistralBackend._parse(raw, "p", "h")
        assert pred.label == NLILabel.ENTAILMENT

    def test_valid_neutral_label(self) -> None:
        raw = json.dumps({"label": "neutral", "score": 0.6})
        pred = MistralBackend._parse(raw, "p", "h")
        assert pred.label == NLILabel.NEUTRAL

    def test_partial_conflict_maps_to_contradiction(self) -> None:
        raw = json.dumps({"label": "partial_conflict", "score": 0.7})
        pred = MistralBackend._parse(raw, "p", "h")
        assert pred.label == NLILabel.CONTRADICTION

    def test_invalid_json_fallback_neutral(self) -> None:
        pred = MistralBackend._parse("not valid json!!!", "p", "h")
        assert pred.label == NLILabel.NEUTRAL
        assert pred.score == pytest.approx(0.5)

    def test_missing_label_key_fallback_neutral(self) -> None:
        raw = json.dumps({"score": 0.8})  # missing "label"
        pred = MistralBackend._parse(raw, "p", "h")
        assert pred.label == NLILabel.NEUTRAL

    def test_score_clamped_to_zero_one(self) -> None:
        raw = json.dumps({"label": "neutral", "score": 1.5})
        pred = MistralBackend._parse(raw, "p", "h")
        assert pred.score == pytest.approx(1.0)

    def test_score_negative_clamped_to_zero(self) -> None:
        raw = json.dumps({"label": "neutral", "score": -0.3})
        pred = MistralBackend._parse(raw, "p", "h")
        assert pred.score == pytest.approx(0.0)

    def test_unknown_label_fallback_neutral(self) -> None:
        raw = json.dumps({"label": "unsupported_label", "score": 0.6})
        pred = MistralBackend._parse(raw, "p", "h")
        assert pred.label == NLILabel.NEUTRAL

    def test_premise_hypothesis_stored(self) -> None:
        raw = json.dumps({"label": "neutral", "score": 0.5})
        pred = MistralBackend._parse(raw, "my premise", "my hypothesis")
        assert pred.premise == "my premise"
        assert pred.hypothesis == "my hypothesis"


class TestMistralPredict:
    @pytest.mark.asyncio
    async def test_predict_calls_api_and_parses(self) -> None:
        b = _make_mistral()
        response_json = json.dumps({"label": "contradiction", "score": 0.91})

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content=response_json))
        ]
        mock_client = MagicMock()
        mock_client.chat.complete_async = AsyncMock(return_value=mock_response)
        b._client = mock_client

        result = await b.predict("premise", "hypothesis")
        assert result.label == NLILabel.CONTRADICTION
        assert result.score == pytest.approx(0.91)

    @pytest.mark.asyncio
    async def test_predict_batch_empty_returns_empty(self) -> None:
        b = _make_mistral()
        results = await b.predict_batch([])
        assert results == []

    @pytest.mark.asyncio
    async def test_predict_batch_concurrency_respected(self) -> None:
        """Batch of 4 pairs with concurrency=2 returns 4 results."""
        b = _make_mistral()
        pairs = [("p1", "h1"), ("p2", "h2"), ("p3", "h3"), ("p4", "h4")]
        response_json = json.dumps({"label": "neutral", "score": 0.5})

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content=response_json))
        ]
        mock_client = MagicMock()
        mock_client.chat.complete_async = AsyncMock(return_value=mock_response)
        b._client = mock_client

        results = await b.predict_batch(pairs)
        assert len(results) == 4
        assert all(r.label == NLILabel.NEUTRAL for r in results)


class TestMistralLabelMap:
    def test_all_expected_keys_present(self) -> None:
        assert "entailment" in _LABEL_MAP
        assert "neutral" in _LABEL_MAP
        assert "contradiction" in _LABEL_MAP
        assert "partial_conflict" in _LABEL_MAP
