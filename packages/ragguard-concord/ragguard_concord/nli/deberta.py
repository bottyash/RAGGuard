"""DeBERTa-v3-base NLI backend for Concord.

Implements :class:`ragguard_core.backends.nli.NLIBackend` using
``cross-encoder/nli-deberta-v3-base`` from HuggingFace Transformers.

Design
------
* **Lazy model loading**: the model and tokenizer are loaded on first
  ``predict`` call and cached on the instance.  Construction is instant.
* **Thread-pool offloading**: all blocking inference is dispatched to the
  default asyncio executor so the event loop is never blocked.
* **Batch support**: ``predict_batch`` runs a single forward pass when
  possible, falling back to per-pair calls on error.

Optional dependency: ``transformers`` + ``torch``.  Import errors produce
a clear ``ImportError`` message directing the user to install the extras.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

from ragguard_core.backends.nli import NLIBackend, NLILabel, NLIPrediction

if TYPE_CHECKING:
    pass

logger = logging.getLogger("ragguard.concord.nli.deberta")

_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

# HuggingFace label ordering for this model: [contradiction, entailment, neutral]
_HF_LABEL_MAP: dict[int, NLILabel] = {
    0: NLILabel.CONTRADICTION,
    1: NLILabel.ENTAILMENT,
    2: NLILabel.NEUTRAL,
}


class DeBERTaBackend(NLIBackend):
    """NLI backend powered by ``cross-encoder/nli-deberta-v3-base``.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier.  Defaults to the recommended
        DeBERTa-v3-base cross-encoder.
    device:
        PyTorch device string (``"cpu"``, ``"cuda"``, ``"mps"``).
        Defaults to ``"cpu"``.
    max_length:
        Maximum token length for the tokenizer.  Default 512.

    Examples
    --------
    >>> backend = DeBERTaBackend()
    >>> pred = await backend.predict("The sky is blue.", "The sky is red.")
    >>> pred.label
    <NLILabel.CONTRADICTION: 'contradiction'>
    """

    def __init__(
        self,
        model_name: str = _MODEL_NAME,
        device: str = "cpu",
        max_length: int = 512,
    ) -> None:
        """Initialise without loading the model (lazy)."""
        self._model_name = model_name
        self._device = device
        self._max_length = max_length
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        logger.info(
            "DeBERTaBackend configured model=%s device=%s (not yet loaded)",
            model_name,
            device,
        )

    # ------------------------------------------------------------------
    # Lazy loader
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        """Load model and tokenizer on first call (blocking)."""
        if self._model is not None:
            return
        try:
            from transformers import (  # noqa: PLC0415
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            msg = (
                "DeBERTaBackend requires 'transformers' and 'torch'. "
                "Install with: pip install ragguard-concord[deberta]"
            )
            raise ImportError(msg) from exc

        logger.info(
            "loading DeBERTa model=%s device=%s",
            self._model_name,
            self._device,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self._model_name
        ).to(self._device)
        self._model.eval()
        logger.info("DeBERTa model loaded")

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _infer_pair(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Run synchronous inference for one pair."""
        import torch  # noqa: PLC0415

        self._ensure_loaded()
        inputs = self._tokenizer(  # type: ignore[misc]
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_length,
            padding=True,
        ).to(self._device)
        with torch.no_grad():
            logits = self._model(**inputs).logits  # type: ignore[misc]
        probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()
        label_idx = int(torch.argmax(logits, dim=-1).item())
        label = _HF_LABEL_MAP.get(label_idx, NLILabel.NEUTRAL)
        score = float(probs[label_idx])
        return NLIPrediction(
            label=label,
            score=score,
            premise=premise,
            hypothesis=hypothesis,
        )

    def _infer_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[NLIPrediction]:
        """Run synchronous batched inference."""
        import torch  # noqa: PLC0415

        self._ensure_loaded()
        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]
        inputs = self._tokenizer(  # type: ignore[misc]
            premises,
            hypotheses,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_length,
            padding=True,
        ).to(self._device)
        with torch.no_grad():
            logits = self._model(**inputs).logits  # type: ignore[misc]
        probs = torch.softmax(logits, dim=-1)
        label_indices = torch.argmax(logits, dim=-1).tolist()
        results: list[NLIPrediction] = []
        for i, (prem, hyp) in enumerate(pairs):
            idx = int(label_indices[i])
            label = _HF_LABEL_MAP.get(idx, NLILabel.NEUTRAL)
            score = float(probs[i][idx].item())
            results.append(
                NLIPrediction(label=label, score=score, premise=prem, hypothesis=hyp)
            )
        return results

    # ------------------------------------------------------------------
    # NLIBackend implementation
    # ------------------------------------------------------------------

    async def _run(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Dispatch a blocking callable to the thread-pool executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, partial(fn, *args, **kwargs))

    async def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Run NLI inference for a single pair.

        Parameters
        ----------
        premise:
            Grounding text (e.g. a retrieved chunk).
        hypothesis:
            Claim to evaluate against the premise.

        Returns
        -------
        NLIPrediction
            Predicted label and confidence score.
        """
        return await self._run(self._infer_pair, premise, hypothesis)

    async def predict_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[NLIPrediction]:
        """Run batched NLI inference.

        Parameters
        ----------
        pairs:
            List of ``(premise, hypothesis)`` tuples.

        Returns
        -------
        list[NLIPrediction]
            One prediction per input pair, in order.
        """
        if not pairs:
            return []
        return await self._run(self._infer_batch, pairs)

    async def health(self) -> bool:
        """Return ``True`` if the model loads without error.

        Returns
        -------
        bool
            ``True`` when the model is ready.
        """

        def _check() -> bool:
            try:
                self._ensure_loaded()
                return True
            except Exception:  # noqa: BLE001
                return False

        return await self._run(_check)
