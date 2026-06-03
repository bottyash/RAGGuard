"""Mistral AI NLI backend for Concord.

Implements :class:`ragguard_core.backends.nli.NLIBackend` using the
Mistral chat completion API.  The model is prompted with a structured
system message and asked to return one of the four labels as JSON.

Design
------
* **Lazy client creation**: the ``MistralAI`` client is created on first
  call so that import succeeds without an API key set.
* **JSON-mode output**: uses Mistral's ``response_format`` to guarantee
  a parseable JSON reply.
* **Async batch**: sends concurrent requests bounded by a semaphore
  (default concurrency = 4) to avoid rate-limiting.
* **Graceful degradation**: parse failures fall back to ``NEUTRAL``.

Optional dependency: ``mistralai``.  A clear ``ImportError`` is raised
when the package is missing.

Label mapping
-------------
The prompt instructs Mistral to return exactly one of::

    "entailment" | "neutral" | "contradiction" | "partial_conflict"
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

from ragguard_core.backends.nli import NLIBackend, NLILabel, NLIPrediction
from ragguard_core.config import Settings

if TYPE_CHECKING:
    pass

logger = logging.getLogger("ragguard.concord.nli.mistral")

_SYSTEM_PROMPT = """\
You are an NLI classifier. Given a PREMISE and a HYPOTHESIS, \
classify their relationship.

Return ONLY valid JSON with this exact schema:
{"label": "<label>", "score": <float 0-1>, "reasoning": "<brief explanation>"}

Where <label> is EXACTLY one of:
- "entailment"    : hypothesis is clearly supported by premise
- "neutral"       : hypothesis is neither supported nor contradicted
- "contradiction" : hypothesis clearly contradicts premise
- "partial_conflict": hypothesis partially conflicts
  (some agreement, some contradiction)
"""

_LABEL_MAP: dict[str, NLILabel] = {
    "entailment": NLILabel.ENTAILMENT,
    "neutral": NLILabel.NEUTRAL,
    "contradiction": NLILabel.CONTRADICTION,
    # partial_conflict maps to CONTRADICTION as the closest standard label
    "partial_conflict": NLILabel.CONTRADICTION,
}


class MistralBackend(NLIBackend):
    """NLI backend powered by Mistral AI chat completions.

    Parameters
    ----------
    model:
        Mistral model identifier.  Defaults to ``"mistral-small-latest"``.
    concurrency:
        Maximum concurrent API calls for batch inference.  Default 4.
    settings:
        Optional :class:`~ragguard_core.config.Settings`.  Used to read
        ``mistral_api_key``.  Constructed from env when omitted.
    temperature:
        Sampling temperature.  Use 0.0 for deterministic output.

    Examples
    --------
    >>> backend = MistralBackend()
    >>> pred = await backend.predict("Paris is in France.", "Paris is in Germany.")
    >>> pred.label
    <NLILabel.CONTRADICTION: 'contradiction'>
    """

    def __init__(
        self,
        model: str = "mistral-small-latest",
        concurrency: int = 4,
        settings: Settings | None = None,
        temperature: float = 0.0,
    ) -> None:
        """Initialise without creating the Mistral client (lazy)."""
        self._model = model
        self._concurrency = concurrency
        self._settings = settings or Settings()
        self._temperature = temperature
        self._client: Any | None = None
        logger.info(
            "MistralBackend configured model=%s concurrency=%d (not yet loaded)",
            model,
            concurrency,
        )

    # ------------------------------------------------------------------
    # Lazy client
    # ------------------------------------------------------------------

    def _get_client(self) -> Any:
        """Return (and lazily create) the Mistral API client."""
        if self._client is not None:
            return self._client
        try:
            from mistralai.client import Mistral  # noqa: PLC0415
        except ImportError as exc:
            msg = (
                "MistralBackend requires 'mistralai'. "
                "Install with: pip install ragguard-concord[mistral]"
            )
            raise ImportError(msg) from exc
        self._client = Mistral(api_key=self._settings.mistral_api_key)
        logger.info("Mistral client created model=%s", self._model)
        return self._client

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    async def _call_api(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Call the Mistral API for a single pair."""
        client = self._get_client()
        user_msg = (
            f"PREMISE: {premise}\n\nHYPOTHESIS: {hypothesis}"
        )
        response = await client.chat.complete_async(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=self._temperature,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        return self._parse(raw, premise, hypothesis)

    @staticmethod
    def _parse(raw: str, premise: str, hypothesis: str) -> NLIPrediction:
        """Parse a JSON response string into an :class:`NLIPrediction`."""
        try:
            obj: dict[str, Any] = json.loads(raw)
            label_str = str(obj.get("label", "neutral")).lower().strip()
            label = _LABEL_MAP.get(label_str, NLILabel.NEUTRAL)
            score = float(obj.get("score", 0.5))
            score = max(0.0, min(1.0, score))
        except (json.JSONDecodeError, ValueError, TypeError):
            logger.warning(
                "MistralBackend failed to parse response=%r; defaulting to NEUTRAL",
                raw[:200],
            )
            label = NLILabel.NEUTRAL
            score = 0.5
        return NLIPrediction(
            label=label,
            score=score,
            premise=premise,
            hypothesis=hypothesis,
        )

    # ------------------------------------------------------------------
    # NLIBackend implementation
    # ------------------------------------------------------------------

    async def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        """Run NLI inference via Mistral API for a single pair.

        Parameters
        ----------
        premise:
            Grounding text.
        hypothesis:
            Claim to classify.

        Returns
        -------
        NLIPrediction
            Predicted label and confidence.
        """
        return await self._call_api(premise, hypothesis)

    async def predict_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[NLIPrediction]:
        """Run concurrent NLI inference via Mistral API.

        Uses a semaphore to limit concurrent requests to ``self._concurrency``.

        Parameters
        ----------
        pairs:
            List of ``(premise, hypothesis)`` tuples.

        Returns
        -------
        list[NLIPrediction]
            Predictions in the same order as *pairs*.
        """
        if not pairs:
            return []
        sem = asyncio.Semaphore(self._concurrency)

        async def _bounded(p: str, h: str) -> NLIPrediction:
            async with sem:
                return await self._call_api(p, h)

        tasks = [asyncio.create_task(_bounded(p, h)) for p, h in pairs]
        return list(await asyncio.gather(*tasks))

    async def health(self) -> bool:
        """Return ``True`` if the Mistral client can be constructed.

        Does **not** make a live API call — only checks that the client
        instantiates without error.

        Returns
        -------
        bool
            ``True`` when the client is ready.
        """
        try:
            self._get_client()
            return True
        except Exception:  # noqa: BLE001
            return False
