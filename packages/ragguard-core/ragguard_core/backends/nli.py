"""NLIBackend — abstract base class for Natural Language Inference backends.

Concrete implementations wrap specific NLI models (e.g. DeBERTa-v3-base) and
must implement the ``predict`` method.  This design keeps the Concord engine
decoupled from the specific model runtime.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum


class NLILabel(StrEnum):
    """Possible NLI relationship labels.

    Attributes
    ----------
    ENTAILMENT:
        The hypothesis is entailed by the premise.
    NEUTRAL:
        The hypothesis is neither entailed nor contradicted.
    CONTRADICTION:
        The hypothesis contradicts the premise.
    """

    ENTAILMENT = "entailment"
    NEUTRAL = "neutral"
    CONTRADICTION = "contradiction"


class NLIPrediction:
    """Result of a single NLI inference call.

    Attributes
    ----------
    label:
        The predicted relationship label.
    score:
        Confidence score in ``[0.0, 1.0]`` for the predicted label.
    premise:
        The premise text used in the inference.
    hypothesis:
        The hypothesis text used in the inference.
    """

    __slots__ = ("label", "premise", "hypothesis", "score")

    def __init__(
        self,
        label: NLILabel,
        score: float,
        premise: str,
        hypothesis: str,
    ) -> None:
        """Initialise an NLIPrediction.

        Parameters
        ----------
        label:
            Predicted NLI label.
        score:
            Confidence in ``[0.0, 1.0]``.
        premise:
            Premise string.
        hypothesis:
            Hypothesis string.
        """
        self.label = label
        self.score = score
        self.premise = premise
        self.hypothesis = hypothesis

    def __repr__(self) -> str:
        """Return developer-friendly string representation."""
        return (
            f"NLIPrediction(label={self.label!r}, score={self.score:.4f})"
        )


class NLIBackend(ABC):
    """Abstract interface for NLI inference backends.

    Concrete subclasses wrap a specific model and device configuration.
    The Concord contradiction engine depends only on this interface.
    """

    @abstractmethod
    async def predict(
        self,
        premise: str,
        hypothesis: str,
    ) -> NLIPrediction:
        """Run NLI inference for a single premise–hypothesis pair.

        Parameters
        ----------
        premise:
            The grounding text (e.g. a retrieved chunk).
        hypothesis:
            The claim to evaluate against the premise.

        Returns
        -------
        NLIPrediction
            Predicted label and confidence score.
        """

    @abstractmethod
    async def predict_batch(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[NLIPrediction]:
        """Run NLI inference for a batch of premise–hypothesis pairs.

        Parameters
        ----------
        pairs:
            List of ``(premise, hypothesis)`` tuples.

        Returns
        -------
        list[NLIPrediction]
            One prediction per input pair, in the same order.
        """

    @abstractmethod
    async def health(self) -> bool:
        """Return ``True`` if the backend model is loaded and ready.

        Returns
        -------
        bool
            ``True`` when healthy.
        """
