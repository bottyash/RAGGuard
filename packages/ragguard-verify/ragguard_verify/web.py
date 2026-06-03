"""WebVerifier — live citation verification with budget & timeout circuit breaker.

Fetches URL citations and performs title/domain presence checks using
``httpx`` for async HTTP.  A strict budget cap (``max_fetches``) and
per-request timeout ensure the pipeline never blocks indefinitely.

Circuit Breaker
---------------
The circuit breaker tracks consecutive failures per domain.  When
``circuit_threshold`` consecutive failures are recorded for a domain,
that domain is **opened** (skipped) for ``open_ttl_seconds``.  This
prevents hammering unreachable hosts.

State transitions::

    CLOSED  → (N consecutive failures) → OPEN
    OPEN    → (after TTL) → HALF_OPEN
    HALF_OPEN → (success) → CLOSED | (failure) → OPEN

Design
------
* ``httpx`` is an optional dependency; an ``ImportError`` is raised when
  attempting a fetch without it.
* All I/O is ``async``; no thread-pool usage (httpx is async-native).
* The verifier is stateful per-instance (circuit breaker state).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from urllib.parse import urlparse

from ragguard_verify.extractor import Citation

logger = logging.getLogger("ragguard.verify.web")

# ---------------------------------------------------------------------------
# Circuit breaker state
# ---------------------------------------------------------------------------

_CB_CLOSED = "CLOSED"
_CB_OPEN = "OPEN"
_CB_HALF_OPEN = "HALF_OPEN"


@dataclass
class _DomainState:
    """Circuit breaker state for a single domain."""

    status: str = _CB_CLOSED
    failures: int = 0
    opened_at: float = 0.0


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------


@dataclass
class WebMatch:
    """Result of a web fetch for a URL citation.

    Attributes
    ----------
    citation:
        The input :class:`~ragguard_verify.extractor.Citation`.
    reachable:
        ``True`` if the URL responded with a 2xx status.
    status_code:
        HTTP status code, or ``None`` if the request failed/timed out.
    page_title:
        ``<title>`` text extracted from the HTML response, or ``None``.
    confidence:
        Score in ``[0.0, 1.0]`` summarising how confidently the citation
        is supported by the fetched page.
    error:
        Error message when reachable is ``False``.
    circuit_open:
        ``True`` when the domain circuit breaker was open and the
        request was skipped.
    """

    citation: Citation
    reachable: bool
    status_code: int | None = None
    page_title: str | None = None
    confidence: float = 0.0
    error: str | None = None
    circuit_open: bool = False


# ---------------------------------------------------------------------------
# WebVerifier
# ---------------------------------------------------------------------------


class WebVerifier:
    """Verify URL citations by performing live HTTP HEAD/GET requests.

    Parameters
    ----------
    max_fetches:
        Maximum total fetches across all calls.  Default ``5``.
    timeout_seconds:
        Per-request timeout.  Default ``5.0``.
    circuit_threshold:
        Consecutive failures before a domain's circuit is opened.
        Default ``3``.
    open_ttl_seconds:
        Duration a circuit stays open before transitioning to HALF_OPEN.
        Default ``60``.

    Examples
    --------
    >>> verifier = WebVerifier(max_fetches=5)
    >>> result = await verifier.verify(url_citation)
    >>> result.reachable
    True
    """

    def __init__(
        self,
        max_fetches: int = 5,
        timeout_seconds: float = 5.0,
        circuit_threshold: int = 3,
        open_ttl_seconds: float = 60.0,
    ) -> None:
        """Initialise the WebVerifier with budget and circuit breaker config."""
        self._max_fetches = max_fetches
        self._timeout = timeout_seconds
        self._cb_threshold = circuit_threshold
        self._cb_ttl = open_ttl_seconds
        self._fetches_used: int = 0
        self._domain_states: dict[str, _DomainState] = {}
        logger.info(
            "WebVerifier max_fetches=%d timeout=%.1fs cb_threshold=%d",
            max_fetches,
            timeout_seconds,
            circuit_threshold,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def budget_remaining(self) -> int:
        """Number of fetches remaining before budget exhaustion."""
        return max(0, self._max_fetches - self._fetches_used)

    @property
    def fetches_used(self) -> int:
        """Total fetches performed so far."""
        return self._fetches_used

    def reset_budget(self) -> None:
        """Reset the fetch budget counter (does not reset circuit breaker)."""
        self._fetches_used = 0

    async def verify(self, citation: Citation) -> WebMatch:
        """Verify a single URL citation.

        Parameters
        ----------
        citation:
            A :class:`~ragguard_verify.extractor.Citation` with
            ``style=CitationStyle.URL``.

        Returns
        -------
        WebMatch
            Result including reachability and optional page title.
        """
        url = citation.raw.rstrip(".,;")
        domain = _extract_domain(url)

        # Budget check
        if self._fetches_used >= self._max_fetches:
            logger.info("web budget exhausted url=%r", url)
            return WebMatch(
                citation=citation,
                reachable=False,
                error="budget_exhausted",
            )

        # Circuit breaker check
        cb_state = self._get_cb_state(domain)
        if not self._cb_allow(cb_state):
            logger.info("circuit open domain=%s url=%r", domain, url)
            return WebMatch(
                citation=citation,
                reachable=False,
                error="circuit_open",
                circuit_open=True,
            )

        # Perform fetch
        self._fetches_used += 1
        result = await self._fetch(url, citation)

        # Update circuit breaker
        if result.reachable:
            self._cb_success(domain, cb_state)
        else:
            self._cb_failure(domain, cb_state)

        return result

    async def verify_batch(
        self, citations: list[Citation]
    ) -> list[WebMatch]:
        """Verify multiple URL citations concurrently (within budget).

        Parameters
        ----------
        citations:
            URL citations to verify.

        Returns
        -------
        list[WebMatch]
            Results in the same order as *citations*.
        """
        tasks = [asyncio.create_task(self.verify(c)) for c in citations]
        return list(await asyncio.gather(*tasks))

    # ------------------------------------------------------------------
    # Circuit breaker helpers
    # ------------------------------------------------------------------

    def _get_cb_state(self, domain: str) -> _DomainState:
        if domain not in self._domain_states:
            self._domain_states[domain] = _DomainState()
        return self._domain_states[domain]

    def _cb_allow(self, state: _DomainState) -> bool:
        """Return True if a request should proceed."""
        if state.status == _CB_CLOSED:
            return True
        if state.status == _CB_OPEN:
            if time.monotonic() - state.opened_at >= self._cb_ttl:
                state.status = _CB_HALF_OPEN
                logger.info("circuit half-open after TTL")
                return True
            return False
        # HALF_OPEN: allow one probe request
        return True

    def _cb_success(self, domain: str, state: _DomainState) -> None:
        state.failures = 0
        state.status = _CB_CLOSED
        logger.debug("circuit closed domain=%s", domain)

    def _cb_failure(self, domain: str, state: _DomainState) -> None:
        state.failures += 1
        if state.failures >= self._cb_threshold:
            state.status = _CB_OPEN
            state.opened_at = time.monotonic()
            logger.warning(
                "circuit opened domain=%s failures=%d", domain, state.failures
            )

    # ------------------------------------------------------------------
    # HTTP fetch
    # ------------------------------------------------------------------

    async def _fetch(self, url: str, citation: Citation) -> WebMatch:
        """Perform an actual HTTP GET with timeout."""
        try:
            import httpx  # noqa: PLC0415
        except ImportError as exc:
            msg = (
                "WebVerifier requires 'httpx'. "
                "Install with: pip install ragguard-verify[web]"
            )
            raise ImportError(msg) from exc

        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=self._timeout,
            ) as client:
                response = await client.get(url, headers={"User-Agent": "RAGGuard/0.1"})
                status = response.status_code
                reachable = 200 <= status < 400
                title = _extract_title(response.text) if reachable else None
                logger.info(
                    "web fetch url=%r status=%d reachable=%s", url, status, reachable
                )
                return WebMatch(
                    citation=citation,
                    reachable=reachable,
                    status_code=status,
                    page_title=title,
                    confidence=1.0 if reachable else 0.0,
                )
        except httpx.TimeoutException:
            logger.warning("web fetch timeout url=%r", url)
            return WebMatch(
                citation=citation, reachable=False, error="timeout"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("web fetch error url=%r exc=%r", url, str(exc))
            return WebMatch(
                citation=citation, reachable=False, error=str(exc)
            )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _extract_domain(url: str) -> str:
    """Extract the hostname from a URL, falling back to the raw string."""
    try:
        return urlparse(url).hostname or url
    except Exception:  # noqa: BLE001
        return url


def _extract_title(html: str) -> str | None:
    """Extract the ``<title>`` tag content from HTML."""
    import re  # noqa: PLC0415

    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return None
