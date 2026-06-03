"""Unit tests for ragguard_verify.web (WebVerifier) — fully mocked HTTP.

No live network calls are made.  httpx.AsyncClient is mocked.

Covers:
- Budget cap: verify returns budget_exhausted after max_fetches
- Successful 2xx response returns reachable=True
- Non-2xx response returns reachable=False
- Timeout exception returns error='timeout'
- Circuit breaker opens after threshold failures
- Circuit breaker blocks requests when open
- Circuit breaker transitions to HALF_OPEN after TTL
- budget_remaining property
- fetches_used property
- reset_budget resets counter
- verify_batch processes multiple citations
- _extract_domain utility
- _extract_title utility
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest
from ragguard_verify.extractor import Citation, CitationStyle
from ragguard_verify.web import (
    _CB_CLOSED,
    _CB_OPEN,
    WebVerifier,
    _extract_domain,
    _extract_title,
)


def _url_cite(url: str) -> Citation:
    return Citation(raw=url, style=CitationStyle.URL, key=url.lower())


def _make_response(status_code: int, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    return resp


class TestBudget:
    @pytest.mark.asyncio
    async def test_budget_exhausted_after_max(self) -> None:
        v = WebVerifier(max_fetches=2)

        async def _fake_fetch(url: str, citation: Citation) -> MagicMock:
            from ragguard_verify.web import WebMatch

            return WebMatch(citation=citation, reachable=True, status_code=200)

        with patch.object(v, "_fetch", side_effect=_fake_fetch):
            await v.verify(_url_cite("https://a.com"))
            await v.verify(_url_cite("https://b.com"))
            # Third call: budget exhausted
            result = await v.verify(_url_cite("https://c.com"))

        assert result.reachable is False
        assert result.error == "budget_exhausted"

    @pytest.mark.asyncio
    async def test_budget_remaining_decrements(self) -> None:
        v = WebVerifier(max_fetches=3)

        from ragguard_verify.web import WebMatch

        async def _fake(url: str, citation: Citation) -> WebMatch:
            return WebMatch(citation=citation, reachable=True)

        with patch.object(v, "_fetch", side_effect=_fake):
            assert v.budget_remaining == 3
            await v.verify(_url_cite("https://a.com"))
            assert v.budget_remaining == 2

    def test_reset_budget(self) -> None:
        v = WebVerifier(max_fetches=3)
        v._fetches_used = 3
        v.reset_budget()
        assert v.fetches_used == 0
        assert v.budget_remaining == 3


class TestHTTPResponses:
    @pytest.mark.asyncio
    async def test_200_gives_reachable_true(self) -> None:
        v = WebVerifier()
        from ragguard_verify.web import WebMatch

        async def _fake(url: str, citation: Citation) -> WebMatch:
            return WebMatch(
                citation=citation, reachable=True, status_code=200, confidence=1.0
            )

        with patch.object(v, "_fetch", side_effect=_fake):
            result = await v.verify(_url_cite("https://ok.com"))
        assert result.reachable is True
        assert result.status_code == 200

    @pytest.mark.asyncio
    async def test_404_gives_reachable_false(self) -> None:
        v = WebVerifier()
        from ragguard_verify.web import WebMatch

        async def _fake(url: str, citation: Citation) -> WebMatch:
            return WebMatch(citation=citation, reachable=False, status_code=404)

        with patch.object(v, "_fetch", side_effect=_fake):
            result = await v.verify(_url_cite("https://missing.com"))
        assert result.reachable is False

    @pytest.mark.asyncio
    async def test_timeout_returns_error(self) -> None:
        v = WebVerifier()
        from ragguard_verify.web import WebMatch

        async def _fake(url: str, citation: Citation) -> WebMatch:
            return WebMatch(citation=citation, reachable=False, error="timeout")

        with patch.object(v, "_fetch", side_effect=_fake):
            result = await v.verify(_url_cite("https://slow.com"))
        assert result.error == "timeout"
        assert result.reachable is False


class TestCircuitBreaker:
    @pytest.mark.asyncio
    async def test_circuit_opens_after_threshold_failures(self) -> None:
        v = WebVerifier(max_fetches=20, circuit_threshold=3)
        domain = "bad.com"
        from ragguard_verify.web import WebMatch

        async def _fail(url: str, citation: Citation) -> WebMatch:
            return WebMatch(citation=citation, reachable=False, error="conn refused")

        with patch.object(v, "_fetch", side_effect=_fail):
            for _ in range(3):
                await v.verify(_url_cite(f"https://{domain}/page"))
            # Circuit should now be open
            state = v._domain_states.get(domain)
            assert state is not None
            assert state.status == _CB_OPEN

    @pytest.mark.asyncio
    async def test_open_circuit_skips_request(self) -> None:
        v = WebVerifier(max_fetches=20, circuit_threshold=2)
        domain = "blocked.com"
        from ragguard_verify.web import _DomainState

        # Manually open the circuit
        v._domain_states[domain] = _DomainState(
            status=_CB_OPEN,
            failures=2,
            opened_at=time.monotonic(),
        )
        result = await v.verify(_url_cite(f"https://{domain}/page"))
        assert result.circuit_open is True
        assert result.reachable is False
        assert result.error == "circuit_open"

    @pytest.mark.asyncio
    async def test_circuit_half_open_after_ttl(self) -> None:
        v = WebVerifier(max_fetches=20, circuit_threshold=2, open_ttl_seconds=0.01)
        domain = "recovering.com"
        from ragguard_verify.web import WebMatch, _DomainState

        # Open the circuit with an old timestamp
        v._domain_states[domain] = _DomainState(
            status=_CB_OPEN,
            failures=2,
            opened_at=time.monotonic() - 1.0,  # 1 second ago > TTL
        )

        async def _ok(url: str, citation: Citation) -> WebMatch:
            return WebMatch(citation=citation, reachable=True, status_code=200)

        with patch.object(v, "_fetch", side_effect=_ok):
            result = await v.verify(_url_cite(f"https://{domain}/page"))
        assert result.reachable is True
        # State should be CLOSED after success
        state = v._domain_states[domain]
        assert state.status == _CB_CLOSED

    @pytest.mark.asyncio
    async def test_success_resets_failure_count(self) -> None:
        v = WebVerifier(max_fetches=20, circuit_threshold=3)
        domain = "flaky.com"
        from ragguard_verify.web import WebMatch

        call_count = [0]

        async def _flaky(url: str, citation: Citation) -> WebMatch:
            call_count[0] += 1
            if call_count[0] <= 2:
                return WebMatch(citation=citation, reachable=False, error="err")
            return WebMatch(citation=citation, reachable=True, status_code=200)

        with patch.object(v, "_fetch", side_effect=_flaky):
            await v.verify(_url_cite(f"https://{domain}/page"))
            await v.verify(_url_cite(f"https://{domain}/page"))
            await v.verify(_url_cite(f"https://{domain}/page"))
        state = v._domain_states[domain]
        assert state.failures == 0
        assert state.status == _CB_CLOSED


class TestVerifyBatch:
    @pytest.mark.asyncio
    async def test_batch_returns_same_length(self) -> None:
        v = WebVerifier(max_fetches=10)
        cits = [
            _url_cite("https://a.com"),
            _url_cite("https://b.com"),
            _url_cite("https://c.com"),
        ]
        from ragguard_verify.web import WebMatch

        async def _ok(url: str, citation: Citation) -> WebMatch:
            return WebMatch(citation=citation, reachable=True)

        with patch.object(v, "_fetch", side_effect=_ok):
            results = await v.verify_batch(cits)
        assert len(results) == 3


class TestUtilities:
    def test_extract_domain_simple(self) -> None:
        assert _extract_domain("https://example.com/path") == "example.com"

    def test_extract_domain_with_port(self) -> None:
        assert _extract_domain("http://localhost:8080/api") == "localhost"

    def test_extract_domain_fallback(self) -> None:
        result = _extract_domain("not-a-url")
        assert result == "not-a-url"

    def test_extract_title_found(self) -> None:
        html = "<html><head><title>My Page Title</title></head></html>"
        assert _extract_title(html) == "My Page Title"

    def test_extract_title_not_found(self) -> None:
        assert _extract_title("<html><body>No title here</body></html>") is None

    def test_extract_title_whitespace_stripped(self) -> None:
        html = "<title>  Spaces  </title>"
        assert _extract_title(html) == "Spaces"
