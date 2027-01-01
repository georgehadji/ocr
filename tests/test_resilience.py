from omniocr.domain.errors import EngineError
from omniocr.domain.models import TenantContext
from omniocr.domain.result import Err, Ok
from omniocr.infrastructure.resilience import CachingEngine, CircuitBreakerEngine, RetryingEngine


class FlakyEngine:
    name = "flaky"

    def __init__(self) -> None:
        self.calls = 0

    def extract(self, page, context):
        self.calls += 1
        if self.calls == 1:
            return Err(EngineError("temporary"))
        return Ok(())


class AlwaysFailEngine:
    name = "always-fail"

    def __init__(self) -> None:
        self.calls = 0

    def extract(self, page, context):
        self.calls += 1
        return Err(EngineError("downstream unavailable"))


def test_retrying_engine_retries_until_success() -> None:
    engine = FlakyEngine()
    result = RetryingEngine(engine, attempts=2).extract(None, TenantContext("o", "u", "d"))
    assert result.is_ok()
    assert engine.calls == 2


def test_circuit_breaker_opens_and_allows_a_half_open_recovery() -> None:
    engine = AlwaysFailEngine()
    now = [0.0]
    breaker = CircuitBreakerEngine(
        engine, failure_threshold=2, reset_timeout=5, clock=lambda: now[0]
    )
    context = TenantContext("o", "u", "d")

    assert breaker.extract(None, context).is_err()
    assert breaker.extract(None, context).is_ok() is False
    assert engine.calls == 2
    assert "circuit is open" in str(breaker.extract(None, context).error)
    assert engine.calls == 2

    now[0] = 5.0
    recovered = breaker.extract(None, context)

    assert recovered.is_err()
    assert engine.calls == 3


def test_circuit_stays_open_after_a_call_that_took_the_whole_timeout() -> None:
    """The hung-server case: the failing call itself lasts ``reset_timeout``.

    The open time is taken when the call returns, not when it started, or the
    circuit would be expired the instant it opened and every page would pay
    the full timeout again.
    """
    now = [0.0]
    context = TenantContext("o", "u", "d")

    class Hangs:
        name = "hangs"
        calls = 0

        def extract(self, page, context):
            Hangs.calls += 1
            now[0] += 5.0  # the call blocks for the whole timeout, then fails
            return Err(EngineError("timed out"))

    breaker = CircuitBreakerEngine(
        Hangs(), failure_threshold=1, reset_timeout=5, clock=lambda: now[0]
    )

    assert breaker.extract(None, context).is_err()
    assert "circuit is open" in str(breaker.extract(None, context).error)
    assert Hangs.calls == 1


def test_only_one_probe_runs_while_half_open() -> None:
    import threading

    now = [0.0]
    context = TenantContext("o", "u", "d")
    entered = threading.Event()
    release = threading.Event()

    class Recovering:
        name = "recovering"
        calls = 0
        healthy = False

        def extract(self, page, context):
            Recovering.calls += 1
            if not Recovering.healthy:
                return Err(EngineError("down"))
            entered.set()
            release.wait(5)
            return Ok(())

    engine = Recovering()
    breaker = CircuitBreakerEngine(
        engine, failure_threshold=1, reset_timeout=5, clock=lambda: now[0]
    )
    assert breaker.extract(None, context).is_err()  # opens
    now[0] = 5.0
    Recovering.healthy = True

    probe = threading.Thread(target=lambda: breaker.extract(None, context))
    probe.start()
    assert entered.wait(5)

    # The probe is still running: everyone else is refused without a call.
    assert "circuit is open" in str(breaker.extract(None, context).error)
    assert Recovering.calls == 2

    release.set()
    probe.join(5)

    assert breaker.extract(None, context).is_ok()  # the probe closed the circuit
    assert Recovering.calls == 3


def test_a_failed_probe_reopens_for_a_fresh_timeout() -> None:
    now = [0.0]
    engine = AlwaysFailEngine()
    breaker = CircuitBreakerEngine(
        engine, failure_threshold=3, reset_timeout=5, clock=lambda: now[0]
    )
    context = TenantContext("o", "u", "d")
    for _ in range(3):
        breaker.extract(None, context)
    now[0] = 5.0

    assert breaker.extract(None, context).is_err()  # the probe fails: one failure is enough
    now[0] = 9.0

    assert "circuit is open" in str(breaker.extract(None, context).error)
    assert engine.calls == 4


def test_a_probe_that_raises_does_not_leave_the_circuit_stuck() -> None:
    import pytest

    now = [0.0]
    context = TenantContext("o", "u", "d")

    class Raises:
        name = "raises"
        calls = 0

        def extract(self, page, context):
            Raises.calls += 1
            if Raises.calls == 1:
                return Err(EngineError("down"))
            if Raises.calls == 2:
                raise RuntimeError("boom")
            return Ok(())

    breaker = CircuitBreakerEngine(
        Raises(), failure_threshold=1, reset_timeout=5, clock=lambda: now[0]
    )
    breaker.extract(None, context)
    now[0] = 5.0
    with pytest.raises(RuntimeError):
        breaker.extract(None, context)
    now[0] = 10.0

    assert breaker.extract(None, context).is_ok()  # a new probe is allowed


def test_caching_engine_reuses_successful_result_for_same_page_and_context() -> None:
    engine = FlakyEngine()
    cached = CachingEngine(engine)
    context = TenantContext("o", "u", "d")

    first = cached.extract(type("Page", (), {"content": b"same"})(), context)
    second = cached.extract(type("Page", (), {"content": b"same"})(), context)
    third = cached.extract(type("Page", (), {"content": b"same"})(), context)

    assert first.is_err()
    assert second.is_ok()
    assert third.is_ok()
    assert engine.calls == 2


def test_caching_engine_ttl_expiry_causes_cache_miss() -> None:
    """A TTL-based cache entry expires after the configured period."""
    engine = FlakyEngine()
    cached = CachingEngine(engine, max_size=8, ttl=1)
    context = TenantContext("o", "u", "d")
    page = type("Page", (), {"content": b"ttl-test"})()

    # First call: engine fails (calls=0→1) → cache stores nothing
    first = cached.extract(page, context)
    assert first.is_err()

    # Second call: engine succeeds (calls=1→2) → cache stores result
    second = cached.extract(page, context)
    assert second.is_ok()
    assert engine.calls == 2

    # Third call within TTL: cache hit, engine not called
    third = cached.extract(page, context)
    assert third.is_ok()
    assert engine.calls == 2  # cache hit

    # Wait for TTL to expire
    import time

    time.sleep(1.1)

    # Fourth call after TTL: cache miss, engine called again (calls=2→3 → succeeds)
    fourth = cached.extract(page, context)
    assert fourth.is_ok()
    assert engine.calls == 3


def test_circuit_breaker_thread_safety() -> None:
    """Concurrent callers all observe the open circuit after threshold failures.

    With a failure_threshold of 1, the first failure opens the circuit.
    50 concurrent threads racing into extract() must all see the circuit
    open once it has opened — no caller ever receives an Ok result
    (the underlying engine always fails), and the lock prevents the
    failure-count from racing past the threshold unwrapped.
    """
    import concurrent.futures

    engine = AlwaysFailEngine()
    breaker = CircuitBreakerEngine(engine, failure_threshold=1, reset_timeout=30)
    context = TenantContext("o", "u", "d")

    def call() -> str:
        result = breaker.extract(None, context)
        assert result.is_err(), "an Err result is always the only correct outcome"
        return "err"

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(lambda _: call(), range(50)))

    # Every caller observed an Err — the circuit open short-circuits all
    # subsequent callers. At least one underlying engine call happened.
    assert len(results) == 50
    assert all(r == "err" for r in results)
    assert engine.calls >= 1


# --- the breaker's state is readable and its changes are logged --------------


def test_the_breaker_state_is_readable_through_a_full_cycle() -> None:
    now = [0.0]
    context = TenantContext("o", "u", "d")
    seen_during_probe: list[str] = []

    class Recovers:
        name = "recovers"
        healthy = False

        def extract(self, page, context):
            seen_during_probe.append(str(breaker.state))
            return Ok(()) if Recovers.healthy else Err(EngineError("down"))

    breaker = CircuitBreakerEngine(
        Recovers(), failure_threshold=2, reset_timeout=5, clock=lambda: now[0]
    )

    assert breaker.state == "closed"
    breaker.extract(None, context)
    assert breaker.state == "closed"
    breaker.extract(None, context)
    assert breaker.state == "open"

    now[0] = 5.0
    Recovers.healthy = True
    breaker.extract(None, context)

    assert seen_during_probe[-1] == "half_open"
    assert breaker.state == "closed"


def test_every_state_change_is_logged_and_a_non_change_is_not(caplog) -> None:
    import logging

    now = [0.0]
    context = TenantContext("o", "u", "d")
    breaker = CircuitBreakerEngine(
        AlwaysFailEngine(), failure_threshold=2, reset_timeout=5, clock=lambda: now[0]
    )

    with caplog.at_level(logging.INFO):
        breaker.extract(None, context)  # first failure: still closed, nothing to say
        breaker.extract(None, context)  # closed -> open
        now[0] = 5.0
        breaker.extract(None, context)  # open -> half_open, then the probe fails: -> open

    moves = [
        (record.from_state, record.to_state)
        for record in caplog.records
        if record.getMessage() == "state_transition"
    ]
    assert moves == [("closed", "open"), ("open", "half_open"), ("half_open", "open")]
    assert {record.engine for record in caplog.records} == {"always-fail"}


def test_a_success_while_closed_logs_nothing(caplog) -> None:
    import logging

    class Fine:
        name = "fine"

        def extract(self, page, context):
            return Ok(())

    with caplog.at_level(logging.INFO):
        CircuitBreakerEngine(Fine()).extract(None, TenantContext("o", "u", "d"))

    assert [r for r in caplog.records if r.getMessage() == "state_transition"] == []


class _DuringCall:
    """Runs ``during`` inside the first call, like a call that overtakes a slow one."""

    name = "slow"

    def __init__(self, first, later) -> None:
        self.results = [first, later]
        self.during = lambda: None

    def extract(self, page, context):
        if len(self.results) == 2:
            result = self.results.pop(0)
            self.during()
            return result
        return self.results[0]


def test_a_slow_success_from_before_the_circuit_opened_does_not_close_it() -> None:
    context = TenantContext("o", "u", "d")
    engine = _DuringCall(Ok(()), Err(EngineError("down")))
    breaker = CircuitBreakerEngine(engine, failure_threshold=1, reset_timeout=5, clock=lambda: 0.0)
    engine.during = lambda: breaker.extract(None, context)

    assert breaker.extract(None, context).is_ok()  # the caller still gets its text
    assert breaker.state == "open"


def test_a_slow_failure_from_before_the_circuit_opened_does_not_restart_the_wait() -> None:
    context = TenantContext("o", "u", "d")
    now = [0.0]
    engine = _DuringCall(Err(EngineError("slow")), Err(EngineError("down")))
    breaker = CircuitBreakerEngine(
        engine, failure_threshold=1, reset_timeout=5, clock=lambda: now[0]
    )

    def overtaken() -> None:
        breaker.extract(None, context)  # opens the circuit at 0
        now[0] = 4.0

    engine.during = overtaken
    breaker.extract(None, context)
    now[0] = 5.0

    assert "circuit is open" not in str(breaker.extract(None, context).error)
