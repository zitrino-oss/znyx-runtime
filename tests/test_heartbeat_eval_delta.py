"""Install heartbeat: evaluations are reported as a delta since the last accepted
ping, kept when a ping fails, and flushed by a final ping at shutdown.

Nothing here touches ~/.znyx: the install id and run count are stubbed, and the
receiver is a fake httpx.AsyncClient.
"""
import asyncio

import pytest

import znyx_runtime.heartbeat as hb_mod
import znyx_runtime.install_state as install_state


class FakeReceiver:
    """Stands in for httpx.AsyncClient; records payloads and answers `status`."""

    def __init__(self):
        self.payloads = []
        self.status = 200

    def client(self, *args, **kwargs):
        receiver = self

        class _Resp:
            status_code = receiver.status

        class _Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json=None, headers=None):
                receiver.payloads.append(json)
                return _Resp()

        return _Client()


@pytest.fixture()
def receiver(monkeypatch):
    import httpx

    fake = FakeReceiver()
    monkeypatch.setattr(httpx, "AsyncClient", fake.client)
    monkeypatch.delenv("ZNYX_AIRGAPPED", raising=False)
    monkeypatch.setattr(hb_mod, "heartbeat_endpoint", lambda: "https://telemetry.example/v1")
    monkeypatch.setattr(hb_mod, "get_install_id", lambda: "test-install-id")
    monkeypatch.setattr(install_state, "get_run_count", lambda: 3)
    # Single-worker instance: the local counter is the instance total.
    monkeypatch.setattr(hb_mod, "_instance_eval_count", lambda local: local)
    return fake


def heartbeat():
    return hb_mod.Heartbeat(enabled=True, mode="local")


def test_startup_ping_reports_zero_so_it_cannot_erase_a_stored_count(receiver):
    hb = heartbeat()
    asyncio.run(hb._send_ping())
    (ping,) = receiver.payloads
    assert ping["eval_delta"] == 0
    assert ping["eval_count"] == 0


def test_each_ping_reports_only_evaluations_since_the_last_accepted_one(receiver):
    hb = heartbeat()
    for _ in range(5):
        hb.increment_eval_count()
    asyncio.run(hb._send_ping())
    for _ in range(3):
        hb.increment_eval_count()
    asyncio.run(hb._send_ping())

    first, second = receiver.payloads
    assert (first["eval_delta"], first["eval_count"]) == (5, 5)
    # eval_count stays the process total for old receivers; eval_delta is new work.
    assert (second["eval_delta"], second["eval_count"]) == (3, 8)


def test_a_failed_ping_keeps_its_evaluations_for_the_next_one(receiver):
    hb = heartbeat()
    for _ in range(4):
        hb.increment_eval_count()
    receiver.status = 500
    asyncio.run(hb._send_ping())
    receiver.status = 200
    hb.increment_eval_count()
    asyncio.run(hb._send_ping())

    failed, retried = receiver.payloads
    assert failed["eval_delta"] == 4
    assert retried["eval_delta"] == 5


def test_a_network_error_keeps_its_evaluations_too(receiver, monkeypatch):
    import httpx

    hb = heartbeat()
    hb.increment_eval_count()
    hb.increment_eval_count()

    def boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "AsyncClient", boom)
    asyncio.run(hb._send_ping())
    monkeypatch.setattr(httpx, "AsyncClient", receiver.client)
    asyncio.run(hb._send_ping())
    assert receiver.payloads[-1]["eval_delta"] == 2


def test_stop_sends_a_final_ping_with_unreported_evaluations(receiver):
    hb = heartbeat()
    asyncio.run(hb._send_ping())  # startup ping
    for _ in range(7):
        hb.increment_eval_count()
    asyncio.run(hb.stop())

    startup, final = receiver.payloads
    assert startup["eval_delta"] == 0
    assert final["eval_delta"] == 7


def test_stop_sends_nothing_when_there_is_nothing_new(receiver):
    hb = heartbeat()
    hb.increment_eval_count()
    asyncio.run(hb._send_ping())
    asyncio.run(hb.stop())
    assert len(receiver.payloads) == 1


def test_stop_sends_nothing_when_disabled(receiver):
    hb = hb_mod.Heartbeat(enabled=False)
    hb.increment_eval_count()
    asyncio.run(hb.stop())
    assert receiver.payloads == []


def test_a_counter_that_went_backwards_reports_what_it_has_seen_since():
    hb = hb_mod.Heartbeat(enabled=False)
    hb._reported_eval_count = 100
    # e.g. a worker restarted and its counter began again from 0
    assert hb._pending_evals(30) == 30
    assert hb._pending_evals(130) == 30
