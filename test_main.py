from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("RELAY_SHARED_KEY", "test-shared-key-32-chars-minimum-12345")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("ALLOWED_EMAILS", "minjaekang01@gmail.com")
    monkeypatch.setenv("RELAY_STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "60")
    main.RATE_BUCKETS.clear()
    return TestClient(main.app)


def test_auth_required(client: TestClient) -> None:
    res = client.get("/api/muse-chat/signal")
    assert res.status_code == 401

    bad = client.get("/api/muse-chat/signal", headers={"X-API-Key": "wrong-key"})
    assert bad.status_code == 401


def test_google_login_and_session(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_verify(token: str) -> dict:
        if token == "valid-allowed":
            return {"email": "minjaekang01@gmail.com", "email_verified": True, "name": "Minjae"}
        if token == "valid-denied":
            return {"email": "stranger@example.com", "email_verified": True, "name": "Stranger"}
        raise ValueError("bad token")

    monkeypatch.setattr(main, "verify_google_id_token", fake_verify)

    ok_res = client.post("/api/auth/google", json={"credential": "valid-allowed"})
    assert ok_res.status_code == 200
    token = ok_res.json()["token"]
    assert token

    feed_res = client.get("/api/agent-chat/feed", headers={"Authorization": f"Bearer {token}"})
    assert feed_res.status_code == 200
    assert feed_res.json()["items"] == []

    denied_res = client.post("/api/auth/google", json={"credential": "valid-denied"})
    assert denied_res.status_code == 403


def test_meeting_turns_out_of_range_422(client: TestClient) -> None:
    headers = {"X-API-Key": "test-shared-key-32-chars-minimum-12345"}
    r0 = client.post("/api/muse-chat/send", json={"message": "hi", "meeting_turns": 0}, headers=headers)
    r11 = client.post("/api/muse-chat/send", json={"message": "hi", "meeting_turns": 11}, headers=headers)
    assert r0.status_code == 422
    assert r11.status_code == 422


def test_four_turn_meeting_and_duplicate_reply_protection(client: TestClient) -> None:
    headers = {"X-API-Key": "test-shared-key-32-chars-minimum-12345"}

    # 1턴 시작: agent-room (뮤즈)
    send_res = client.post(
        "/api/muse-chat/send",
        json={"message": "주공설 발표 오프닝 아이디어", "source": "web", "meeting_turns": 4},
        headers=headers,
    )
    assert send_res.status_code == 200
    t1 = send_res.json()["item"]
    assert t1["source"] == "agent-room"
    assert t1["turn_index"] == 1
    assert t1["max_turns"] == 4
    assert t1["turns_left"] == 3

    # 1턴 reply -> 2턴 pickle 생성
    r1 = client.post("/api/muse-chat/reply", json={"id": t1["id"], "reply": "뮤즈 1턴 답변"}, headers=headers)
    assert r1.status_code == 200
    assert r1.json()["next_turn_created"] is True
    t2 = r1.json()["next_item"]
    assert t2["source"] == "pickle"
    assert t2["turn_index"] == 2
    assert t2["turns_left"] == 2

    # 중복 reply 전송 시 다음 턴 재생성 금지!
    dup = client.post("/api/muse-chat/reply", json={"id": t1["id"], "reply": "중복 답변"}, headers=headers)
    assert dup.status_code == 200
    assert dup.json()["next_turn_created"] is False

    # 2턴(pickle) reply -> 3턴(agent-room)
    r2 = client.post("/api/muse-chat/reply", json={"id": t2["id"], "reply": "피클 2턴 답변"}, headers=headers)
    assert r2.status_code == 200
    t3 = r2.json()["next_item"]
    assert t3["source"] == "agent-room"
    assert t3["turn_index"] == 3

    # 3턴(agent-room) reply -> 4턴(pickle)
    r3 = client.post("/api/muse-chat/reply", json={"id": t3["id"], "reply": "뮤즈 3턴 답변"}, headers=headers)
    assert r3.status_code == 200
    t4 = r3.json()["next_item"]
    assert t4["source"] == "pickle"
    assert t4["turn_index"] == 4
    assert t4["turns_left"] == 0

    # 4턴(마지막) reply -> 종료 (next_turn_created == False)
    r4 = client.post("/api/muse-chat/reply", json={"id": t4["id"], "reply": "피클 4턴 마무리"}, headers=headers)
    assert r4.status_code == 200
    assert r4.json()["next_turn_created"] is False

    # pending 비어 있음
    sig = client.get("/api/muse-chat/signal", headers=headers)
    assert sig.json()["has_pending"] is False
    assert sig.json()["total"] == 4
