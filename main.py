from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import requests
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel, Field

MAX_ITEMS = 100
SESSION_TTL_SECONDS = 24 * 60 * 60
STATE_LOCK = threading.Lock()
RATE_LOCK = threading.Lock()
RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_shared_key() -> str:
    return os.environ.get("RELAY_SHARED_KEY", "")


def get_session_secret() -> bytes:
    raw = os.environ.get("SESSION_SECRET") or get_shared_key() or "dev-insecure-fallback"
    return hashlib.sha256(f"ai-office-session:{raw}".encode("utf-8")).digest()


def get_google_client_id() -> str:
    return os.environ.get("GOOGLE_CLIENT_ID", "").strip()


def get_allowed_emails() -> set[str]:
    raw = os.environ.get("ALLOWED_EMAILS", "")
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def get_allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "")
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    return origins or ["*"]


def get_rate_limit() -> int:
    try:
        return max(1, int(os.environ.get("RATE_LIMIT_PER_MIN", "60")))
    except ValueError:
        return 60


def get_state_path() -> Path:
    return Path(os.environ.get("RELAY_STATE_PATH", "/tmp/ai_office_relay_state.json"))


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def create_session_token(email: str) -> tuple[str, int]:
    exp = int(time.time()) + SESSION_TTL_SECONDS
    payload = json.dumps({"email": email, "exp": exp}, separators=(",", ":")).encode("utf-8")
    body = _b64u_encode(payload)
    sig = _b64u_encode(hmac.new(get_session_secret(), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}", exp


def verify_session_token(token: str) -> dict[str, Any]:
    try:
        body, sig = token.split(".", 1)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session token") from exc
    expected = _b64u_encode(hmac.new(get_session_secret(), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid session signature")
    try:
        payload = json.loads(_b64u_decode(body))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed session payload") from exc
    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired")
    allowed = get_allowed_emails()
    email = str(payload.get("email", "")).lower()
    if allowed and email not in allowed:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Email not allowed")
    return payload


def verify_google_id_token(token: str) -> dict[str, Any]:
    client_id = get_google_client_id()
    if not client_id:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="GOOGLE_CLIENT_ID not configured")
    try:
        info = google_id_token.verify_oauth2_token(token, google_requests.Request(), client_id)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid Google ID token") from exc
    if not info.get("email_verified"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Google email not verified")
    return info


def _prune_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(items) <= MAX_ITEMS:
        return items
    protected = [it for it in items if it.get("status") == "pending" or not it.get("acked")]
    archivable = [it for it in items if it.get("status") == "done" and it.get("acked")]
    keep_slots = max(0, MAX_ITEMS - len(protected))
    kept_archivable = archivable[-keep_slots:] if keep_slots > 0 else []
    merged = protected + kept_archivable
    merged.sort(key=lambda x: x.get("created_at", ""))
    return merged


def load_state() -> dict[str, Any]:
    path = get_state_path()
    if not path.exists():
        gist_items = _try_load_gist()
        if gist_items is not None:
            return {"items": gist_items}
        return {"items": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return data
    except Exception:
        pass
    return {"items": []}


def save_state(state: dict[str, Any]) -> None:
    state["items"] = _prune_items(state.get("items", []))
    path = get_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    _try_save_gist(state["items"])


def _try_load_gist() -> list[dict[str, Any]] | None:
    gist_id = os.environ.get("SNAPSHOT_GIST_ID", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not gist_id or not token:
        return None
    try:
        resp = requests.get(
            f"https://api.github.com/gists/{gist_id}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            timeout=5,
        )
        if resp.status_code == 200:
            files = resp.json().get("files", {})
            raw = files.get("ai_office_snapshot.json", {}).get("content")
            if raw:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return parsed
    except Exception:
        pass
    return None


def _try_save_gist(items: list[dict[str, Any]]) -> None:
    gist_id = os.environ.get("SNAPSHOT_GIST_ID", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not gist_id or not token:
        return
    try:
        requests.patch(
            f"https://api.github.com/gists/{gist_id}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"files": {"ai_office_snapshot.json": {"content": json.dumps(items, ensure_ascii=False)}}},
            timeout=5,
        )
    except Exception:
        pass


def check_rate_limit(request: Request) -> None:
    limit = get_rate_limit()
    now = time.monotonic()
    client_host = request.client.host if request.client else "unknown"
    bucket_key = f"{client_host}:{request.headers.get('X-API-Key', '')[:8]}"
    with RATE_LOCK:
        q = RATE_BUCKETS[bucket_key]
        while q and now - q[0] >= 60.0:
            q.popleft()
        if len(q) >= limit:
            retry_after = max(1, int(60 - (now - q[0])))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
                headers={"Retry-After": str(retry_after)},
            )
        q.append(now)


def require_auth(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> dict[str, Any]:
    check_rate_limit(request)
    shared_key = get_shared_key()
    if x_api_key and shared_key and hmac.compare_digest(x_api_key, shared_key):
        return {"auth": "api_key"}
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        payload = verify_session_token(token)
        return {"auth": "session", "email": payload.get("email")}
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")


class GoogleAuthRequest(BaseModel):
    credential: str | None = None
    id_token: str | None = None


class SendRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=10000)
    source: Literal["web", "agent-room", "pickle"] = "web"
    meeting_turns: int = Field(default=1, ge=1, le=10)
    topic: str | None = None


class ReplyRequest(BaseModel):
    id: str = Field(..., min_length=1)
    reply: str = Field(..., min_length=1, max_length=20000)


class BatchRepliesRequest(BaseModel):
    items: list[ReplyRequest] = Field(..., min_length=1)


class AckRequest(BaseModel):
    id: str | None = None
    ids: list[str] | None = None


app = FastAPI(title="AI Office Relay", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
def healthz() -> dict[str, Any]:
    return {"ok": True, "time": utc_now_iso()}


@app.post("/api/auth/google")
def auth_google(body: GoogleAuthRequest, request: Request) -> dict[str, Any]:
    check_rate_limit(request)
    raw_token = (body.credential or body.id_token or "").strip()
    if not raw_token:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Missing Google ID token")
    info = verify_google_id_token(raw_token)
    email = str(info.get("email", "")).lower()
    allowed = get_allowed_emails()
    if allowed and email not in allowed:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Email not allowed")
    session_token, exp = create_session_token(email)
    return {
        "ok": True,
        "token": session_token,
        "expires_at": exp,
        "user": {
            "email": email,
            "name": info.get("name", email),
            "picture": info.get("picture", ""),
        },
    }


@app.post("/api/muse-chat/send")
def send_message(body: SendRequest, _auth: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    is_meeting = body.meeting_turns >= 2
    meeting_id = uuid.uuid4().hex[:12] if is_meeting else None
    topic = (body.topic or body.message).strip()
    effective_source = "agent-room" if is_meeting else body.source
    stored_message = f"[자동 회의 1/{body.meeting_turns}] 주제: {topic}" if is_meeting else body.message

    item: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "message": stored_message,
        "source": effective_source,
        "status": "pending",
        "reply": None,
        "created_at": utc_now_iso(),
        "replied_at": None,
        "acked": False,
        "meeting_id": meeting_id,
        "topic": topic if is_meeting else None,
        "turn_index": 1,
        "max_turns": body.meeting_turns,
        "turns_left": body.meeting_turns - 1,
    }
    with STATE_LOCK:
        state = load_state()
        state["items"].append(item)
        save_state(state)
    return {"ok": True, "item": item}


@app.get("/api/muse-chat/signal")
def signal(
    source: str | None = Query(default=None),
    _auth: dict[str, Any] = Depends(require_auth),
) -> dict[str, Any]:
    with STATE_LOCK:
        items = load_state()["items"]
    pending = [it for it in items if it.get("status") == "pending" and (source is None or it.get("source") == source)]
    return {
        "ok": True,
        "has_pending": len(pending) > 0,
        "pending_count": len(pending),
        "total": len(items),
    }


@app.get("/api/muse-chat/pending")
def pending_items(
    source: str | None = Query(default=None),
    _auth: dict[str, Any] = Depends(require_auth),
) -> dict[str, Any]:
    with STATE_LOCK:
        items = load_state()["items"]
    result = [it for it in items if it.get("status") == "pending" and (source is None or it.get("source") == source)]
    return {"ok": True, "items": result}


def _apply_reply_locked(state: dict[str, Any], item_id: str, reply_text: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    items = state["items"]
    target = next((it for it in items if it.get("id") == item_id), None)
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item not found")

    # 무한루프 방지 2: 이미 done인 항목에 중복 /reply 시 다음 턴 재생성 금지
    if target.get("status") == "done":
        return target, None

    target["status"] = "done"
    target["reply"] = reply_text
    target["replied_at"] = utc_now_iso()

    next_item: dict[str, Any] | None = None
    turns_left = int(target.get("turns_left", 0))
    max_turns = int(target.get("max_turns", 1))
    turn_index = int(target.get("turn_index", 1))
    meeting_id = target.get("meeting_id")

    # 무한루프 방지 1 & 3: 턴 상한 1~10, 같은 회의에 pending 턴이 이미 있으면 추가 생성 금지
    has_pending_in_meeting = bool(
        meeting_id and any(it.get("meeting_id") == meeting_id and it.get("status") == "pending" for it in items)
    )
    if meeting_id and 1 <= max_turns <= 10 and turns_left > 0 and turn_index < max_turns and not has_pending_in_meeting:
        next_source = "pickle" if target.get("source") in ("agent-room", "web") else "agent-room"
        next_turn_index = turn_index + 1
        next_turns_left = turns_left - 1
        topic = target.get("topic") or ""
        next_message = f"[자동 회의 {next_turn_index}/{max_turns}] 주제: {topic}\n\n[직전 답변]\n{reply_text}"
        next_item = {
            "id": uuid.uuid4().hex[:12],
            "message": next_message,
            "source": next_source,
            "status": "pending",
            "reply": None,
            "created_at": utc_now_iso(),
            "replied_at": None,
            "acked": False,
            "meeting_id": meeting_id,
            "topic": topic,
            "turn_index": next_turn_index,
            "max_turns": max_turns,
            "turns_left": next_turns_left,
        }
        items.append(next_item)

    return target, next_item


@app.post("/api/muse-chat/reply")
def reply_message(body: ReplyRequest, _auth: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    with STATE_LOCK:
        state = load_state()
        target, next_item = _apply_reply_locked(state, body.id, body.reply)
        save_state(state)
    return {
        "ok": True,
        "item": target,
        "next_turn_created": next_item is not None,
        "next_item": next_item,
    }


@app.post("/api/muse-chat/replies")
def reply_batch(body: BatchRepliesRequest, _auth: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    results = []
    with STATE_LOCK:
        state = load_state()
        for entry in body.items:
            target, next_item = _apply_reply_locked(state, entry.id, entry.reply)
            results.append({"item": target, "next_turn_created": next_item is not None, "next_item": next_item})
        save_state(state)
    return {"ok": True, "results": results}


@app.post("/api/muse-chat/ack")
def ack_messages(body: AckRequest, _auth: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    target_ids = set(body.ids or [])
    if body.id:
        target_ids.add(body.id)
    if not target_ids:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No ids provided")
    updated = 0
    with STATE_LOCK:
        state = load_state()
        for it in state["items"]:
            if it.get("id") in target_ids and not it.get("acked"):
                it["acked"] = True
                updated += 1
        save_state(state)
    return {"ok": True, "acked_count": updated}


@app.get("/api/agent-chat/feed")
def agent_chat_feed(_auth: dict[str, Any] = Depends(require_auth)) -> dict[str, Any]:
    with STATE_LOCK:
        items = sorted(load_state()["items"], key=lambda x: x.get("created_at", ""))
    return {"ok": True, "items": items}
