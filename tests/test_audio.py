"""Speech to text and text to speech routes (src/audio.py) and stt/tts profiles (src/profiles.py)."""

from __future__ import annotations

import asyncio
import json
import time
from copy import deepcopy

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from src import audio, federation, ledger, media, profiles, providers, server

client = TestClient(server.app)
ALICE = "alice-secret"
HA = "ha-runtime-secret"
OTHER = "other-secret"
READER = "reader-secret"
LIMITED = "limited-secret"
LEGACY = "legacy-one"
OMLX_KEY = "omlx-audio-key"
CLOUD_KEY = "cloud-audio-key"
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64

CATALOG = [
    {"name": "chat-local", "provider": "omlx", "omlx_id": "chat-local-native", "pricing_status": "unmetered"},
    {"name": "whisper", "alias": "whisper-alias", "provider": "omlx", "omlx_id": "whisper-large-v3-turbo",
     "modality": "stt", "pricing_status": "unmetered", "display_name": "Whisper"},
    {"name": "kokoro", "provider": "omlx", "omlx_id": "kokoro-82m", "modality": "tts",
     "pricing_status": "unmetered"},
    {"name": "cloud-voice", "provider": "cloud-test", "provider_model_id": "tts-cloud-native", "modality": "tts",
     "pricing": {"input": 1.0, "output": 2.0}},
    {"name": "pic", "provider": "media", "provider_model_id": "qwen-image-2.1", "modality": "image",
     "pricing_status": "unmetered"},
]
AUDIO_IDS = {"whisper", "whisper-alias", "whisper-large-v3-turbo", "kokoro", "kokoro-82m",
             "cloud-voice", "tts-cloud-native"}


def _credential(credential_id: str, key: str, **extra) -> dict:
    return {"id": credential_id, "consumer": credential_id, "key": key, "namespaces": [credential_id],
            "permissions": ["profiles:read"], "allow_direct_models": True, **extra}


class FakeOmlx:
    """Enough of oMLX's (and a cloud provider's) audio API to see what the gateway forwards."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.fail_with: httpx.Response | None = None
        self.stream: TrackedStream | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        expected = {"127.0.0.1": OMLX_KEY, "cloud.invalid": CLOUD_KEY}[request.url.host]
        assert request.headers["authorization"] == f"Bearer {expected}"
        if self.fail_with is not None:
            return self.fail_with
        if request.url.path == "/v1/audio/transcriptions":
            assert request.headers["content-type"].startswith("multipart/form-data")
            if b'name="stream"\r\n\r\ntrue\r\n' in request.content:
                self.stream = TrackedStream([b'data: {"delta": "hello"}\n\n', b"data: [DONE]\n\n"])
                return httpx.Response(200, stream=self.stream, headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"text": "hello there"})
        if request.url.path == "/v1/audio/speech":
            body = json.loads(request.content)
            if body.get("stream"):
                self.stream = TrackedStream([b"ID3", b"chunk-1", b"chunk-2"])
                return httpx.Response(200, stream=self.stream, headers={"content-type": "audio/mpeg"})
            return httpx.Response(200, content=b"ID3-" + body["model"].encode(), headers={"content-type": "audio/mpeg"})
        return httpx.Response(404, json={"error": {"message": "no route"}})


class TrackedStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], fail_after: int | None = None):
        self.chunks = chunks
        self.fail_after = fail_after
        self.closed = False

    async def __aiter__(self):
        for index, chunk in enumerate(self.chunks):
            if self.fail_after is not None and index >= self.fail_after:
                raise httpx.ReadError("upstream went away")
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def omlx(monkeypatch):
    config = {
        "providers": {
            "omlx": {"base_url": "http://127.0.0.1:9110/v1", "api_key": OMLX_KEY},
            "cloud-test": {"base_url": "https://cloud.invalid/v1", "api_key": CLOUD_KEY},
            "media": {"base_url": "http://media.test/v1", "api_key": "media-key"},
        },
        "models": deepcopy(CATALOG),
        "auth": {"client_keys": [LEGACY], "consumer_credentials": [
            _credential("alice", ALICE),
            _credential("ha-runtime", HA, namespaces=["ha"], allow_direct_models=False,
                        permissions=["profiles:read", "profiles:write", "profiles:invoke"]),
            _credential("other", OTHER, namespaces=["other"], allow_direct_models=False,
                        permissions=["profiles:read", "profiles:write", "profiles:invoke"]),
            _credential("reader", READER, namespaces=["ha"], allow_direct_models=False,
                        permissions=["profiles:read"]),
            _credential("limited", LIMITED, models=["whisper"]),
        ]},
    }
    monkeypatch.setattr(providers, "_config", config)
    monkeypatch.setattr(providers, "_models", None)
    fake = FakeOmlx()
    monkeypatch.setattr(audio, "_transport", httpx.MockTransport(fake.handler))
    return fake


def _auth(key: str = ALICE) -> dict:
    return {"Authorization": f"Bearer {key}"}


def _transcribe(model: str = "whisper", key: str = ALICE, *, extra: dict | None = None, files=None, **kwargs):
    data = {"model": model, "language": "en", **(extra or {})}
    return client.post("/v1/audio/transcriptions", headers=_auth(key), data=data,
                       files=files if files is not None else {"file": ("clip.wav", WAV, "audio/wav")}, **kwargs)


def _speak(model: str = "kokoro", key: str = ALICE, **extra):
    return client.post("/v1/audio/speech", headers=_auth(key),
                       json={"model": model, "input": "Hello", "voice": "af_heart", **extra})


def _audio_manifest(*profiles_: dict, namespace: str = "ha") -> dict:
    return {"schema_version": 1, "namespace": namespace, "source_revision": f"{namespace}@one",
            "profiles": list(profiles_)}


def _profile(name: str, protocols: list[str], routes: dict, *, namespace: str = "ha",
             locality: str = "local_only", **extra) -> dict:
    policy = "gateway_local" if locality != "cloud_explicit" else "gateway_managed"
    return {"id": f"{namespace}/{name}", "locality": locality, "credential_policy": policy,
            "protocols": protocols, "routes": routes, **extra}


LISTEN = _profile("listen", ["openai_audio_transcriptions"], {"stt": "whisper"})
SPEAK = _profile("speak", ["openai_audio_speech"], {"tts": "kokoro"})
CHAT = _profile("chat", ["openai_chat"], {"text": "chat-local"})


def _register(manifest: dict, key: str = HA, namespace: str = "ha"):
    return client.put(f"/v1/profiles/{namespace}/snapshot", headers={**_auth(key), "If-None-Match": "*"},
                      json=manifest)


def _record_spend(provider: str, cost_usd: float, caller_source: str = "alice") -> None:
    ledger.init()
    with ledger._connect() as conn:
        ledger._ensure_schema(conn)
        conn.execute(
            "INSERT INTO requests (id, ts, endpoint, method, model, provider, provider_model_id, status,"
            " latency_ms, is_stream, usage_reported, cost_usd, pricing_complete, caller_source)"
            " VALUES (hex(randomblob(8)), ?, '/v1/chat/completions', 'POST', 'm', ?, 'm', 200, 1, 0, 1, ?, 1, ?)",
            (time.time(), provider, cost_usd, caller_source))


def _ledger_rows(limit: int = 1) -> list[tuple]:
    with ledger._connect() as conn:
        return [tuple(row) for row in conn.execute(
            "SELECT endpoint, model, provider, provider_model_id, status, profile_id, profile_namespace,"
            " profile_version FROM requests ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()]


# Direct models ------------------------------------------------------------------


def test_catalog_accepts_audio_modalities():
    from src import catalog

    assert catalog.MODALITIES == ("chat", "image", "video", "stt", "tts")
    for modality in ("stt", "tts"):
        catalog.validate_client_metadata({"name": "x", "modality": modality})


def test_transcription_is_forwarded_once_with_the_provider_model_id(omlx):
    response = _transcribe(model="whisper-alias", extra={"timestamp_granularities[]": ["word", "segment"]})
    assert response.status_code == 200, response.text
    assert response.json() == {"text": "hello there"}
    [forwarded] = omlx.requests
    assert str(forwarded.url) == "http://127.0.0.1:9110/v1/audio/transcriptions"
    body = forwarded.content
    assert b'name="model"\r\n\r\nwhisper-large-v3-turbo\r\n' in body
    assert b'name="language"\r\n\r\nen\r\n' in body
    assert body.count(b'name="timestamp_granularities[]"') == 2
    assert b'name="file"; filename="clip.wav"' in body and WAV in body


def test_speech_is_relayed_with_its_content_type(omlx):
    response = _speak(response_format="mp3")
    assert response.status_code == 200, response.text
    assert response.content == b"ID3-kokoro-82m"
    assert response.headers["content-type"] == "audio/mpeg"
    [forwarded] = omlx.requests
    assert str(forwarded.url) == "http://127.0.0.1:9110/v1/audio/speech"
    assert json.loads(forwarded.content) == {"model": "kokoro-82m", "input": "Hello", "voice": "af_heart",
                                             "response_format": "mp3"}


def test_cloud_speech_uses_the_cloud_providers_key(omlx):
    response = _speak(model="cloud-voice")
    assert response.status_code == 200, response.text
    assert response.content == b"ID3-tts-cloud-native"
    assert str(omlx.requests[0].url) == "https://cloud.invalid/v1/audio/speech"


def test_wrong_modality_and_unknown_models_are_refused(omlx):
    assert _transcribe(model="kokoro").json()["error"]["code"] == "wrong_modality"
    assert _speak(model="whisper").json()["error"]["code"] == "wrong_modality"
    assert _speak(model="chat-local").json()["error"]["code"] == "wrong_modality"
    assert _speak(model="pic").json()["error"]["code"] == "wrong_modality"
    assert _speak(model="nope").status_code == 404
    assert _speak(model="").json()["error"]["code"] == "missing_required_parameter"
    assert omlx.requests == []


def test_direct_models_need_a_direct_grant(omlx):
    for key in (HA, READER):
        response = _speak(key=key)
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "direct_model_access_denied"
        assert _transcribe(key=key).json()["error"]["code"] == "direct_model_access_denied"
    assert _transcribe(key=LIMITED).status_code == 200
    assert _speak(key=LIMITED).json()["error"]["code"] == "direct_model_access_denied"
    assert _speak(key=LEGACY).status_code == 200


def test_chat_endpoints_refuse_audio_models(omlx):
    for path in ("/v1/chat/completions", "/v1/responses"):
        response = client.post(path, headers=_auth(), json={"model": "whisper", "input": "hi",
                                                            "messages": [{"role": "user", "content": "hi"}]})
        assert response.status_code == 400
        assert "POST /v1/audio/transcriptions" in response.json()["error"]["message"]
    response = client.post("/v1/messages", headers=_auth(), json={
        "model": "kokoro", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 400
    assert "POST /v1/audio/speech" in response.json()["error"]["message"]
    assert omlx.requests == []


def test_audio_is_hidden_from_default_discovery(omlx):
    ids = {row["id"] for row in client.get("/v1/models", headers=_auth()).json()["data"]}
    assert "chat-local" in ids
    assert not ids & AUDIO_IDS
    canonical = client.get("/v1/models/canonical", headers=_auth()).json()["data"]
    assert "chat-local" in {row["id"] for row in canonical}
    assert not {row["id"] for row in canonical} & AUDIO_IDS
    thinking = client.get("/v1/debug/thinking", headers=_auth()).json()
    assert not {row["name"] for row in thinking["models"]} & AUDIO_IDS
    for schema_version in (1, 2):
        assert not {row["id"] for row in server._federation_rows(schema_version)} & AUDIO_IDS


def test_audio_is_listed_on_request(omlx):
    rows = {row["id"]: row["modality"] for row in
            client.get("/v1/models?include=modality", headers=_auth()).json()["data"]}
    assert {k: rows[k] for k in ("chat-local", "whisper", "whisper-alias", "kokoro", "cloud-voice")} == {
        "chat-local": "chat", "whisper": "stt", "whisper-alias": "stt", "kokoro": "tts", "cloud-voice": "tts"}
    canonical = {row["id"]: row for row in client.get(
        "/v1/models/canonical?include=modality", headers=_auth()).json()["data"]}
    assert (canonical["whisper"]["modality"], canonical["kokoro"]["modality"]) == ("stt", "tts")
    limited = {row["id"] for row in client.get("/v1/models?include=modality", headers=_auth(LIMITED)).json()["data"]}
    assert limited == {"whisper", "whisper-alias", "whisper-large-v3-turbo"}


def test_federation_forwards_are_refused(omlx):
    for response in (
        client.post("/v1/audio/speech", headers={**_auth(), federation.SOURCE_HEADER: "peer"},
                    json={"model": "kokoro", "input": "hi"}),
        client.post("/v1/audio/transcriptions", headers={**_auth(), federation.SOURCE_HEADER: "peer"},
                    data={"model": "whisper"}, files={"file": ("a.wav", WAV, "audio/wav")}),
    ):
        assert response.status_code == 403
        assert "federation" in response.json()["error"]["message"]
    assert omlx.requests == []


def test_upstream_auth_failures_are_not_the_clients(omlx):
    for status in (401, 403):
        omlx.fail_with = httpx.Response(status, json={"error": {"message": "bad key"}})
        for response in (_speak(), _transcribe(), _speak(stream=True)):
            assert response.status_code == 502
            assert "rejected the gateway's credentials" in response.json()["error"]["message"]


def test_provider_errors_are_relayed_once(omlx):
    omlx.fail_with = httpx.Response(429, json={"error": {"message": "busy"}}, headers={"retry-after": "3"})
    response = _speak()
    assert (response.status_code, response.headers["retry-after"]) == (429, "3")
    assert response.json()["error"]["message"] == "busy"
    assert len(omlx.requests) == 1


def test_unreachable_provider_is_502(omlx, monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(audio, "_transport", httpx.MockTransport(refuse))
    assert _speak().status_code == 502
    assert _speak(stream=True).status_code == 502
    assert _transcribe().status_code == 502


def test_requests_are_recorded_in_the_ledger(omlx):
    _transcribe(model="whisper-alias")
    _speak(stream=True)
    assert _ledger_rows(2) == [
        ("/v1/audio/speech", "kokoro", "omlx", "kokoro-82m", 200, None, None, None),
        ("/v1/audio/transcriptions", "whisper-alias", "omlx", "whisper-large-v3-turbo", 200, None, None, None),
    ]


# Uploads and bodies -------------------------------------------------------------


def test_transcription_upload_checks(omlx):
    fields_only = client.post(
        "/v1/audio/transcriptions", headers={**_auth(), "content-type": "multipart/form-data; boundary=b"},
        content=b'--b\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n--b--\r\n')
    assert fields_only.json()["error"]["code"] == "missing_required_parameter"
    assert _transcribe(files={}).status_code == 400  # a urlencoded form carries no file
    response = client.post("/v1/audio/transcriptions", headers=_auth(), json={"model": "whisper"})
    assert response.status_code == 400 and "multipart" in response.json()["error"]["message"]
    extra = _transcribe(files=[("file", ("a.wav", WAV, "audio/wav")), ("other", ("b.wav", WAV, "audio/wav"))])
    assert extra.status_code == 400
    malformed = client.post("/v1/audio/transcriptions", content=b"--x\r\nnot a part",
                            headers={**_auth(), "content-type": "multipart/form-data; boundary=x"})
    assert malformed.status_code == 400
    no_boundary = client.post("/v1/audio/transcriptions", content=b"data",
                              headers={**_auth(), "content-type": "multipart/form-data"})
    assert no_boundary.status_code == 400
    assert omlx.requests == []


def test_upload_size_is_capped_with_or_without_content_length(omlx, monkeypatch):
    monkeypatch.setattr(audio, "MAX_AUDIO_UPLOAD_BYTES", 4096)
    big = b"\x00" * 8192
    declared = _transcribe(files={"file": ("big.wav", big, "audio/wav")})
    assert declared.status_code == 413

    boundary = "audio-boundary"
    payload = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="big.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + big + f"\r\n--{boundary}--\r\n".encode()

    def chunked():
        for start in range(0, len(payload), 1024):
            yield payload[start:start + 1024]

    streamed = client.post("/v1/audio/transcriptions", content=chunked(),
                           headers={**_auth(), "content-type": f"multipart/form-data; boundary={boundary}"})
    assert "content-length" not in {k.lower() for k in streamed.request.headers}
    assert streamed.status_code == 413
    assert omlx.requests == []
    assert _transcribe().status_code == 200


def test_speech_body_is_bounded_json(omlx, monkeypatch):
    monkeypatch.setattr(audio, "MAX_JSON_BYTES", 64)
    response = _speak(input="x" * 200)
    assert response.status_code == 413
    chunked = client.post("/v1/audio/speech", headers=_auth(),
                          content=(b'{"model": "kokoro", "input": "' + b"x" * 32 + b'"}' for _ in range(4)))
    assert chunked.status_code == 413
    assert client.post("/v1/audio/speech", headers=_auth(), content=b"[1]").status_code == 400
    assert omlx.requests == []


def test_json_that_python_would_accept_but_json_does_not_is_400(omlx):
    for content in (
        b'{"model": "kokoro", "input": "hi", "speed": NaN}',
        b'{"model": "kokoro", "input": "hi", "speed": -Infinity}',
        b'{"model": "kokoro", "input": "hi", "speed": ' + b"9" * 5000 + b"}",  # past int's digit limit
        b"[" * 100_000 + b"]" * 100_000,  # deeper than the parser's recursion limit
        b"\xff\xfe{}",
    ):
        response = client.post("/v1/audio/speech", headers={**_auth(), "content-type": "application/json"},
                               content=content)
        assert response.status_code == 400, (content[:40], response.text)
        assert response.json()["error"]["message"] == "The request body must be a JSON object"
    assert omlx.requests == []


def test_multipart_errors_say_what_was_wrong(omlx):
    too_many = _transcribe(files=[("file", ("a.wav", WAV, "audio/wav")), ("file", ("b.wav", WAV, "audio/wav"))])
    assert too_many.status_code == 400
    message = too_many.json()["error"]["message"]
    assert message.startswith("The multipart upload is malformed: ") and "files" in message.lower()
    assert omlx.requests == []


def test_upload_filenames_are_escaped_when_forwarded(omlx):
    boundary = "b0undary"
    evil = 'a.wav"; name="model'
    payload = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{evil.replace(chr(34), chr(92) + chr(34))}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + WAV + f"\r\n--{boundary}--\r\n".encode()
    response = client.post("/v1/audio/transcriptions", content=payload,
                           headers={**_auth(), "content-type": f"multipart/form-data; boundary={boundary}"})
    assert response.status_code == 200, response.text
    [forwarded] = omlx.requests
    assert forwarded.content.count(b'name="model"') == 1
    assert b'filename="a.wav%22; name=%22model"' in forwarded.content


# Streaming ----------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["true", "TRUE", "1", "yes", "Yes"])
def test_streamed_transcription_is_relayed_and_closed(omlx, flag):
    with client.stream("POST", "/v1/audio/transcriptions", headers=_auth(),
                       data={"model": "whisper", "stream": flag},
                       files={"file": ("clip.wav", WAV, "audio/wav")}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert b"".join(response.iter_bytes()) == b'data: {"delta": "hello"}\n\ndata: [DONE]\n\n'
    [forwarded] = omlx.requests
    assert b'name="stream"\r\n\r\ntrue\r\n' in forwarded.content
    assert b"whisper-large-v3-turbo" in forwarded.content and WAV in forwarded.content
    assert omlx.stream.closed
    assert _ledger_rows(1) == [("/v1/audio/transcriptions", "whisper", "omlx", "whisper-large-v3-turbo", 200,
                                None, None, None)]


@pytest.mark.parametrize("flag", ["false", "0", "no", ""])
def test_a_falsy_stream_field_is_buffered_and_forwarded_as_sent(omlx, flag):
    response = _transcribe(extra={"stream": flag})
    assert response.json() == {"text": "hello there"}
    assert f'name="stream"\r\n\r\n{flag}\r\n'.encode() in omlx.requests[0].content
    assert omlx.stream is None


def test_streamed_transcription_errors_are_relayed_whole(omlx):
    error_stream = TrackedStream([b'{"error": {"message": "unsupported format"}}'])
    omlx.fail_with = httpx.Response(400, stream=error_stream, headers={"content-type": "application/json"})
    response = _transcribe(extra={"stream": "true"})
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "unsupported format"
    assert error_stream.closed


def test_streamed_transcription_through_a_profile(omlx):
    assert _register(_audio_manifest(LISTEN)).status_code == 200
    with client.stream("POST", "/v1/audio/transcriptions", headers=_auth(HA),
                       data={"model": "profile:ha/listen", "stream": "true"},
                       files={"file": ("clip.wav", WAV, "audio/wav")}) as response:
        assert response.status_code == 200
        assert b"[DONE]" in b"".join(response.iter_bytes())
    assert omlx.stream.closed


# Streaming speech ---------------------------------------------------------------


def test_streamed_speech_is_relayed_and_closed(omlx):
    with client.stream("POST", "/v1/audio/speech", headers=_auth(),
                       json={"model": "kokoro", "input": "Hello", "stream": True}) as response:
        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/mpeg"
        assert b"".join(response.iter_bytes()) == b"ID3chunk-1chunk-2"
    assert json.loads(omlx.requests[0].content)["stream"] is True
    assert omlx.stream.closed


def test_streamed_speech_errors_are_relayed_whole_not_as_a_stream(omlx):
    error_stream = TrackedStream([b'{"error": {"message": "voice not found"}}'])
    omlx.fail_with = httpx.Response(400, stream=error_stream, headers={"content-type": "application/json"})
    response = _speak(stream=True)
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "voice not found"
    assert error_stream.closed


def test_a_failing_upstream_stream_is_closed(omlx):
    broken = TrackedStream([b"ID3", b"more"], fail_after=1)
    omlx.fail_with = httpx.Response(200, stream=broken, headers={"content-type": "audio/mpeg"})
    with pytest.raises(httpx.ReadError):
        _speak(stream=True)
    assert broken.closed


@pytest.mark.parametrize("spec_version", ["2.0", "2.4"])
def test_a_client_disconnect_closes_the_upstream_stream(spec_version):
    upstream_stream = TrackedStream([b"ID3", b"chunk"])
    upstream = httpx.Response(200, stream=upstream_stream, headers={"content-type": "audio/mpeg"})
    http = httpx.AsyncClient()
    response = audio._UpstreamStream(upstream, http)

    async def send(message):
        if message["type"] == "http.response.body":
            if spec_version == "2.4":
                raise OSError("client went away")  # how ASGI 2.4 servers report it
            await asyncio.sleep(5)  # cancelled when the disconnect arrives

    async def receive():
        return {"type": "http.disconnect"}

    scope = {"type": "http", "asgi": {"spec_version": spec_version}}

    async def serve() -> tuple[bool, bool]:
        # Checked before asyncio.run's own shutdown would close a forgotten generator.
        try:
            await asyncio.wait_for(response(scope, receive, send), 2)
        except ClientDisconnect:
            assert spec_version == "2.4"
        return upstream_stream.closed, http.is_closed

    assert asyncio.run(serve()) == (True, True)


# Profiles -----------------------------------------------------------------------


def test_profile_only_credentials_use_audio_through_profiles(omlx):
    registered = _register(_audio_manifest(LISTEN, SPEAK, CHAT))
    assert registered.status_code == 200, registered.text
    assert {p["id"]: p["routes"] for p in registered.json()["profiles"]} == {
        "ha/listen": {"stt": "whisper"}, "ha/speak": {"tts": "kokoro"}, "ha/chat": {"text": "chat-local"}}

    heard = _transcribe(model="profile:ha/listen", key=HA)
    assert heard.status_code == 200, heard.text
    assert b"whisper-large-v3-turbo" in omlx.requests[-1].content
    spoken = _speak(model="profile:ha/speak", key=HA)
    assert spoken.status_code == 200, spoken.text
    assert spoken.content == b"ID3-kokoro-82m"
    with client.stream("POST", "/v1/audio/speech", headers=_auth(HA),
                       json={"model": "profile:ha/speak", "input": "Hi", "stream": True}) as streamed:
        assert b"".join(streamed.iter_bytes()) == b"ID3chunk-1chunk-2"
    assert omlx.stream.closed
    assert _ledger_rows(3) == [
        ("/v1/audio/speech", "kokoro", "omlx", "kokoro-82m", 200, "ha/speak", "ha", 1),
        ("/v1/audio/speech", "kokoro", "omlx", "kokoro-82m", 200, "ha/speak", "ha", 1),
        ("/v1/audio/transcriptions", "whisper", "omlx", "whisper-large-v3-turbo", 200, "ha/listen", "ha", 1),
    ]


def test_audio_profiles_check_the_protocol(omlx):
    assert _register(_audio_manifest(LISTEN, SPEAK, CHAT)).status_code == 200
    for response in (
        _speak(model="profile:ha/listen", key=HA),
        _speak(model="profile:ha/chat", key=HA),
        _transcribe(model="profile:ha/speak", key=HA),
        client.post("/v1/chat/completions", headers=_auth(HA), json={
            "model": "profile:ha/listen", "messages": [{"role": "user", "content": "hi"}]}),
    ):
        assert response.status_code == 403, response.text
        assert response.json()["error"]["code"] == "profile_protocol_denied"
    assert omlx.requests == []


def test_audio_profiles_are_namespaced(omlx):
    assert _register(_audio_manifest(LISTEN, SPEAK)).status_code == 200
    denied = _speak(model="profile:ha/speak", key=OTHER)
    assert (denied.status_code, denied.json()["error"]["code"]) == (403, "profile_access_denied")
    no_invoke = _speak(model="profile:ha/speak", key=READER)
    assert (no_invoke.status_code, no_invoke.json()["error"]["code"]) == (403, "profile_access_denied")
    legacy = _transcribe(model="profile:ha/listen", key=LEGACY)
    assert (legacy.status_code, legacy.json()["error"]["code"]) == (401, "consumer_credential_required")
    assert _speak(model="profile:ha/missing", key=HA).status_code == 404
    assert _speak(model="profile:bad", key=HA).status_code == 404
    assert omlx.requests == []


def test_an_audio_profile_whose_binding_changed_is_refused(omlx):
    assert _register(_audio_manifest(SPEAK)).status_code == 200
    providers._config["models"][2]["omlx_id"] = "kokoro-other"
    providers._models = None
    response = _speak(model="profile:ha/speak", key=HA)
    assert (response.status_code, response.json()["error"]["code"]) == (409, "profile_binding_changed")
    assert omlx.requests == []


def test_cloud_audio_profile(omlx):
    cloud = _profile("cloud-speak", ["openai_audio_speech"], {"tts": "cloud-voice"}, locality="cloud_explicit")
    assert _register(_audio_manifest(cloud)).status_code == 200
    response = _speak(model="profile:ha/cloud-speak", key=HA)
    assert response.status_code == 200, response.text
    assert str(omlx.requests[0].url) == "https://cloud.invalid/v1/audio/speech"


@pytest.mark.parametrize(("profile", "message"), [
    (_profile("x", ["openai_audio_speech", "openai_chat"], {"tts": "kokoro"}), "cannot mix"),
    (_profile("x", ["openai_audio_speech", "openai_audio_transcriptions"], {"tts": "kokoro"}), "cannot mix"),
    (_profile("x", ["openai_audio_speech"], {"tts": "kokoro", "text": "chat-local"}), "exactly one 'tts'"),
    (_profile("x", ["openai_audio_speech"], {"stt": "whisper"}), "exactly one 'tts'"),
    (_profile("x", ["openai_audio_transcriptions"], {"text": "chat-local"}), "exactly one 'stt'"),
    (_profile("x", ["openai_chat"], {"text": "chat-local", "stt": "whisper"}), "routes is invalid"),
    (_profile("x", ["openai_chat"], {"stt": "whisper"}), "routes is invalid"),
    (_profile("x", ["openai_audio_speech"], {"tts": "whisper"}), "is a stt model, not a tts model"),
    (_profile("x", ["openai_audio_transcriptions"], {"stt": "chat-local"}), "is a chat model, not a stt model"),
    (_profile("x", ["openai_audio_transcriptions"], {"stt": "pic"}), "is a image model, not a stt model"),
    (_profile("x", ["openai_audio_transcriptions"], {"stt": "nope"}), "not a canonical gateway stt model"),
    (_profile("x", ["openai_chat"], {"text": "kokoro"}), "is a tts model, not a chat model"),
    (_profile("x", ["openai_audio_speech"], {"tts": "cloud-voice"}), "can reach a non-local provider"),
    (_profile("x", ["openai_audio_speech"], {"tts": "kokoro"}, locality="cloud_explicit"),
     "can reach a local provider"),
    (_profile("x", ["openai_audio_speech"], {"tts": "kokoro"}, defaults={"temperature": 0.2}),
     "defaults and prefer_spot do not apply"),
    (_profile("x", ["openai_audio_speech"], {"tts": "cloud-voice"}, locality="cloud_explicit", prefer_spot=True),
     "defaults and prefer_spot do not apply"),
    (_profile("x", ["openai_audio_speech"], {"tts": ""}), "routes is invalid"),
    (_profile("x", ["openai_audio_translations"], {"tts": "kokoro"}), "protocols is invalid"),
])
def test_audio_profile_manifests_are_validated(omlx, profile, message):
    response = _register(_audio_manifest(profile))
    assert response.status_code == 422, response.text
    assert message in response.text


def test_audio_routes_need_no_chat_defaults_and_bind_to_their_modality(omlx):
    manifest, bindings = profiles.validate_manifest(_audio_manifest(LISTEN, SPEAK))
    assert [p["routes"] for p in manifest["profiles"]] == [{"stt": "whisper"}, {"tts": "kokoro"}]
    assert all(p["defaults"] == {} for p in manifest["profiles"])
    assert set(bindings) == {"ha/listen", "ha/speak"}
    assert [profiles.profile_modality(p) for p in manifest["profiles"]] == ["stt", "tts"]
    assert profiles.profile_modality(CHAT) == "chat"
    with pytest.raises(ValueError):
        profiles.resolve_audio_profile("profile:ha/listen", modality="chat", principal=None)


def test_resolving_an_audio_profile_needs_a_principal(omlx):
    assert _register(_audio_manifest(LISTEN)).status_code == 200
    with pytest.raises(TypeError):
        profiles.resolve_audio_profile("profile:ha/listen", modality="stt")  # type: ignore[call-arg]
    with pytest.raises(profiles.ProfileError) as refused:
        profiles.resolve_audio_profile("profile:ha/listen", modality="stt", principal=None)
    assert (refused.value.status, refused.value.code) == (401, "consumer_credential_required")


def test_trusted_local_audio_profiles(omlx):
    listen = _profile("listen", ["openai_audio_transcriptions"], {"stt": "whisper"}, locality="trusted_local")
    speak = _profile("speak", ["openai_audio_speech"], {"tts": "kokoro"}, locality="trusted_local")
    registered = _register(_audio_manifest(listen, speak))
    assert registered.status_code == 200, registered.text
    assert {p["id"]: p["locality"] for p in registered.json()["profiles"]} == {
        "ha/listen": "trusted_local", "ha/speak": "trusted_local"}
    heard = _transcribe(model="profile:ha/listen", key=HA)
    assert heard.status_code == 200, heard.text
    spoken = _speak(model="profile:ha/speak", key=HA)
    assert (spoken.status_code, spoken.content) == (200, b"ID3-kokoro-82m")
    assert [str(r.url) for r in omlx.requests] == ["http://127.0.0.1:9110/v1/audio/transcriptions",
                                                   "http://127.0.0.1:9110/v1/audio/speech"]
    assert _ledger_rows(1) == [("/v1/audio/speech", "kokoro", "omlx", "kokoro-82m", 200, "ha/speak", "ha", 1)]


@pytest.mark.parametrize(("routes", "protocol", "message"), [
    ({"tts": "cloud-voice"}, "openai_audio_speech", "can reach a non-local provider"),
    # Peers export chat models only: an audio route is never looked up on a trusted peer.
    ({"stt": "peer-whisper"}, "openai_audio_transcriptions", "not a canonical gateway stt model"),
])
def test_trusted_local_audio_profiles_stay_on_this_mac(omlx, monkeypatch, routes, protocol, message):
    monkeypatch.setattr(federation.manager(), "trusted_local_route",
                        lambda model: pytest.fail("an audio route was looked up on a peer"))
    response = _register(_audio_manifest(_profile("x", [protocol], routes, locality="trusted_local")))
    assert response.status_code == 422, response.text
    assert message in response.text


# Provider consumer grants -------------------------------------------------------


def test_a_providers_consumer_grant_refuses_direct_audio(omlx):
    providers._config["providers"]["omlx"]["consumers"] = ["limited"]
    for key in (ALICE, LEGACY):
        for response in (_transcribe(key=key), _speak(key=key), _speak(key=key, stream=True)):
            assert response.status_code == 404, response.text
            assert response.json()["error"]["code"] == "model_unavailable"
    assert _speak(model="cloud-voice").status_code == 200  # another provider, no grant
    assert _transcribe(key=LIMITED).status_code == 200
    assert [str(r.url) for r in omlx.requests] == ["https://cloud.invalid/v1/audio/speech",
                                                   "http://127.0.0.1:9110/v1/audio/transcriptions"]


def test_a_providers_consumer_grant_refuses_profile_audio(omlx):
    assert _register(_audio_manifest(LISTEN, SPEAK)).status_code == 200
    providers._config["providers"]["omlx"]["consumers"] = ["alice"]
    for response in (_transcribe(model="profile:ha/listen", key=HA), _speak(model="profile:ha/speak", key=HA),
                     _speak(model="profile:ha/speak", key=HA, stream=True)):
        assert response.status_code == 404, response.text
        assert response.json()["error"] == {"message": "Profile route is unavailable",
                                            "type": "invalid_request_error", "code": "profile_route_unavailable"}
        assert "whisper" not in response.text and "kokoro" not in response.text
    assert omlx.requests == []
    providers._config["providers"]["omlx"]["consumers"] = ["ha-runtime"]
    assert _speak(model="profile:ha/speak", key=HA).status_code == 200


def test_a_providers_consumer_grant_refuses_media(omlx, monkeypatch):
    def unreachable(request):
        raise AssertionError("a refused request reached the media provider")

    monkeypatch.setattr(media, "_transport", httpx.MockTransport(unreachable))
    providers._config["providers"]["media"]["consumers"] = ["limited"]
    response = client.post("/v1/images/generations", headers=_auth(), json={"model": "pic", "prompt": "a cat"})
    assert response.status_code == 404, response.text
    assert response.json()["error"]["code"] == "model_unavailable"


# Cost limits --------------------------------------------------------------------


@pytest.mark.parametrize("policy", [
    {"id": "omlx-cap", "provider": "omlx", "on_exceeded": "block",
     "rules": [{"window": "lifetime", "limit_usd": 1.0}]},
    {"id": "alice-cap", "provider": "omlx", "source": "alice", "on_exceeded": "block",
     "rules": [{"window": "lifetime", "limit_usd": 1.0}]},
])
def test_an_exceeded_cost_limit_refuses_audio(omlx, monkeypatch, policy):
    alerted = []
    monkeypatch.setattr(audio.alerts, "emit_cost_limit_alert",
                        lambda evaluation, *args, **kwargs: alerted.append(evaluation.policy_id))
    providers._config["cost_limits"] = [policy]
    _record_spend("omlx", 2.0)
    for response in (_transcribe(), _transcribe(extra={"stream": "true"}), _speak(), _speak(stream=True)):
        assert response.status_code == 429, response.text
        assert response.headers["x-model-gateway-error-code"] == "cost_limit_exceeded"
        error = response.json()["error"]
        assert (error["type"], error["code"]) == ("rate_limit_error", "cost_limit_exceeded")
        assert policy["id"] in error["message"]
    assert alerted == [policy["id"]] * 4
    assert omlx.requests == []
    if "source" in policy:
        assert _speak(key=LEGACY).status_code == 200  # another caller's policy
    assert _speak(model="cloud-voice").status_code == 200  # another provider's
    assert _ledger_rows(1)[0][4] == 200


def test_a_soft_cost_limit_does_not_refuse_audio(omlx):
    providers._config["cost_limits"] = [{"id": "soft", "provider": "omlx", "on_exceeded": "alert",
                                         "rules": [{"window": "lifetime", "limit_usd": 1.0}]}]
    _record_spend("omlx", 2.0)
    assert _speak().status_code == 200
    assert _transcribe().status_code == 200


def test_upsert_model_persists_audio_modality(tmp_path, monkeypatch):
    from src import config_io

    info_path = tmp_path / "model-info.json"
    info_path.write_text('{"llm": []}')
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("providers: {}\n")
    monkeypatch.setattr(config_io, "MODEL_INFO_PATH", info_path)
    monkeypatch.setattr(config_io, "CONFIG_PATH", cfg_path)
    monkeypatch.setattr(config_io, "MODEL_INFO_SOURCE_PATH", None)

    res = config_io.upsert_model(
        "parakeet-local", provider="omlx", omlx_id="parakeet-local", modality="stt", pricing_status="unmetered"
    )
    assert res["entry"]["modality"] == "stt"
    saved = json.loads(info_path.read_text())
    assert saved["llm"][0]["modality"] == "stt"

    with pytest.raises(ValueError, match="modality"):
        config_io.upsert_model(
            "bad-mod", provider="omlx", omlx_id="bad-mod", modality="bogus", pricing_status="unmetered"
        )
