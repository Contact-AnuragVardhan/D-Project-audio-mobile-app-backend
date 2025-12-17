# app/api/routes.py
from typing import Optional, Any, AsyncGenerator
from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from sse_starlette.sse import EventSourceResponse
from app.models import AskRequest
import orjson
from fastapi import WebSocket, WebSocketDisconnect
import uuid
import json

from app.utils.logging import logger

router = APIRouter(prefix="/api")


@router.get("/hello")
def hello():
    logger.info("GET /api/hello")
    return {"message": "Hello from FastAPI"}


@router.get("/health/voice-to-text")
def health_voice_to_text(request: Request) -> dict[str, Any]:
    logger.info("GET /api/health/voice-to-text")

    stt = getattr(request.app.state, "stt_service", None)
    if not stt:
        logger.warning("STT service not initialized (health_voice_to_text)")
        raise HTTPException(status_code=503, detail="STT service not initialized")

    data = stt.health()
    logger.info(
        "STT health ok | model=%s device=%s compute=%s ffmpeg=%s",
        data.get("model"),
        data.get("device"),
        data.get("compute_type"),
        data.get("ffmpeg"),
    )
    return data


@router.post("/voice-to-text")
async def voicetotext(
    request: Request,
    file: UploadFile = File(...),
    language: Optional[str] = None,
    task: str = "transcribe",
) -> dict[str, Any]:
    logger.info(
        "POST /api/voice-to-text | filename=%s content_type=%s language=%s task=%s",
        getattr(file, "filename", None),
        getattr(file, "content_type", None),
        language,
        task,
    )

    stt_service = getattr(request.app.state, "stt_service", None)
    if not stt_service:
        logger.warning("STT service not initialized (stt endpoint)")
        raise HTTPException(status_code=503, detail="STT service not initialized")

    if not file:
        logger.warning("No file uploaded")
        raise HTTPException(status_code=400, detail="No file uploaded")

    try:
        data = await file.read()
        logger.info("Upload read into memory | bytes=%d", len(data))

        result = await stt_service.transcribe_file(
            upload_filename=file.filename or "speech.m4a",
            upload_bytes=data,
            language=language,
            task=task,
        )

        logger.info(
            "Transcription success | duration=%.3fs language=%s prob=%.3f text_len=%d segments=%d",
            float(result.get("duration") or 0.0),
            result.get("language"),
            float(result.get("language_probability") or 0.0),
            len(result.get("text") or ""),
            len(result.get("segments") or []),
        )
        return result

    except HTTPException:
        # let FastAPI handle it; still log it
        logger.exception("HTTPException during /api/voice-to-text")
        raise
    except Exception:
        # this logs full stack trace
        logger.exception("Transcription failed")
        raise HTTPException(status_code=500, detail="Transcription failed")

@router.get("/health/ask-to-model")
async def health_ask_to_model(request: Request) -> dict[str, Any]:
    logger.info("GET /api/health/ask-to-model")

    ollama = getattr(request.app.state, "ollama_service", None)
    if not ollama:
        logger.warning("Ollama service not initialized (health_ask_to_model)")
        raise HTTPException(status_code=503, detail="Ollama service not initialized")

    data = await ollama.health()
    logger.info(
        "Ask to Model health ok | host=%s model=%s",
        data.get("host"),
        data.get("model"),
    )
    return data

"""
    Streams the assistant reply token-by-token using SSE.
    Client listens for events: token, done, error
"""
@router.post("/ask-to-model")
async def ask_stream(request: Request, body: AskRequest):
    agent = getattr(request.app.state, "agent_service", None)
    if not agent:
        logger.warning("Agent service not initialized (ask-to-model)")
        raise HTTPException(status_code=503, detail="Agent service not initialized")

    user_text = (body.text or "").strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="text is required")

    async def events() -> AsyncGenerator[dict, None]:
        try:
            yield {"event": "meta", "data": "starting"}

            async for tok in agent.stream_answer(user_text):
                yield {"event": "token", "data": orjson.dumps({"t": tok}).decode("utf-8")}
                #yield {"event": "token", "data": tok}

            yield {"event": "done", "data": "done"}
        except Exception as e:
            logger.exception("LLM streaming failed")
            yield {"event": "error", "data": str(e)}
            yield {"event": "done", "data": "done"}

    return EventSourceResponse(events())

@router.get("/debug/web-search")
def debug_web_search(request: Request, q: str):
    ws = request.app.state.web_search_service
    return {"q": q, "results": ws.search(q, max_results=5)}

@router.websocket("/ws/agent")
async def ws_agent(ws: WebSocket):
    await ws.accept()

    agent = ws.app.state.agent_service

    try:
        while True:
            msg = await ws.receive_text()
            payload = json.loads(msg)

            if payload.get("type") != "user_message":
                await ws.send_text(json.dumps({"type": "error", "message": "Expected user_message"}))
                continue

            user_text = (payload.get("text") or "").strip()
            if not user_text:
                await ws.send_text(json.dumps({"type": "error", "message": "text required"}))
                continue

            # Run one agent turn
            async for event in agent.run_turn_ws(user_text):
                await ws.send_text(json.dumps(event))

    except WebSocketDisconnect:
        return

