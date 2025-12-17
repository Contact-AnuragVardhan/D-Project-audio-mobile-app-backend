from dotenv import load_dotenv
load_dotenv()

from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.api.routes import router
from app.services.stt_service import STTService
from app.services.ollama_service import OllamaService
from app.services.agent_service import AgentService
from app.services.tools.web_search_service import WebSearchService


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- like useEffect() ----
    app.state.stt_service = STTService()
    app.state.ollama_service = OllamaService()
    app.state.web_search_service = WebSearchService()
    app.state.agent_service = AgentService(
        ollama=app.state.ollama_service,
        web_search=app.state.web_search_service,
    )

    # app runs here
    yield

    # ---- SHUTDOWN like useEffect() return  ----
    await app.state.web_search_service.cleanup()
    # await app.state.ollama_service.aclose()
    # await app.state.stt_service.aclose()


app = FastAPI(
    title="FastAPI App",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/")
def health():
    return {"status": "ok"}
