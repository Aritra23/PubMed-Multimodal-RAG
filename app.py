from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from prometheus_fastapi_instrumentator import Instrumentator

from config import settings
from logging_config import configure_logging, get_logger, request_id_ctx
from metrics import (
    llm_request_duration_seconds,
    query_count,
    retrieval_latency_seconds,
    retrieved_doc_types_total,
)
from middleware import RequestIDMiddleware

# Initialise logging before anything else
configure_logging(
    log_level=settings.log_level,
    json_logs=(settings.environment != "development"),
)
logger = get_logger(__name__)

PROMPT_TEMPLATE = """You are an expert in analyzing Alzheimer disease.
Answer the question based only on the following context, which can include text, images and tables:
{context}
Question: {question}
Don't answer if you are not sure and decline to answer and say "Sorry, I don't have much information about it."
Just return the helpful answer in as much as detailed possible.
Answer:
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup ---
    logger.info("Initialising embeddings and FAISS index", path=settings.faiss_index_path)
    try:
        embeddings = OpenAIEmbeddings(
            openai_api_key=settings.openai_api_key.get_secret_value()
        )
        db = FAISS.load_local(
            settings.faiss_index_path,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception:
        logger.exception("Failed to load FAISS index — aborting startup")
        raise

    qa_chain = LLMChain(
        llm=ChatOpenAI(
            model=settings.openai_model,
            openai_api_key=settings.openai_api_key.get_secret_value(),
            max_tokens=settings.llm_max_tokens,
        ),
        prompt=PromptTemplate.from_template(PROMPT_TEMPLATE),
    )

    app.state.db = db
    app.state.qa_chain = qa_chain
    logger.info("Startup complete", environment=settings.environment)

    yield

    # --- shutdown ---
    logger.info("Shutting down")


app = FastAPI(
    title="PubMed Multimodal RAG",
    description="Alzheimer's disease research assistant powered by multimodal RAG",
    version="1.0.0",
    lifespan=lifespan,
)

# Middleware — order matters: RequestID first, then CORS
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Request-ID"],
)

# Prometheus instrumentation
if settings.enable_metrics:
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")

templates = Jinja2Templates(directory="templates")


# ---------------------------------------------------------------------------
# Error handler
# ---------------------------------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "request_id": request_id_ctx.get(""),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "request_id": request_id_ctx.get(""),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


# ---------------------------------------------------------------------------
# Health / readiness / metrics
# ---------------------------------------------------------------------------

@app.get("/health", tags=["observability"])
async def health() -> dict:
    """Liveness probe — confirms the process is alive."""
    return {"status": "ok"}


@app.get("/ready", tags=["observability"])
async def ready(request: Request) -> JSONResponse:
    """
    Readiness probe — checks that:
    - FAISS index is loaded into app state
    - OpenAI API is reachable
    Returns 200 if all checks pass, 503 otherwise.
    """
    checks: dict[str, str] = {}

    checks["faiss"] = "ok" if hasattr(request.app.state, "db") else "not_loaded"

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "https://api.openai.com/v1/models",
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key.get_secret_value()}"
                },
            )
        checks["openai"] = "ok" if resp.status_code == 200 else f"http_{resp.status_code}"
    except Exception as exc:
        checks["openai"] = f"error:{type(exc).__name__}"

    all_ok = all(v == "ok" for v in checks.values())
    return JSONResponse(
        status_code=200 if all_ok else 503,
        content={"status": "ready" if all_ok else "degraded", "checks": checks},
    )


# ---------------------------------------------------------------------------
# Application routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, tags=["ui"])
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/get_answer", tags=["rag"])
async def get_answer(request: Request, question: str = Form(...)) -> JSONResponse:
    logger.info("Processing query", extra={"question_length": len(question)})

    # --- Retrieval ---
    t0 = time.perf_counter()
    try:
        relevant_docs = request.app.state.db.similarity_search(question)
    except Exception:
        query_count.labels(status="error").inc()
        logger.exception("FAISS similarity search failed")
        raise HTTPException(status_code=500, detail="Retrieval failed")
    finally:
        retrieval_latency_seconds.observe(time.perf_counter() - t0)

    context = ""
    relevant_images: list[str] = []
    for doc in relevant_docs:
        doc_type = doc.metadata.get("type", "unknown")
        retrieved_doc_types_total.labels(doc_type=doc_type).inc()
        if doc_type == "text":
            context += "[text]" + doc.metadata["original_content"]
        elif doc_type == "table":
            context += "[table]" + doc.metadata["original_content"]
        elif doc_type == "image":
            context += "[image]" + doc.page_content
            relevant_images.append(doc.metadata["original_content"])

    # --- LLM inference (non-blocking) ---
    loop = asyncio.get_event_loop()
    t1 = time.perf_counter()
    try:
        result: str = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                lambda: request.app.state.qa_chain.run(
                    {"context": context, "question": question}
                ),
            ),
            timeout=settings.llm_timeout_seconds,
        )
    except asyncio.TimeoutError:
        query_count.labels(status="timeout").inc()
        logger.warning("LLM call timed out", extra={"timeout": settings.llm_timeout_seconds})
        raise HTTPException(status_code=504, detail="LLM response timed out")
    except Exception:
        query_count.labels(status="error").inc()
        logger.exception("LLM inference failed")
        raise HTTPException(status_code=502, detail="LLM inference failed")
    finally:
        llm_request_duration_seconds.observe(time.perf_counter() - t1)

    query_count.labels(status="success").inc()
    logger.info("Query answered successfully")

    payload: dict = {"result": result}
    if relevant_images:
        payload["relevant_images"] = relevant_images[0]
    return JSONResponse(payload)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=settings.port,
        log_level=settings.log_level.lower(),
        workers=1,
    )
