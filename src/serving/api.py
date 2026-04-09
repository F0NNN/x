"""FastAPI application for serving recommendations."""

from __future__ import annotations

import os
import time
import traceback
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.utils.logging import get_logger

logger = get_logger(__name__)

orchestrator = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global orchestrator
    try:
        from src.serving.orchestrator import RecommendationOrchestrator

        # Load model config from env or default
        model_config = os.environ.get("MODEL_CONFIG", "configs/model_config_small.yaml")
        orchestrator = RecommendationOrchestrator.from_config(model_config)
        logger.info("api.startup", status="ready", config=model_config)
    except Exception as e:
        logger.error("api.startup_failed", error=str(e), traceback=traceback.format_exc())
    yield
    if orchestrator:
        orchestrator.close()
    logger.info("api.shutdown")


app = FastAPI(title="Phoenix RecSys", version="0.1.0", lifespan=lifespan)


class RecommendRequest(BaseModel):
    user_id: int
    num_results: int = Field(default=10, ge=1, le=100)
    exclude_item_ids: list[int] = Field(default_factory=list)


@app.post("/recommend")
async def recommend_post(request: RecommendRequest):
    """POST /recommend - full recommendation with JSON body."""
    return _do_recommend(request.user_id, request.num_results, set(request.exclude_item_ids))


@app.get("/recommend/{user_id}")
async def recommend_get(user_id: int, top_k: int = 10):
    """GET /recommend/42?top_k=10 - easy browser testing."""
    return _do_recommend(user_id, top_k, set())


def _do_recommend(user_id: int, num_results: int, exclude_ids: set[int]) -> dict:
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Check server startup logs.")

    start = time.perf_counter()

    try:
        items = orchestrator.recommend(
            user_id=user_id,
            num_results=num_results,
            exclude_ids=exclude_ids,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        return {
            "user_id": user_id,
            "items": items,
            "latency_ms": round(elapsed_ms, 2),
        }
    except Exception as e:
        logger.error("recommend.error", user_id=user_id, error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {
        "status": "ok" if orchestrator is not None else "no_models",
        "retrieval": orchestrator.retrieval is not None if orchestrator else False,
        "ranker": orchestrator.ranker is not None if orchestrator else False,
    }
