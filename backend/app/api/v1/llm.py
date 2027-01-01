"""Choose who answers the LLM calls of this installation (#214)."""

from __future__ import annotations

from fastapi import APIRouter

from app.schemas.llm import LLMSetup, LLMSetupRead, LLMTest
from app.services import llm_setup_service as service

router = APIRouter(prefix="/llm", tags=["llm"])


@router.get("", response_model=LLMSetupRead)
async def get_llm_setup() -> LLMSetupRead:
    return service.read()


@router.put("", response_model=LLMSetupRead)
async def set_llm_setup(body: LLMSetup) -> LLMSetupRead:
    """Save the choice; the next call uses it, without a restart. The key is never returned."""
    return service.save(body)


@router.post("/test", response_model=LLMTest)
async def test_llm_setup() -> LLMTest:
    """Contact the chosen provider once; no project data is sent."""
    return await service.test()
