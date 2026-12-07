
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.schemas import PlanningRequest
from app.llm.constraint_extractor import extract_constraints
from app.scheduler import build_schedules
from app.comparison import compare_planners


app = FastAPI(
    title="ClassPath API",
    description="AI-powered course scheduling assistant",
    version="0.1.0",
)


class ScheduleRequest(BaseModel):
    message: str = Field(min_length=1)


class ScheduleResponse(BaseModel):
    status: str
    constraints: PlanningRequest
    schedules: list = Field(default_factory=list)
    # Why courses were dropped (missing prereqs, not offered) and which
    # prereqs could not be verified. Empty until the solver runs.
    report: dict = Field(default_factory=dict)


@app.post("/schedule", response_model=ScheduleResponse)
def generate_schedule(request: ScheduleRequest):
    try:
        # Step 1: Extract scheduling constraints using Qwen.
        constraints = extract_constraints(request.message)

        # Step 2: Generate valid schedules using Ada's CSP solver.
        result = build_schedules(constraints)

        # Step 4: Rank schedules using Sloan's RL model.
        # TODO: Integrate RL.

        return ScheduleResponse(
            status="scheduled" if result["schedules"] else "no_valid_schedule",
            constraints=constraints,
            schedules=result["schedules"],
            report=result["report"],
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


def prepare_comparison_catalog():
    from app.rl_live_catalog import CLASSPATH_URL, ClassPathConfig
    config = ClassPathConfig.from_env(Path(__file__).resolve().parent.parent / ".env")
    if os.environ.get("SUPABASE_URL", CLASSPATH_URL).rstrip("/") != CLASSPATH_URL:
        raise ValueError("SUPABASE_URL must identify the ClassPath project.")
    os.environ["SUPABASE_URL"] = CLASSPATH_URL
    os.environ["SUPABASE_KEY"] = config.api_key
    index = Path(__file__).resolve().parent / "rag" / "course_embeddings.json"
    if not index.exists():
        from app.rag.embedding_index import build_embedding_index
        build_embedding_index()


@app.post("/compare")
def compare_schedule(request: ScheduleRequest):
    try:
        prepare_comparison_catalog()
        constraints = extract_constraints(request.message)
        return {"constraints": constraints.model_dump(), **compare_planners(constraints)}
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
