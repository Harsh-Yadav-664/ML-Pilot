"""Project Pydantic v2 schemas."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from ml.agents.modes import DEFAULT_MODE, Mode


class TaskType(str, Enum):
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    REGRESSION = "regression"


class ProjectStatus(str, Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    COMPLETED = "completed"


class ProjectBase(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None
    task_type: TaskType


class ProjectCreate(ProjectBase):
    pass


class ProjectUpdate(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    name: str | None = Field(None, min_length=1, max_length=255)
    description: str | None = None
    status: ProjectStatus | None = None
    mode: Mode | None = Field(
        None,
        description="auto applies what passes the rule, guided asks you first, manual only "
        "suggests. A run can override it",
    )


class ProjectRead(ProjectBase):
    id: str
    status: ProjectStatus
    mode: Mode = DEFAULT_MODE
    owner_id: str
    created_at: datetime
    updated_at: datetime
