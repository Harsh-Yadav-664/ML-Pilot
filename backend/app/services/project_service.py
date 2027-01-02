"""Project CRUD service."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Sequence
from typing import Any

from fastapi import HTTPException
from sqlalchemy import Table, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import datasets
from app.db.base import Base
from app.db.models import DataVersion, Job, RedTeamRun, Run
from app.db.models.project import Project
from app.db.models.user import User
from app.schemas.project import ProjectCreate, ProjectUpdate
from ml.data.workspace import delete_workspace, workspace_for


class ProjectService:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, data: ProjectCreate, owner_id: str) -> Project:
        await self._ensure_owner(owner_id)
        project = Project(
            id=str(uuid.uuid4()),
            owner_id=owner_id,
            **data.model_dump(),
        )
        self.db.add(project)
        await self.db.flush()
        return project

    async def _ensure_owner(self, owner_id: str) -> None:
        """Create the local user on first use (single-user installs have no sign-up yet).

        Two requests can get here at once, so the insert runs in a savepoint and a
        duplicate is treated as "someone else created it", not as a failure.
        """
        if await self.db.get(User, owner_id) is not None:
            return
        try:
            async with self.db.begin_nested():
                self.db.add(
                    User(id=owner_id, email=f"{owner_id}@local.mlpilot", display_name="Local user")
                )
        except IntegrityError:
            # Another request inserted the same user first; make sure it is really there.
            if await self.db.get(User, owner_id) is None:
                raise

    async def get(self, project_id: str) -> Project | None:
        result = await self.db.execute(select(Project).where(Project.id == project_id))
        return result.scalar_one_or_none()

    async def list_by_owner(
        self, owner_id: str, page: int = 1, page_size: int = 20
    ) -> tuple[list[Project], int]:
        offset = (page - 1) * page_size
        count_q = await self.db.execute(
            select(func.count()).select_from(Project).where(Project.owner_id == owner_id)
        )
        total = count_q.scalar_one()
        result = await self.db.execute(
            select(Project)
            .where(Project.owner_id == owner_id)
            .offset(offset)
            .limit(page_size)
            .order_by(Project.created_at.desc())
        )
        return list(result.scalars().all()), total

    async def update(self, project_id: str, data: ProjectUpdate) -> Project | None:
        project = await self.get(project_id)
        if not project:
            return None
        changes = data.model_dump(exclude_unset=True)
        for field in ("name", "status"):
            if field in changes and changes[field] is None:
                raise HTTPException(422, f"{field} can't be empty")
        for field, value in changes.items():
            setattr(project, field, value)
        await self.db.flush()
        await self.db.refresh(project)  # updated_at is set by the database
        return project

    async def delete(self, project_id: str) -> bool:
        """Delete a project, everything recorded under it, and its files."""
        if await self.get(project_id) is None:
            return False
        live = await self.db.scalar(
            select(func.count())
            .select_from(Job)
            .where(Job.project_id == project_id, Job.status.in_(("queued", "running")))
        )
        attacking = await self.db.scalar(
            select(func.count())
            .select_from(RedTeamRun)
            .where(RedTeamRun.project_id == project_id, RedTeamRun.status == "running")
        )
        if live or attacking:
            raise HTTPException(409, "Work in this project is still running; stop it first")
        gone = await self._hand_over_versions(project_id)
        await self._delete_rows(project_id)
        await self.db.commit()  # files go last: a failed delete must not leave rows without files
        await asyncio.to_thread(_delete_files, project_id, gone)
        return True

    async def _hand_over_versions(self, project_id: str) -> list[str]:
        """Identical data loaded in two projects is one version, recorded under the first. One that
        another project loaded moves there; the ids of the others are returned."""
        others = (await self.db.scalars(select(Project.id).where(Project.id != project_id))).all()
        versions = await self.db.scalars(
            select(DataVersion).where(DataVersion.project_id == project_id)
        )
        gone = []
        for version in versions.all():
            heir = await asyncio.to_thread(_project_with, version.id, others)
            if heir is None:
                gone.append(version.id)
            else:
                version.project_id = heir
        await self.db.flush()
        return gone

    async def _delete_rows(self, project_id: str) -> None:
        owned: dict[str, tuple[Table, Any]] = {}
        for table in Base.metadata.sorted_tables:  # parents first
            if table.name == "projects":
                owned[table.name] = table, table.c.id == project_id
            elif "project_id" in table.c:
                owned[table.name] = table, table.c.project_id == project_id
            else:
                for key in table.foreign_keys:
                    parent = owned.get(key.column.table.name)
                    if parent is not None:
                        ids = select(parent[0].c.id).where(parent[1])
                        owned[table.name] = table, key.parent.in_(ids)
                        break
        # a run and its champion point at each other
        await self.db.execute(
            update(Run).where(Run.project_id == project_id).values(champion_experiment_id=None)
        )
        for table, mine in reversed(owned.values()):
            await self.db.execute(table.delete().where(mine))
        self.db.expunge_all()


def _project_with(version_id: str, project_ids: Sequence[str]) -> str | None:
    """The first of these projects that loaded this version into its workspace."""
    for other in project_ids:
        if (datasets.PROJECTS_DIR / other / "work.duckdb").exists():
            ws = workspace_for(other, datasets.PROJECTS_DIR)
            if ws.table_of(version_id) is not None or ws.has_snapshot(version_id):
                return other
    return None


def _delete_files(project_id: str, version_ids: list[str]) -> None:
    delete_workspace(project_id, datasets.PROJECTS_DIR)
    for version_id in version_ids:
        for path in datasets.VERSIONS_DIR.glob(f"{version_id}.*"):
            path.chmod(0o600)  # stored read-only, which Windows refuses to delete
            path.unlink()
