"""LangGraph batch discovery pipeline with deduplication and official routing."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from job_applier.config.settings import get_settings
from job_applier.discovery.router import route_application_target
from job_applier.discovery.sources import (
    DiscoveredJob,
    fetch_arbeitnow_jobs,
    fetch_ashby_jobs,
    fetch_greenhouse_jobs,
    fetch_himalayas_jobs,
    fetch_interndoor_jobs,
    fetch_lever_jobs,
    fetch_remotive_jobs,
    is_genuine_posting,
)
from job_applier.memory.db import Database, compute_job_hash


class TargetBoard(TypedDict):
    """A single company ATS board to poll."""

    provider: str  # greenhouse | lever | ashby
    slug: str
    company: str


class DiscoveryState(TypedDict):
    """Batch discovery state."""

    boards: list[TargetBoard]
    raw_jobs: list[dict[str, Any]]
    accepted_jobs: list[dict[str, Any]]
    rejected_reasons: list[dict[str, str]]


async def fetch_boards_node(state: DiscoveryState) -> dict[str, Any]:
    """Fetch open relevant roles concurrently across Greenhouse, Lever, and Ashby boards."""
    role_level = get_settings().role_level
    tasks = []
    for board in state.get("boards", []):
        provider = board["provider"].lower()
        if provider == "greenhouse":
            tasks.append(fetch_greenhouse_jobs(board["slug"], board["company"], role_level=role_level))
        elif provider == "lever":
            tasks.append(fetch_lever_jobs(board["slug"], board["company"], role_level=role_level))
        elif provider == "ashby":
            tasks.append(fetch_ashby_jobs(board["slug"], board["company"], role_level=role_level))
        elif provider == "interndoor":
            tasks.append(fetch_interndoor_jobs(role_level=role_level))
        elif provider == "himalayas":
            tasks.append(fetch_himalayas_jobs(role_level=role_level))
        elif provider == "remotive":
            tasks.append(fetch_remotive_jobs(role_level=role_level))
        elif provider == "arbeitnow":
            tasks.append(fetch_arbeitnow_jobs(role_level=role_level))

    results = await asyncio.gather(*tasks, return_exceptions=True)
    raw_jobs: list[dict[str, Any]] = []
    for res in results:
        if isinstance(res, list):
            for job in res:
                if isinstance(job, DiscoveredJob):
                    raw_jobs.append(
                        {
                            "source": job.source,
                            "company": job.company,
                            "title": job.title,
                            "location": job.location,
                            "raw_url": job.raw_url,
                            "jd_text": job.jd_text,
                        }
                    )
    return {"raw_jobs": raw_jobs}


async def filter_and_route_node(state: DiscoveryState, db: Database | None = None) -> dict[str, Any]:
    """Apply anti-scam filter, resolve official apply URL, and deduplicate against SQLite."""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    seen_hashes: set[str] = set()

    if db is not None:
        with db._connect() as conn:
            seen_hashes = {row["canonical_hash"] for row in conn.execute("SELECT canonical_hash FROM jobs")}

    for item in state.get("raw_jobs", []):
        ok, reason = is_genuine_posting(
            title=item["title"],
            jd_text=item["jd_text"],
            url=item["raw_url"],
            source=item["source"],
        )
        if not ok:
            rejected.append({"title": item["title"], "company": item["company"], "reason": reason})
            continue

        routed = route_application_target(item["raw_url"], item["jd_text"])
        h = compute_job_hash(item["company"], item["title"], routed.apply_url)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        job_record = {
            "job_id": uuid.uuid4().hex[:12],
            "source": item["source"],
            "company": item["company"],
            "title": item["title"],
            "raw_url": item["raw_url"],
            "apply_url": routed.apply_url,
            "routing_type": routed.routing_type,
            "jd_text": item["jd_text"],
            "status": "new",
        }
        if db is not None:
            await db.upsert_job(job_record)
        accepted.append(job_record)

    return {"accepted_jobs": accepted, "rejected_reasons": rejected}


def build_discovery_graph(db: Database | None = None):
    """Build and compile the batch job discovery + routing graph."""
    from functools import partial

    builder = StateGraph(DiscoveryState)
    builder.add_node("fetch_boards", fetch_boards_node)
    builder.add_node("filter_and_route", partial(filter_and_route_node, db=db))

    builder.add_edge(START, "fetch_boards")
    builder.add_edge("fetch_boards", "filter_and_route")
    builder.add_edge("filter_and_route", END)
    return builder.compile()
