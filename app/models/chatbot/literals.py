"""Literal type contracts for the chatbot graph.

String members stay inline: ``Literal`` is a type-level construct and cannot
reference module constants.
"""

from __future__ import annotations

from typing import Literal

ParentTarget = Literal["cv_subagent", "job_subagent", "respond"]
CvAction = Literal["extract_cv", "review_cv", "compare_cvs"]
SingleCvAction = Literal["extract_cv", "review_cv"]
JobPlanAction = Literal[
    "scrape_jobs",
    "extract_pasted_job",
    "match_jobs_result_with_user_cv",
]
EventStatus = Literal["success", "pending", "failed"]

RouteName = Literal[
    "respond",
    "extract_cv",
    "review_cv",
    "compare_cvs",
    "extract_job",
    "search_jobs",
    "match_jobs",
]
AgentAction = Literal[
    "extract_cv",
    "review_cv",
    "compare_cvs",
    "extract_job",
    "search_jobs",
    "match_jobs",
]
JobSource = Literal["none", "existing", "search", "pasted"]
RoleSource = Literal["none", "explicit", "active_goal", "cv_inferred"]
ReviewMode = Literal["general", "scored", "focused"]
JobTask = Literal["none", "search", "match", "extract", "cancel"]
JobPlannerTask = Literal["search", "match", "extract"]
JobResponse = Literal[
    "none",
    "list",
    "summary",
    "recommendation",
    "explanation",
    "details",
]
JobTargetScope = Literal["none", "one", "all"]
CvTargetScope = Literal["none", "one", "all"]
GoalName = Literal[
    "review_cv",
    "compare_cvs",
    "find_job",
    "match_job",
    "general_question",
]
ExecutionStatus = Literal["completed", "failed", "skipped"]
DetailLevel = Literal["summary", "full"]
