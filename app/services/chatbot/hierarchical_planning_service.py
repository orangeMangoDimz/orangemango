"""End-to-end parent, CV, and job planner model calls."""

from __future__ import annotations

import json
from typing import Any

from app.config.const.chatbot import (
    GOAL_COMPARE_CVS,
    GOAL_FIND_JOB,
    GOAL_GENERAL_QUESTION,
    GOAL_MATCH_JOB,
    GOAL_REVIEW_CV,
    MAX_ROUTER_CHARS,
    NODE_COMPARE_CVS,
    NODE_CV_SUBAGENT,
    NODE_EXTRACT_CV,
    NODE_EXTRACT_PASTED_JOB,
    NODE_JOB_SUBAGENT,
    NODE_MATCH_JOBS_RESULT,
    NODE_RESPOND,
    NODE_REVIEW_CV,
    NODE_SCRAPE_JOBS,
    TASK_EXTRACT,
    TASK_MATCH,
    TASK_SEARCH,
)
from app.config.const.chatbot_prompts import (
    CV_PLANNER_DATA_HEADER,
    CV_PLANNER_PROMPT,
    JOB_PLANNER_DATA_HEADER,
    JOB_PLANNER_PROMPT,
    PARENT_PLANNER_DATA_HEADER,
    PARENT_PLANNER_PROMPT,
)
from app.models.chat_model import ChatModel
from app.models.chatbot.schemas import (
    CvIntent,
    CvPlanStep,
    JobIntent,
    JobPlanStep,
    ParentIntent,
    ParentPlan,
    ParentPlanStep,
    SingleCvIntent,
)
from app.models.chatbot.state import (
    ConversationState,
    CvSubagentState,
    JobSubagentState,
)
from app.repositories.chatbot.conversation_state_repository import (
    ConversationStateRepository,
)
from app.services.chatbot.event_state_service import EventStateService
from app.services.chatbot.message_reader import MessageReader


class HierarchicalPlanningService:
    """Keep each planner responsible for one level of the graph."""

    def __init__(
        self,
        *,
        state: ConversationStateRepository,
        messages: MessageReader,
        events: EventStateService,
        chat_model: ChatModel,
    ) -> None:
        self._state = state
        self._messages = messages
        self._events = events
        self._chat_model = chat_model

    @staticmethod
    def _needs_cv_prep(args: dict[str, Any]) -> bool:
        return any(
            isinstance(item, dict)
            and str(item.get("content") or "").strip()
            and not item.get("features")
            for item in (args.get("cv") or [])
        )

    @staticmethod
    def _parent_step(node: str, expected: str, reason: str) -> ParentPlanStep:
        return ParentPlanStep(node=node, expected=expected, reason=reason)

    @classmethod
    def plan_for_goal(
        cls,
        intent: ParentIntent | dict[str, Any],
        args: dict[str, Any] | None = None,
    ) -> list[ParentPlanStep]:
        args = args or {}
        if isinstance(intent, ParentIntent):
            goal = intent.goal
        else:
            goal = str(intent.get("goal") or GOAL_GENERAL_QUESTION)
        if goal == GOAL_REVIEW_CV:
            return [
                cls._parent_step(
                    NODE_CV_SUBAGENT,
                    "CV reviewed.",
                    "User asked to review a CV.",
                ),
                cls._parent_step(
                    NODE_RESPOND,
                    "Reply with the review.",
                    "The CV review is ready.",
                ),
            ]
        if goal == GOAL_COMPARE_CVS:
            return [
                cls._parent_step(
                    NODE_CV_SUBAGENT,
                    "CVs compared.",
                    "User asked to compare CVs.",
                ),
                cls._parent_step(
                    NODE_RESPOND,
                    "Reply with the comparison.",
                    "The CV comparison is ready.",
                ),
            ]
        if goal == GOAL_FIND_JOB:
            steps: list[ParentPlanStep] = []
            if cls._needs_cv_prep(args):
                steps.append(
                    cls._parent_step(
                        NODE_CV_SUBAGENT,
                        "CV features prepared.",
                        "Job search needs prepared CV data.",
                    )
                )
            steps.extend(
                [
                    cls._parent_step(
                        NODE_JOB_SUBAGENT,
                        "Jobs found.",
                        "User asked to find jobs.",
                    ),
                    cls._parent_step(
                        NODE_RESPOND,
                        "Reply with the jobs.",
                        "The job search is ready.",
                    ),
                ]
            )
            return steps
        if goal == GOAL_MATCH_JOB:
            if not cls._cv_features_ready(args) and not cls._needs_cv_prep(args):
                return [
                    cls._parent_step(
                        NODE_RESPOND,
                        "Reply to the request.",
                        "Job matching needs prepared CV data.",
                    )
                ]
            steps = []
            if cls._needs_cv_prep(args):
                steps.append(
                    cls._parent_step(
                        NODE_CV_SUBAGENT,
                        "CV features prepared.",
                        "Job matching needs prepared CV data.",
                    )
                )
            steps.extend(
                [
                    cls._parent_step(
                        NODE_JOB_SUBAGENT,
                        "Jobs matched.",
                        "User asked to match jobs with a CV.",
                    ),
                    cls._parent_step(
                        NODE_RESPOND,
                        "Reply with the matches.",
                        "The job matches are ready.",
                    ),
                ]
            )
            return steps
        return [
            cls._parent_step(
                NODE_RESPOND,
                "Reply to the request.",
                "No CV or job workflow was requested.",
            )
        ]

    @staticmethod
    def _selected_cvs(
        args: dict[str, Any],
        cv_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        cvs: list[dict[str, Any]] = [
            item for item in (args.get("cv") or []) if isinstance(item, dict)
        ]
        ids: list[str] = [str(value) for value in (cv_ids or []) if str(value)]
        if not ids:
            return cvs
        selected: list[dict[str, Any]] = [
            item for item in cvs if str(item.get("id") or "") in ids
        ]
        return selected or cvs

    @classmethod
    def _needs_cv_extract(
        cls,
        args: dict[str, Any],
        cv_ids: list[str] | None = None,
    ) -> bool:
        return any(
            str(item.get("content") or "").strip() and not item.get("features")
            for item in cls._selected_cvs(args, cv_ids)
        )

    @staticmethod
    def _cv_step(node: str, expected: str, reason: str) -> CvPlanStep:
        return CvPlanStep(node=node, expected=expected, reason=reason)

    @classmethod
    def plan_for_cv_action(
        cls,
        intent: CvIntent | dict[str, Any],
        args: dict[str, Any] | None = None,
    ) -> list[CvPlanStep]:
        args = args or {}
        if isinstance(intent, CvIntent):
            action = intent.action
            cv_ids = list(intent.cv_ids)
        else:
            action = str(intent.get("action") or GOAL_REVIEW_CV)
            cv_ids = [
                str(value) for value in (intent.get("cv_ids") or []) if str(value)
            ]
        steps: list[CvPlanStep] = []
        if action == NODE_EXTRACT_CV or cls._needs_cv_extract(args, cv_ids):
            steps.append(
                cls._cv_step(
                    NODE_EXTRACT_CV,
                    "CV features prepared.",
                    "CV features are missing.",
                )
            )
        if action == NODE_COMPARE_CVS:
            steps.append(
                cls._cv_step(
                    NODE_COMPARE_CVS,
                    "CVs compared.",
                    "User asked to compare CVs.",
                )
            )
            return steps
        if action == NODE_REVIEW_CV:
            steps.append(
                cls._cv_step(
                    NODE_REVIEW_CV,
                    "CV reviewed.",
                    "User asked to review a CV.",
                )
            )
        return steps or [
            cls._cv_step(
                NODE_EXTRACT_CV,
                "CV features prepared.",
                "CV features are missing.",
            )
        ]

    @staticmethod
    def _has_jobs(args: dict[str, Any]) -> bool:
        return any(
            isinstance(item, dict) and str(item.get("id") or "")
            for item in (args.get("job") or [])
        )

    @staticmethod
    def _cv_features_ready(args: dict[str, Any]) -> bool:
        return any(
            isinstance(item, dict) and bool(item.get("features"))
            for item in (args.get("cv") or [])
        )

    @classmethod
    def _needs_job_scrape(cls, args: dict[str, Any]) -> bool:
        return str(args.get("source") or "") == "search" or not cls._has_jobs(args)

    @staticmethod
    def _job_step(
        node: str,
        expected: str,
        reason: str,
        args: dict[str, Any] | None = None,
    ) -> JobPlanStep:
        return JobPlanStep(node=node, expected=expected, reason=reason, args=args)

    @classmethod
    def plan_for_job_task(
        cls,
        intent: JobIntent | dict[str, Any],
        args: dict[str, Any] | None = None,
    ) -> list[JobPlanStep]:
        args = args or {}
        if isinstance(intent, JobIntent):
            task = intent.task
            search_args: dict[str, Any] = intent.search.model_dump(exclude_none=True)
        else:
            task = str(intent.get("task") or TASK_SEARCH)
            search_args = dict(intent.get("search") or {})
        if task == TASK_EXTRACT:
            steps: list[JobPlanStep] = [
                cls._job_step(
                    NODE_EXTRACT_PASTED_JOB,
                    "Pasted job extracted.",
                    "Pasted job content should be read.",
                )
            ]
            if cls._cv_features_ready(args):
                steps.append(
                    cls._job_step(
                        NODE_MATCH_JOBS_RESULT,
                        "Jobs matched.",
                        "User asked to match jobs with a CV.",
                    )
                )
            return steps
        if task == TASK_MATCH:
            steps = []
            if cls._needs_job_scrape(args):
                steps.append(
                    cls._job_step(
                        NODE_SCRAPE_JOBS,
                        "Jobs found.",
                        "Job matching needs current jobs.",
                        {"search": search_args},
                    )
                )
            steps.append(
                cls._job_step(
                    NODE_MATCH_JOBS_RESULT,
                    "Jobs matched.",
                    "User asked to match jobs with a CV.",
                )
            )
            return steps
        return [
            cls._job_step(
                NODE_SCRAPE_JOBS,
                "Jobs found.",
                "User asked to find jobs.",
                {"search": search_args},
            )
        ]

    async def parent_plan_node(self, state: ConversationState) -> dict[str, Any]:
        latest: str = self._state.last_user_text(state)[:MAX_ROUTER_CHARS]
        args: dict[str, Any] = dict(state.get("args") or {})
        if not latest:
            intent = ParentIntent(
                query="No user query",
                goal=GOAL_GENERAL_QUESTION,
            )
            return ParentPlan(
                intent=intent,
                plan=self.plan_for_goal(intent, args),
            ).model_dump()
        context: dict[str, Any] = {
            "query": latest,
            "cv": [
                {
                    "id": item.get("id"),
                    "filename": item.get("filename"),
                    "has_content": bool(str(item.get("content") or "").strip()),
                    "has_features": bool(item.get("features")),
                }
                for item in (args.get("cv") or [])
                if isinstance(item, dict)
            ],
            "job": [
                {
                    "id": item.get("id"),
                    "title": item.get("title"),
                    "company": item.get("company"),
                    "has_features": bool(item.get("features")),
                }
                for item in (args.get("job") or [])
                if isinstance(item, dict)
            ],
            "validation": dict(state.get("validation") or {}),
            "recent_timeline": list(state.get("timeline") or [])[-8:],
            "recent_messages": [
                {
                    "role": self._messages.message_role(message),
                    "content": self._messages.message_text(message),
                }
                for message in (state.get("messages") or [])[-6:]
                if self._messages.message_text(message)
            ],
        }
        intent: ParentIntent = await self._chat_model.invoke_structured(
            ParentIntent,
            [
                {"role": "system", "content": PARENT_PLANNER_PROMPT},
                {
                    "role": "user",
                    "content": PARENT_PLANNER_DATA_HEADER
                    + json.dumps(context, ensure_ascii=False),
                },
            ],
        )
        return ParentPlan(
            intent=intent,
            plan=self.plan_for_goal(intent, args),
        ).model_dump()

    async def cv_plan_node(self, state: CvSubagentState) -> dict[str, Any]:
        args: dict[str, Any] = dict(state.get("args") or {})
        dependency: dict[str, Any] = dict(state.get("dependency") or {})
        context: dict[str, Any] = {
            "dependency": dependency,
            "cv": [
                {
                    "id": item.get("id"),
                    "filename": item.get("filename"),
                    "has_content": bool(str(item.get("content") or "").strip()),
                    "has_features": bool(item.get("features")),
                    "has_review": bool(item.get("review")),
                }
                for item in (args.get("cv") or [])
                if isinstance(item, dict)
            ],
        }
        intent_schema: type[CvIntent] = (
            SingleCvIntent if len(args.get("cv") or []) < 2 else CvIntent
        )
        intent: CvIntent = await self._chat_model.invoke_structured(
            intent_schema,
            [
                {"role": "system", "content": CV_PLANNER_PROMPT},
                {
                    "role": "user",
                    "content": CV_PLANNER_DATA_HEADER
                    + json.dumps(context, ensure_ascii=False),
                },
            ],
        )
        return {
            "plan": [
                step.model_dump() for step in self.plan_for_cv_action(intent, args)
            ],
            "args": {**args, **intent.model_dump()},
        }

    @staticmethod
    def _job_planner_state(
        state: JobSubagentState,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        args: dict[str, Any] = dict(state.get("args") or {})
        dependency: dict[str, Any] = dict(state.get("dependency") or {})
        jobs: list[dict[str, Any]] = [
            item for item in (args.get("job") or []) if isinstance(item, dict)
        ]
        return args, dependency, jobs

    @staticmethod
    def _job_summary(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": item.get("id"),
            "title": item.get("title"),
            "company": item.get("company"),
            "validation_status": item.get("validation_status"),
            "source": item.get("source"),
            "has_content": bool(str(item.get("content") or "").strip()),
            "has_features": bool(item.get("features")),
        }

    def _job_planner_context(
        self,
        *,
        args: dict[str, Any],
        dependency: dict[str, Any],
        jobs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        has_cv = bool(args.get("cv"))
        pasted_job_available = bool(self._events.pasted_job_content(jobs))
        context: dict[str, Any] = {
            "dependency": dependency,
            "cv": [
                {
                    "id": item.get("id"),
                    "filename": item.get("filename"),
                    "features": item.get("features") or {},
                }
                for item in (args.get("cv") or [])
                if isinstance(item, dict)
            ],
            "job": [self._job_summary(item) for item in jobs],
            "pasted_job_available": pasted_job_available,
            "cv_available": has_cv,
        }
        return context

    async def job_plan_node(self, state: JobSubagentState) -> dict[str, Any]:
        args, dependency, jobs = self._job_planner_state(state)
        context = self._job_planner_context(
            args=args,
            dependency=dependency,
            jobs=jobs,
        )
        intent: JobIntent = await self._chat_model.invoke_structured(
            JobIntent,
            [
                {"role": "system", "content": JOB_PLANNER_PROMPT},
                {
                    "role": "user",
                    "content": JOB_PLANNER_DATA_HEADER
                    + json.dumps(context, ensure_ascii=False),
                },
            ],
        )
        payload: dict[str, Any] = intent.model_dump()
        payload.pop("search", None)
        return {
            "plan": [
                step.model_dump(exclude_none=True)
                for step in self.plan_for_job_task(intent, args)
            ],
            "args": {**args, **payload},
        }
