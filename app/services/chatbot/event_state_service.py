"""Planner state adapters, validation results, and response projection."""

from __future__ import annotations

import json
import logging
from typing import Any

from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.graph import END
from langgraph.types import Command, RetryPolicy

from app.config.const.chatbot import (
    GOAL_FIND_JOB,
    MAX_CV_DOCUMENTS,
    NODE_MATCH_JOBS_RESULT,
    NODE_PARENT_PLANNER,
    NODE_RESPOND,
)
from app.models.chatbot.state import (
    ConversationState,
    CvSubagentState,
    DependencyNodeErrorEntryState,
    FinalResponseArgsState,
    FinalResponseState,
    JobSubagentState,
    PlannerDependencyState,
    PlanStepState,
    TimelineEventState,
    ValidationEntryState,
    ValidationErrorEntryState,
    ValidationState,
    add_chat_messages,
)
from app.repositories.chatbot.conversation_state_repository import (
    ConversationStateRepository,
)
from app.services.chatbot.job_key_utils import JobKeyUtils
from app.services.chatbot.upload_parser import UploadParser

LOGGER = logging.getLogger(__name__)


class GraphValidationError(RuntimeError):
    """Stop graph execution while preserving a structured state update."""

    def __init__(
        self,
        update: dict[str, Any],
        *,
        output: dict[str, Any] | None = None,
    ) -> None:
        validation: dict[str, Any] = dict(update.get("validation") or {})
        errors: list[dict[str, Any]] = [
            dict(entry)
            for entry in (validation.get("errors") or [])
            if isinstance(entry, dict)
        ]
        message = "Graph validation failed"
        if errors:
            message = f"{message}: {json.dumps(errors, ensure_ascii=False)}"
        if output is not None:
            message = f"{message}; output={json.dumps(output, ensure_ascii=False, default=str)}"
        super().__init__(message)
        self.update = update
        self.output = output


class EventStateService:
    """Keep planner, action, and final-response state boundaries explicit."""

    def __init__(self, *, state: ConversationStateRepository) -> None:
        self._state = state

    @staticmethod
    def empty_validation() -> ValidationState:
        return {"passed": [], "errors": []}

    @staticmethod
    def update_validation(
        validation: ValidationState | None,
        *,
        passed: list[ValidationEntryState] | None = None,
        errors: list[ValidationErrorEntryState | DependencyNodeErrorEntryState]
        | None = None,
    ) -> ValidationState:
        current: dict[str, Any] = {}
        buckets: dict[str, str] = {}
        for bucket in ("passed", "errors"):
            for entry in (validation or {}).get(bucket, []):
                code: str = str(entry.get("code") or "")
                if code:
                    current[code] = dict(entry)
                    buckets[code] = bucket
        for bucket, entries in (("passed", passed or []), ("errors", errors or [])):
            for entry in entries:
                code = str(entry.get("code") or "")
                if code:
                    current[code] = dict(entry)
                    buckets[code] = bucket
        return {
            "passed": [current[code] for code in current if buckets[code] == "passed"],
            "errors": [current[code] for code in current if buckets[code] == "errors"],
        }

    @staticmethod
    def validation_entry(code: str, message: str) -> ValidationEntryState:
        return {"code": code, "message": message}

    @staticmethod
    def validation_error(
        code: str,
        message: str,
        *,
        input_condition: Any,
        expected_condition: Any,
    ) -> ValidationErrorEntryState:
        return {
            "type": "VALIDATION_ERROR",
            "code": code,
            "message": message,
            "details": {
                "input": input_condition,
                "expected": expected_condition,
            },
        }

    @staticmethod
    def dependency_node_error(
        code: str,
        message: str,
        *,
        input_node: str,
        expected_node: str,
    ) -> DependencyNodeErrorEntryState:
        return {
            "type": "DEPENDENCY_NODE_ERROR",
            "code": code,
            "message": message,
            "details": {
                "input": {"node": input_node},
                "expected": {"node": expected_node},
            },
        }

    @staticmethod
    def remove_validation_error(
        validation: ValidationState | None,
        code: str,
    ) -> ValidationState:
        return {
            "passed": list((validation or {}).get("passed") or []),
            "errors": [
                dict(entry)
                for entry in (validation or {}).get("errors") or []
                if entry.get("code") != code
            ],
        }

    @staticmethod
    def has_blocking_errors(validation: ValidationState | None) -> bool:
        return any(
            entry.get("type") != "DEPENDENCY_NODE_ERROR"
            for entry in (validation or {}).get("errors") or []
        )

    @staticmethod
    def retry_policy() -> RetryPolicy:
        return RetryPolicy(
            max_attempts=3,
            retry_on=(ConnectionError, TimeoutError, NodeTimeoutError),
        )

    def handle_node_error(
        self,
        state: dict[str, Any],
        error: NodeError,
    ) -> Command:
        return Command(update=self._error_update(state, error), goto=END)

    def handle_parent_node_error(
        self,
        state: dict[str, Any],
        error: NodeError,
    ) -> Command:
        if error.node == NODE_RESPOND:
            destination = END
        elif error.node == NODE_PARENT_PLANNER:
            destination = NODE_RESPOND
        else:
            destination = NODE_PARENT_PLANNER
        return Command(update=self._error_update(state, error), goto=destination)

    def _error_update(
        self,
        state: dict[str, Any],
        error: NodeError,
    ) -> dict[str, Any]:
        failure: BaseException = error.error
        if isinstance(failure, GraphValidationError):
            return failure.update

        LOGGER.error(
            "Chatbot node %s failed",
            error.node,
            exc_info=(type(failure), failure, failure.__traceback__),
        )
        validation = self.update_validation(
            state.get("validation"),
            errors=[
                self.validation_error(
                    "INTERNAL_SERVER_ERROR",
                    "Internal server error.",
                    input_condition={"node": error.node},
                    expected_condition={"status": "success"},
                )
            ],
        )
        return {
            "validation": validation,
            "timeline": self.append_event(
                list(state.get("timeline") or []),
                node=error.node,
                status="failed",
                summary="Internal server error.",
            ),
        }

    @staticmethod
    def raise_validation(
        update: dict[str, Any], *, output: dict[str, Any] | None = None
    ) -> None:
        raise GraphValidationError(update, output=output)

    def raise_execution_failure(
        self,
        state: dict[str, Any],
        *,
        node: str,
        failure_count: int,
        args: dict[str, Any] | None = None,
        output: dict[str, Any] | None = None,
    ) -> None:
        validation = self.update_validation(
            state.get("validation"),
            errors=[
                self.validation_error(
                    "NODE_EXECUTION_CHECK",
                    "Node execution failed.",
                    input_condition={
                        "node": node,
                        "failure_count": failure_count,
                    },
                    expected_condition={"failure_count": 0},
                )
            ],
        )
        update: dict[str, Any] = {
            "validation": validation,
            "timeline": self.append_event(
                list(state.get("timeline") or []),
                node=node,
                status="failed",
                summary="Node execution failed.",
            ),
        }
        if args is not None:
            update["args"] = args
        self.raise_validation(update, output=output)

    @staticmethod
    def append_event(
        timeline: list[TimelineEventState] | None,
        *,
        node: str,
        status: str,
        summary: str,
        args: dict[str, Any] | None = None,
    ) -> list[TimelineEventState]:
        event: TimelineEventState = {
            "order": len(timeline or []) + 1,
            "node": node,
            "status": status,  # type: ignore[typeddict-item]
            "summary": summary,
        }
        if args:
            event["args"] = args
        return [*(timeline or []), event]

    @staticmethod
    def latest_status(state: dict[str, Any]) -> str:
        timeline: Any = state.get("timeline")
        if not isinstance(timeline, list) or not timeline:
            return "failed"
        event: Any = timeline[-1]
        return (
            str(event.get("status") or "failed")
            if isinstance(event, dict)
            else "failed"
        )

    @staticmethod
    def cv_item(document: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": document.get("id"),
            "filename": document.get("filename"),
            "content": document.get("cv_text") or document.get("content") or "",
            "features": document.get("cv_features", document.get("features")),
            "extraction": document.get("cv_result", document.get("extraction")),
            "review": document.get("cv_review", document.get("review")),
        }

    @staticmethod
    def cv_document(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": item.get("id"),
            "filename": item.get("filename") or "cv.pdf",
            "cv_text": item.get("content") or "",
            "cv_features": item.get("features"),
            "cv_result": item.get("extraction"),
            "cv_review": item.get("review"),
        }

    @staticmethod
    def job_item(result: dict[str, Any], index: int) -> dict[str, Any]:
        if "job_card" not in result:
            return dict(result)
        card: dict[str, Any] = (
            dict(result.get("job_card"))
            if isinstance(result.get("job_card"), dict)
            else {}
        )
        return {
            "id": JobKeyUtils.job_selection_key(result, index),
            "title": card.get("title"),
            "company": card.get("company"),
            "location": card.get("location"),
            "content": card.get("description") or "",
            "url": card.get("url"),
            "salary": card.get("salary"),
            "posted_date": card.get("posted_date"),
            "site": card.get("site"),
            "features": result.get("matching_features"),
            "extract": result.get("extract"),
            "validation_status": result.get("validation_status"),
            "validation_errors": list(result.get("validation_errors") or []),
            "warnings": list(result.get("warnings") or []),
            "match": result.get("match"),
        }

    @staticmethod
    def job_result(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "job_card": {
                "title": item.get("title") or "",
                "company": item.get("company") or "",
                "location": item.get("location") or "",
                "description": item.get("content") or "",
                "url": item.get("url") or "",
                "salary": item.get("salary") or "",
                "posted_date": item.get("posted_date") or "",
                "site": item.get("site") or "",
            },
            "matching_features": item.get("features"),
            "extract": item.get("extract"),
            "validation_status": item.get("validation_status"),
            "validation_errors": list(item.get("validation_errors") or []),
            "warnings": list(item.get("warnings") or []),
        }

    def prepare_parent_turn(self, state: ConversationState) -> dict[str, Any]:
        current_args: dict[str, Any] = dict(state.get("args") or {})
        cvs: list[dict[str, Any]] = [
            dict(item)
            for item in (current_args.get("cv") or [])
            if isinstance(item, dict)
        ]
        jobs: list[dict[str, Any]] = [
            dict(item)
            for item in (current_args.get("job") or [])
            if isinstance(item, dict)
        ]
        validation: ValidationState = self.empty_validation()
        messages: list[Any] = list(state.get("messages") or [])
        pending: list[dict[str, Any]] = UploadParser.pending_uploads_from_messages(
            messages
        )
        existing_ids: set[str] = {str(item.get("id") or "") for item in cvs}
        upload_errors: list[ValidationErrorEntryState] = []
        appended: int = 0
        for upload in (pending or [])[: max(0, MAX_CV_DOCUMENTS - len(cvs))]:
            try:
                item: dict[str, Any] = self.cv_item(
                    UploadParser.cv_document_from_upload(upload)
                )
                cv_id: str = str(item.get("id") or "")
                if cv_id and cv_id not in existing_ids:
                    cvs.append(item)
                    existing_ids.add(cv_id)
                    appended += 1
            except Exception as exc:
                upload_errors.append(
                    self.validation_error(
                        "CV_TYPE_CHECK",
                        f"CV type is invalid: {type(exc).__name__}.",
                        input_condition={
                            "filename": upload.get("name") or upload.get("filename"),
                            "content_type": upload.get("type")
                            or upload.get("content_type"),
                        },
                        expected_condition={"content_type": "application/pdf"},
                    )
                )
        if upload_errors:
            validation = self.update_validation(validation, errors=upload_errors)
        else:
            validation = self.update_validation(
                validation,
                passed=[
                    self.validation_entry(
                        "CV_TYPE_CHECK",
                        (
                            f"{appended} new CV file(s) are valid."
                            if appended
                            else "Current CV data is valid."
                        ),
                    )
                ],
            )
        sanitized: list[Any] = UploadParser.sanitize_file_messages(messages)
        cleared: list[Any] = UploadParser.clear_stashed_uploads(messages)
        message_updates: list[Any] = [*sanitized, *cleared]
        return {
            "messages": add_chat_messages(messages, message_updates),
            "timeline": [],
            "args": {"cv": cvs, "job": jobs},
            "validation": validation,
            "intent": {},
            "plan": [],
        }

    @staticmethod
    def dependency(
        intent: dict[str, Any],
        step: PlanStepState,
    ) -> PlannerDependencyState:
        return {
            "source": NODE_PARENT_PLANNER,
            "query": str(intent.get("query") or ""),
            "goal": str(intent.get("goal") or ""),
            "expected": step["expected"],
            "reason": step["reason"],
            "cv_ids": list(intent.get("cv_ids") or []),
            "job_ids": list(intent.get("job_ids") or []),
        }

    def cv_input(
        self,
        state: ConversationState,
        step: PlanStepState,
    ) -> CvSubagentState:
        args: dict[str, Any] = dict(state.get("args") or {})
        cvs: list[dict[str, Any]] = [
            dict(item) for item in (args.get("cv") or []) if isinstance(item, dict)
        ]
        return {
            "timeline": list(state.get("timeline") or []),
            "dependency": self.dependency(dict(state.get("intent") or {}), step),
            "args": {
                "cv": cvs,
            },
            "validation": dict(state.get("validation") or self.empty_validation()),
        }

    def job_input(
        self,
        state: ConversationState,
        step: PlanStepState,
    ) -> JobSubagentState:
        args: dict[str, Any] = dict(state.get("args") or {})
        cvs: list[dict[str, Any]] = [
            dict(item) for item in (args.get("cv") or []) if isinstance(item, dict)
        ]
        jobs: list[dict[str, Any]] = [
            dict(item) for item in (args.get("job") or []) if isinstance(item, dict)
        ]
        pasted_job_content = self.pasted_job_content(jobs)
        intent: dict[str, Any] = dict(state.get("intent") or {})
        search_requested: bool = str(intent.get("goal") or "") == GOAL_FIND_JOB
        return {
            "timeline": list(state.get("timeline") or []),
            "dependency": self.dependency(intent, step),
            "args": {
                "cv": cvs,
                "job": jobs,
                "source": (
                    "pasted"
                    if pasted_job_content
                    else "search"
                    if search_requested
                    else "existing"
                ),
            },
            "validation": dict(state.get("validation") or self.empty_validation()),
        }

    @staticmethod
    def pasted_job_content(jobs: list[dict[str, Any]]) -> str:
        for job in jobs:
            if str(job.get("source") or "") != "pasted":
                continue
            content = str(job.get("content") or "").strip()
            if content:
                return content
        return ""

    @staticmethod
    def strip_subagent_state(state: dict[str, Any]) -> dict[str, Any]:
        args: dict[str, Any] = dict(state.get("args") or {})
        return {
            "timeline": list(state.get("timeline") or []),
            "args": {
                "cv": list(args.get("cv") or []),
                "job": list(args.get("job") or []),
            },
            "validation": dict(state.get("validation") or {}),
        }

    @staticmethod
    def _public_cv(item: dict[str, Any]) -> dict[str, Any]:
        return {
            key: item.get(key)
            for key in ("id", "filename", "content", "features", "review")
            if item.get(key) not in (None, "", [], {})
        }

    @staticmethod
    def _public_job(item: dict[str, Any]) -> dict[str, Any]:
        return {
            key: item.get(key)
            for key in (
                "id",
                "title",
                "company",
                "location",
                "content",
                "url",
                "salary",
                "posted_date",
                "features",
                "match",
            )
            if item.get(key) not in (None, "", [], {})
        }

    @staticmethod
    def _visible_items(
        items: list[Any],
        wanted_ids: set[str],
        public: Any,
    ) -> list[dict[str, Any]]:
        return [
            public(item)
            for item in items
            if isinstance(item, dict)
            and (not wanted_ids or str(item.get("id") or "") in wanted_ids)
        ]

    @classmethod
    def grouped_match_results(
        cls,
        matches: list[dict[str, Any]],
        jobs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        jobs_by_id: dict[str, dict[str, Any]] = {
            str(item.get("id") or ""): cls._public_job(item)
            for item in jobs
            if isinstance(item, dict) and item.get("id")
        }
        grouped: dict[str, dict[str, Any]] = {}
        for match in matches:
            if not isinstance(match, dict):
                continue
            job_key: str = str(match.get("job_key") or "")
            if not job_key:
                continue
            result: dict[str, Any] | None = grouped.get(job_key)
            if result is None:
                job: dict[str, Any] = dict(jobs_by_id.get(job_key) or {})
                if not job:
                    card: Any = match.get("job_card")
                    job = dict(card) if isinstance(card, dict) else {}
                result = {
                    "order": len(grouped) + 1,
                    "job": job,
                    "cv": {
                        "order": 1,
                        "selected_match_cv": {
                            "order": 1,
                            "count": 0,
                            "cv_results": [],
                        },
                    },
                }
                grouped[job_key] = result
            score: dict[str, Any] = dict(match.get("score") or {})
            selected: dict[str, Any] = result["cv"]["selected_match_cv"]
            if score.get("fit_verdict") == "yes":
                selected["count"] += 1
            selected["cv_results"].append(
                {
                    "order": len(selected["cv_results"]) + 1,
                    "cv_id": str(match.get("cv_id") or ""),
                    "detail": score,
                }
            )
        return list(grouped.values())

    def final_projection(self, state: ConversationState) -> FinalResponseState:
        args: dict[str, Any] = dict(state.get("args") or {})
        intent: dict[str, Any] = dict(state.get("intent") or {})
        raw_timeline: list[dict[str, Any]] = [
            event for event in (state.get("timeline") or []) if isinstance(event, dict)
        ]
        timeline: list[TimelineEventState] = [
            {
                key: event[key]
                for key in ("order", "node", "status", "summary")
                if key in event
            }
            for event in raw_timeline
        ]
        match_node_present: bool = any(
            event.get("node") == NODE_MATCH_JOBS_RESULT for event in raw_timeline
        )
        wanted_cv: set[str] = (
            set()
            if match_node_present
            else {str(value) for value in intent.get("cv_ids") or []}
        )
        wanted_job: set[str] = {str(value) for value in intent.get("job_ids") or []}
        visible_cv: list[dict[str, Any]] = self._visible_items(
            list(args.get("cv") or []),
            wanted_cv,
            self._public_cv,
        )
        visible_job: list[dict[str, Any]] = self._visible_items(
            list(args.get("job") or []),
            wanted_job,
            self._public_job,
        )
        match_result: list[dict[str, Any]] = []
        for raw in raw_timeline:
            if raw.get("node") != NODE_MATCH_JOBS_RESULT:
                continue
            event_args: Any = raw.get("args")
            if not isinstance(event_args, dict):
                continue
            raw_matches: list[dict[str, Any]] = [
                match
                for match in (event_args.get("matches") or [])
                if isinstance(match, dict)
            ]
            match_result = (
                list(event_args.get("match_result") or [])
                if isinstance(event_args.get("match_result"), list)
                else self.grouped_match_results(raw_matches, visible_job)
            )
        validation: dict[str, Any] = dict(state.get("validation") or {})
        if match_node_present:
            output_args: FinalResponseArgsState = {
                "order": 1,
                "match_result": match_result,
            }
        else:
            output_args = {"cv": visible_cv, "job": visible_job}
        return {
            "timeline": timeline,
            "args": output_args,
            "error": validation.get("errors") or None,
        }
