"""Hierarchical planner graph with cumulative domain args and strict boundaries."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite, Send

from app.config.const.chatbot import (
    MAX_AGENT_ACTIONS,
    NODE_CV_SUBAGENT,
    NODE_JOB_SUBAGENT,
    NODE_PARENT_PLANNER,
    NODE_RESPOND,
    PARENT_PLANNER_NODES,
)
from app.config.const.chatbot_errors import ERROR_JOB_CV_FEATURES_REQUIRED
from app.graph.chatbot.container import ChatbotContainer
from app.graph.chatbot.cv_subagent import CvSubagentGraphBuilder
from app.graph.chatbot.job_subagent import JobSubagentGraphBuilder
from app.models.chat_model import ChatModel
from app.models.chatbot.state import (
    ConversationState,
    CvSubagentState,
    FinalResponseState,
    JobSubagentState,
    ParentPlannerInputState,
    PlanStepState,
    StudioInput,
)


class ChatbotGraphBuilder:
    """Execute parent and child plan arrays from timeline progress."""

    PARENT_NODES: frozenset[str] = PARENT_PLANNER_NODES
    PARENT_VALIDATION_CODES: frozenset[str] = frozenset(
        {
            "PARENT_PLAN_NODE_CHECK",
            "PARENT_PLAN_DUPLICATE_CHECK",
            "PARENT_PLAN_RESPONSE_CHECK",
            "PARENT_PLAN_LIMIT_CHECK",
            "PARENT_INTENT_TARGET_CHECK",
            "PARENT_PLAN_GOAL_CHECK",
            "PARENT_ERROR_ROUTE_CHECK",
        }
    )

    def __init__(self, *, container: ChatbotContainer) -> None:
        self._container = container

    def _validate_parent_plan(self, state: ConversationState) -> ConversationState:
        plan: list[PlanStepState] = list(state.get("plan") or [])
        intent: dict[str, Any] = dict(state.get("intent") or {})
        args: dict[str, Any] = dict(state.get("args") or {})
        validation = dict(
            state.get("validation") or self._container.events.empty_validation()
        )
        incoming_errors: list[dict[str, Any]] = [
            dict(entry) for entry in validation.get("errors") or []
        ]
        nodes: list[str] = [str(step.get("node") or "") for step in plan]
        first_node: str | None = nodes[0] if nodes else None
        passed = []
        errors = []
        if plan and all(node in self.PARENT_NODES for node in nodes):
            passed.append(
                self._container.events.validation_entry(
                    "PARENT_PLAN_NODE_CHECK", "Parent plan nodes are valid."
                )
            )
        else:
            errors.append(
                self._container.events.validation_error(
                    "PARENT_PLAN_NODE_CHECK",
                    "Parent plan contains an invalid node.",
                    input_condition={"nodes": nodes},
                    expected_condition={"nodes": sorted(self.PARENT_NODES)},
                )
            )
        if len(nodes) == len(set(nodes)):
            passed.append(
                self._container.events.validation_entry(
                    "PARENT_PLAN_DUPLICATE_CHECK",
                    "Parent plan has no duplicate nodes.",
                )
            )
        else:
            errors.append(
                self._container.events.validation_error(
                    "PARENT_PLAN_DUPLICATE_CHECK",
                    "Parent plan contains duplicate nodes.",
                    input_condition={"nodes": nodes},
                    expected_condition={"unique": True},
                )
            )
        if nodes and nodes[-1] == NODE_RESPOND:
            passed.append(
                self._container.events.validation_entry(
                    "PARENT_PLAN_RESPONSE_CHECK",
                    "Parent plan ends at the response node.",
                )
            )
        else:
            errors.append(
                self._container.events.validation_error(
                    "PARENT_PLAN_RESPONSE_CHECK",
                    "Parent plan must end at the response node.",
                    input_condition={"last_node": nodes[-1] if nodes else None},
                    expected_condition={"last_node": NODE_RESPOND},
                )
            )
        action_count: int = sum(
            isinstance(event, dict)
            and event.get("node") in {NODE_CV_SUBAGENT, NODE_JOB_SUBAGENT}
            for event in state.get("timeline") or []
        )
        if action_count < MAX_AGENT_ACTIONS or first_node == NODE_RESPOND:
            passed.append(
                self._container.events.validation_entry(
                    "PARENT_PLAN_LIMIT_CHECK", "Parent plan is within the action limit."
                )
            )
        else:
            errors.append(
                self._container.events.validation_error(
                    "PARENT_PLAN_LIMIT_CHECK",
                    "Parent plan exceeds the action limit.",
                    input_condition={"action_count": action_count},
                    expected_condition={"maximum_action_count": MAX_AGENT_ACTIONS},
                )
            )
        known_cv_ids: set[str] = {
            str(item.get("id") or "")
            for item in (args.get("cv") or [])
            if isinstance(item, dict)
        }
        known_job_ids: set[str] = {
            str(item.get("id") or "")
            for item in (args.get("job") or [])
            if isinstance(item, dict)
        }
        cv_ids: set[str] = {str(value) for value in intent.get("cv_ids") or []}
        job_ids: set[str] = {str(value) for value in intent.get("job_ids") or []}
        if cv_ids.issubset(known_cv_ids) and job_ids.issubset(known_job_ids):
            passed.append(
                self._container.events.validation_entry(
                    "PARENT_INTENT_TARGET_CHECK", "Parent intent targets are valid."
                )
            )
        else:
            errors.append(
                self._container.events.validation_error(
                    "PARENT_INTENT_TARGET_CHECK",
                    "Parent intent contains an unknown CV or job target.",
                    input_condition={
                        "cv_ids": sorted(cv_ids),
                        "job_ids": sorted(job_ids),
                    },
                    expected_condition={
                        "cv_ids": sorted(known_cv_ids),
                        "job_ids": sorted(known_job_ids),
                    },
                )
            )
        expected_goal_nodes: list[str] = [
            str(step.node)
            for step in self._container.hierarchical.plan_for_goal(intent, args)
        ]
        if not incoming_errors and nodes == expected_goal_nodes:
            passed.append(
                self._container.events.validation_entry(
                    "PARENT_PLAN_GOAL_CHECK",
                    "Parent plan matches the current goal.",
                )
            )
        elif not incoming_errors:
            errors.append(
                self._container.events.validation_error(
                    "PARENT_PLAN_GOAL_CHECK",
                    "Parent plan does not match the current goal.",
                    input_condition={"nodes": nodes},
                    expected_condition={"nodes": expected_goal_nodes},
                )
            )
        dependency_errors: list[dict[str, Any]] = [
            entry
            for entry in incoming_errors
            if entry.get("type") == "DEPENDENCY_NODE_ERROR"
        ]
        blocking_errors: list[dict[str, Any]] = [
            entry
            for entry in incoming_errors
            if entry.get("type") != "DEPENDENCY_NODE_ERROR"
        ]
        expected_node: str | None = None
        if action_count >= MAX_AGENT_ACTIONS or blocking_errors:
            expected_node = NODE_RESPOND
        elif dependency_errors:
            has_cv_content: bool = any(
                isinstance(item, dict) and str(item.get("content") or "").strip()
                for item in args.get("cv") or []
            )
            expected: Any = dependency_errors[0].get("details", {}).get("expected")
            expected_node = (
                str(expected.get("node") or NODE_CV_SUBAGENT)
                if has_cv_content and isinstance(expected, dict)
                else NODE_RESPOND
            )
        if expected_node is not None and first_node == expected_node:
            passed.append(
                self._container.events.validation_entry(
                    "PARENT_ERROR_ROUTE_CHECK",
                    "Parent plan follows the current error state.",
                )
            )
        elif expected_node is not None:
            errors.append(
                self._container.events.validation_error(
                    "PARENT_ERROR_ROUTE_CHECK",
                    "Parent plan does not follow the current error state.",
                    input_condition={"first_node": first_node},
                    expected_condition={"first_node": expected_node},
                )
            )
        validation = self._container.events.update_validation(
            validation,
            passed=passed,
            errors=errors,
        )
        return {**state, "validation": validation}

    @staticmethod
    def _cv_features_ready(state: ConversationState) -> bool:
        return any(
            isinstance(item, dict) and bool(item.get("features"))
            for item in (state.get("args") or {}).get("cv") or []
        )

    @staticmethod
    def _timeline(state: ParentPlannerInputState) -> list[dict[str, Any]]:
        return [
            dict(event)
            for event in state.get("timeline") or []
            if isinstance(event, dict)
        ]

    @staticmethod
    def _child_just_finished(timeline: list[dict[str, Any]]) -> bool:
        return bool(
            timeline
            and timeline[-1].get("node") in {NODE_CV_SUBAGENT, NODE_JOB_SUBAGENT}
        )

    def _new_message_updates(
        self,
        state: ParentPlannerInputState,
    ) -> dict[str, Any]:
        return self._container.events.prepare_parent_turn(
            state  # type: ignore[arg-type]
        )

    def _drop_old_cv_error(
        self,
        current: ConversationState,
    ) -> ConversationState:
        if not self._cv_features_ready(current):
            return current
        return {
            **current,
            "validation": self._container.events.remove_validation_error(
                current.get("validation"),
                ERROR_JOB_CV_FEATURES_REQUIRED,
            ),
        }

    def _ready_state(
        self,
        state: ParentPlannerInputState,
        from_child: bool,
    ) -> tuple[ConversationState, dict[str, Any]]:
        writes: dict[str, Any] = {} if from_child else self._new_message_updates(state)
        current = self._drop_old_cv_error({**state, **writes})
        return current, writes

    @staticmethod
    def _can_reuse_plan(
        from_child: bool,
        timeline: list[dict[str, Any]],
        current: ConversationState,
    ) -> bool:
        if not from_child:
            return False
        if timeline[-1].get("status") != "success":
            return False
        if not current.get("plan"):
            return False
        return not (current.get("validation") or {}).get("errors")

    def _reuse_plan(
        self,
        current: ConversationState,
    ) -> dict[str, Any]:
        return {
            "intent": dict(current.get("intent") or {}),
            "plan": list(current.get("plan") or []),
            "validation": dict(current.get("validation") or {}),
            "timeline": self._container.events.append_event(
                list(current.get("timeline") or []),
                node=NODE_PARENT_PLANNER,
                status="success",
                summary="Parent plan continued.",
            ),
        }

    def _plan_failed(self, planned: ConversationState) -> bool:
        error_codes: set[str] = {
            str(entry.get("code") or "")
            for entry in (planned.get("validation") or {}).get("errors") or []
        }
        return bool(error_codes & self.PARENT_VALIDATION_CODES)

    def _plan_result(
        self,
        *,
        current: ConversationState,
        writes: dict[str, Any],
        llm_plan: dict[str, Any],
        planned: ConversationState,
        from_child: bool,
        failed: bool,
    ) -> dict[str, Any]:
        query: str = str((planned.get("intent") or {}).get("query") or "")
        result_timeline = self._container.events.append_event(
            list(current.get("timeline") or []),
            node=NODE_PARENT_PLANNER,
            status="failed" if failed else "success",
            summary=(
                "Parent planning failed validation."
                if failed
                else query or "Parent execution plan created."
            ),
        )
        result: dict[str, Any] = {
            **writes,
            **llm_plan,
            "validation": dict(planned.get("validation") or {}),
            "timeline": result_timeline
            if from_child
            else Overwrite(value=result_timeline),
        }
        if failed:
            self._container.events.raise_validation(result)
        return result

    async def _ask_for_plan(
        self,
        current: ConversationState,
        writes: dict[str, Any],
        from_child: bool,
    ) -> dict[str, Any]:
        llm_plan: dict[str, Any] = await self._container.hierarchical.parent_plan_node(
            current
        )
        planned: ConversationState = self._validate_parent_plan({**current, **llm_plan})
        failed: bool = self._plan_failed(planned)
        return self._plan_result(
            current=current,
            writes=writes,
            llm_plan=llm_plan,
            planned=planned,
            from_child=from_child,
            failed=failed,
        )

    async def _parent_planner(
        self,
        state: ParentPlannerInputState,
    ) -> dict[str, Any]:
        timeline = self._timeline(state)
        from_child = self._child_just_finished(timeline)
        current, writes = self._ready_state(state, from_child)
        if self._can_reuse_plan(from_child, timeline, current):
            return self._reuse_plan(current)
        return await self._ask_for_plan(current, writes, from_child)

    async def _respond(
        self,
        state: FinalResponseState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        update: dict[str, Any] = await self._container.response.respond_node(
            state,
            config=config,
        )
        return {
            **update,
            "response_projection": dict(state),
            "timeline": self._container.events.append_event(
                list(state.get("timeline") or []),
                node=NODE_RESPOND,
                status="success",
                summary="Response generated.",
            ),
        }

    def _respond_send(self, state: ConversationState) -> Send:
        return Send(NODE_RESPOND, self._container.events.final_projection(state))

    def build(self, *, checkpointer: Any | None = None) -> Any:
        cv_graph: Any = CvSubagentGraphBuilder(container=self._container).build()
        job_graph: Any = JobSubagentGraphBuilder(container=self._container).build()

        async def run_cv_subagent(
            state: CvSubagentState,
            config: RunnableConfig,
        ) -> dict[str, Any]:
            child_output = await cv_graph.ainvoke(state, config=config)
            output: dict[str, Any] = self._container.events.strip_subagent_state(
                child_output
            )
            status: str = self._container.events.latest_status(child_output)
            output["timeline"] = self._container.events.append_event(
                list(output.get("timeline") or []),
                node=NODE_CV_SUBAGENT,
                status=status,
                summary=str(
                    (child_output.get("timeline") or [{}])[-1].get("summary")
                    or "CV subagent completed."
                ),
            )
            output["args"] = {"cv": (output.get("args") or {}).get("cv") or []}
            if self._cv_features_ready(output):
                output["validation"] = self._container.events.remove_validation_error(
                    output.get("validation"),
                    ERROR_JOB_CV_FEATURES_REQUIRED,
                )
            return output

        async def run_job_subagent(
            state: JobSubagentState,
            config: RunnableConfig,
        ) -> dict[str, Any]:
            child_output = await job_graph.ainvoke(state, config=config)
            output: dict[str, Any] = self._container.events.strip_subagent_state(
                child_output
            )
            status: str = self._container.events.latest_status(child_output)
            output["timeline"] = self._container.events.append_event(
                list(output.get("timeline") or []),
                node=NODE_JOB_SUBAGENT,
                status=status,
                summary=str(
                    (child_output.get("timeline") or [{}])[-1].get("summary")
                    or "Job subagent completed."
                ),
            )
            output["args"] = {
                "cv": (output.get("args") or {}).get("cv") or [],
                "job": (output.get("args") or {}).get("job") or [],
            }
            return output

        def next_parent_step(state: ConversationState) -> str | Send:
            plan: list[PlanStepState] = list(state.get("plan") or [])
            completed: set[str] = {
                str(event.get("node") or "")
                for event in state.get("timeline") or []
                if isinstance(event, dict) and event.get("status") == "success"
            }
            for step in plan:
                node: str = str(step.get("node") or "")
                if node in completed:
                    continue
                if node == NODE_CV_SUBAGENT:
                    if not any(
                        isinstance(item, dict)
                        and str(item.get("content") or "").strip()
                        for item in (state.get("args") or {}).get("cv") or []
                    ):
                        return self._respond_send(state)
                    return Send(
                        NODE_CV_SUBAGENT, self._container.events.cv_input(state, step)
                    )
                if node == NODE_JOB_SUBAGENT:
                    return Send(
                        NODE_JOB_SUBAGENT,
                        self._container.events.job_input(state, step),
                    )
            return self._respond_send(state)

        builder: StateGraph = StateGraph(ConversationState, input_schema=StudioInput)
        builder.set_node_defaults(
            retry_policy=self._container.events.retry_policy(),
            error_handler=self._container.events.handle_parent_node_error,
        )
        builder.add_node(
            NODE_PARENT_PLANNER,
            self._parent_planner,
            input_schema=ParentPlannerInputState,
        )
        builder.add_node(
            NODE_CV_SUBAGENT,
            run_cv_subagent,
            input_schema=CvSubagentState,
        )
        builder.add_node(
            NODE_JOB_SUBAGENT,
            run_job_subagent,
            input_schema=JobSubagentState,
        )
        builder.add_node(NODE_RESPOND, self._respond, input_schema=FinalResponseState)
        destinations: dict[str, str] = {
            NODE_CV_SUBAGENT: NODE_CV_SUBAGENT,
            NODE_JOB_SUBAGENT: NODE_JOB_SUBAGENT,
            NODE_RESPOND: NODE_RESPOND,
        }
        builder.add_edge(START, NODE_PARENT_PLANNER)
        builder.add_conditional_edges(
            NODE_PARENT_PLANNER, next_parent_step, destinations
        )
        builder.add_edge(NODE_CV_SUBAGENT, NODE_PARENT_PLANNER)
        builder.add_edge(NODE_JOB_SUBAGENT, NODE_PARENT_PLANNER)
        builder.add_edge(NODE_RESPOND, END)
        return builder.compile(checkpointer=checkpointer)


def build_graph(
    *,
    checkpointer: Any | None = None,
    chat_model: ChatModel | None = None,
) -> Any:
    container: ChatbotContainer = ChatbotContainer(chat_model=chat_model)
    return ChatbotGraphBuilder(container=container).build(checkpointer=checkpointer)


graph: Any = build_graph()
