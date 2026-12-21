from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from google.genai import types

from aicc.operations_agent import (
    OperationsAgentRequest,
    OperationsDecisionAgent,
    _verified_recommendation,
    build_peak_arrival_profile,
)


def _comparison() -> dict[str, Any]:
    one = {
        "visitors": 100,
        "completed_orders": 78,
        "abandoned_orders": 18,
        "in_progress_orders": 4,
        "average_wait_minutes": 8.2,
        "max_queue": 14,
        "staff_utilization_percent": 98,
        "seat_utilization_percent": 55,
    }
    two = {
        **one,
        "completed_orders": 88,
        "abandoned_orders": 8,
        "average_wait_minutes": 5.8,
        "max_queue": 9,
        "staff_utilization_percent": 95,
    }
    three = {
        **two,
        "completed_orders": 94,
        "abandoned_orders": 3,
        "in_progress_orders": 3,
        "average_wait_minutes": 3.1,
        "max_queue": 6,
        "staff_utilization_percent": 81,
    }
    four = {
        **three,
        "completed_orders": 98,
        "abandoned_orders": 0,
        "in_progress_orders": 2,
        "average_wait_minutes": 1.2,
        "max_queue": 2,
        "staff_utilization_percent": 62,
    }
    normal = {**one, "visitors": 60, "completed_orders": 58, "abandoned_orders": 0}
    return {
        "comparison_id": "comparison-test",
        "event_demand_trace_id": "demand-shared",
        "base_trace_id": "demand-base",
        "current_staff_count": 1,
        "max_staff_count": 4,
        "recommended_staff_count": 3,
        "capacity_sufficient": True,
        "staffing_options": [
            {"staff_count": 1, "metrics": one, "meets_targets": False},
            {"staff_count": 2, "metrics": two, "meets_targets": False},
            {"staff_count": 3, "metrics": three, "meets_targets": True},
            {"staff_count": 4, "metrics": four, "meets_targets": True},
        ],
        "normal_one": {"metrics": normal, "events": [], "frames": []},
        "event_one": {"metrics": one, "events": [], "frames": [], "demand_trace_id": "demand-shared"},
        "event_two": {"metrics": four, "events": [], "frames": [], "demand_trace_id": "demand-shared"},
        "event_recommended": {
            "metrics": three,
            "events": [],
            "frames": [],
            "demand_trace_id": "demand-shared",
        },
    }


class FakeStoreClient:
    def get_store_summary(self, *_: Any) -> dict[str, Any]:
        return {
            "stores": [{
                "store_id": "store-001",
                "traffic_summary": {
                    "average_visible_person_count": 8,
                    "peak_visible_person_count": 21,
                    "peak_queue_count_estimate": 9,
                },
                "order_summary": {
                    "total_order_count": 300,
                    "data_sources": ["synthetic_order_simulator"],
                },
            }],
        }

    def get_store_timeline(self, *_: Any) -> dict[str, Any]:
        return {
            "points": [
                {"start_at": "2026-08-01T02:00:00Z", "order_count": 18},
                {"start_at": "2026-08-01T03:00:00Z", "order_count": 34},
                {"start_at": "2026-08-01T04:00:00Z", "order_count": 25},
            ],
        }

    def compare_operations(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["arrival_profile"][1]["arrivals_per_hour"] == 34
        assert payload["current_staff_count"] == 1
        assert payload["max_staff_count"] == 4
        return _comparison()


class ToolCallingModels:
    def __init__(self) -> None:
        self.calls = 0

    def generate_content(self, **_: Any) -> Any:
        self.calls += 1
        if self.calls == 1:
            calls = [
                SimpleNamespace(name="get_store_operating_summary", args={}),
                SimpleNamespace(name="get_hourly_timeline", args={}),
            ]
        elif self.calls == 2:
            calls = [SimpleNamespace(name="compare_staffing_options", args={})]
        else:
            return SimpleNamespace(function_calls=[], text='{"summary":"직원 3명 권장"}')
        content = types.Content(
            role="model",
            parts=[types.Part.from_function_call(name=call.name, args={}) for call in calls],
        )
        return SimpleNamespace(
            function_calls=calls,
            text="",
            candidates=[SimpleNamespace(content=content)],
        )


class ToolCallingClient:
    def __init__(self) -> None:
        self.models = ToolCallingModels()


class RaisingModels:
    def generate_content(self, **_: Any) -> Any:
        raise RuntimeError("quota")


class RaisingClient:
    models = RaisingModels()


class RepeatingToolModels:
    def __init__(self) -> None:
        self.calls = 0

    def generate_content(self, **_: Any) -> Any:
        self.calls += 1
        call = SimpleNamespace(name="get_store_operating_summary", args={})
        content = types.Content(
            role="model",
            parts=[types.Part.from_function_call(name=call.name, args={})],
        )
        return SimpleNamespace(
            function_calls=[call],
            text="",
            candidates=[SimpleNamespace(content=content)],
        )


class RepeatingToolClient:
    def __init__(self) -> None:
        self.models = RepeatingToolModels()


def _request() -> OperationsAgentRequest:
    return OperationsAgentRequest(
        store_id="store-001",
        start_at=datetime(2026, 8, 1, tzinfo=timezone.utc),
        end_at=datetime(2026, 8, 2, tzinfo=timezone.utc),
    )


def test_peak_profile_uses_kst_hourly_orders() -> None:
    profile = build_peak_arrival_profile(FakeStoreClient().get_store_timeline(), 180)

    assert profile["source"] == "selected_period_hourly_orders"
    assert profile["window_label"] == "11:00~14:00 KST"
    assert profile["rates"] == [18, 34, 25]


def test_peak_profile_uses_presentation_fallback_without_orders() -> None:
    profile = build_peak_arrival_profile({"points": []}, 180)

    assert profile["source"] == "presentation_fallback"
    assert profile["window_label"] == "11:00~14:00 KST"
    assert profile["rates"] == [19.2, 30, 24]


def test_agent_streams_actual_tool_trace_and_verified_recommendation() -> None:
    agent = OperationsDecisionAgent(FakeStoreClient(), ToolCallingClient())
    events = list(agent.stream(_request()))

    assert [item["event"] for item in events].count("tool_started") == 3
    completed = events[-1]
    assert completed["event"] == "run_completed"
    assert completed["result"]["source"] == "gemini_tool_agent"
    assert completed["result"]["recommendation"]["recommended_staff_count"] == 3
    assert completed["result"]["recommendation"]["max_staff_count"] == 4
    assert completed["result"]["comparison"]["event_demand_trace_id"] == "demand-shared"


def test_agent_marks_rule_fallback_when_gemini_fails() -> None:
    agent = OperationsDecisionAgent(FakeStoreClient(), RaisingClient())
    events = list(agent.stream(_request()))

    assert any(item["event"] == "fallback_started" for item in events)
    assert events[-1]["result"]["source"] == "rule_fallback"
    assert events[-1]["result"]["model"] is None


def test_agent_stops_gemini_after_five_turns_and_finishes_with_rules() -> None:
    model_client = RepeatingToolClient()
    agent = OperationsDecisionAgent(FakeStoreClient(), model_client)
    events = list(agent.stream(_request()))

    assert model_client.models.calls == 5
    assert any(item["event"] == "fallback_started" for item in events)
    assert events[-1]["event"] == "run_completed"
    assert events[-1]["result"]["source"] == "rule_fallback"


def test_recommendation_reports_insufficient_maximum_staff() -> None:
    comparison = _comparison()
    comparison["max_staff_count"] = 4
    comparison["capacity_sufficient"] = False
    for option in comparison["staffing_options"]:
        option["meets_targets"] = False

    recommendation = _verified_recommendation(comparison)

    assert recommendation["recommended_staff_count"] == 4
    assert recommendation["capacity_sufficient"] is False
    assert "최대 직원 4명으로도" in recommendation["summary"]


def test_agent_request_rejects_current_staff_above_maximum() -> None:
    try:
        OperationsAgentRequest(**{
            **_request().model_dump(),
            "current_staff_count": 5,
            "max_staff_count": 4,
        })
    except ValueError as exc:
        assert "current_staff_count must not exceed max_staff_count" in str(exc)
    else:
        raise AssertionError("invalid staffing range was accepted")


class TransientError(Exception):
    def __init__(self, code: int) -> None:
        super().__init__(f"{code} transient")
        self.code = code


class RecordingModels:
    """모델 이름별로 정해 둔 동작(오류 또는 응답)을 순서대로 돌려준다."""

    def __init__(self, plan: dict[str, list[Any]]) -> None:
        self.plan = {model: list(steps) for model, steps in plan.items()}
        self.calls: list[str] = []
        self.tool_turn = 0

    def generate_content(self, *, model: str, **_: Any) -> Any:
        self.calls.append(model)
        step = self.plan[model].pop(0) if self.plan[model] else "tools"
        if isinstance(step, Exception):
            raise step
        return self._tool_turn()

    def _tool_turn(self) -> Any:
        self.tool_turn += 1
        if self.tool_turn == 1:
            names = ["get_store_operating_summary", "get_hourly_timeline"]
        elif self.tool_turn == 2:
            names = ["compare_staffing_options"]
        else:
            return SimpleNamespace(function_calls=[], text='{"summary":"직원 3명 권장"}')
        calls = [SimpleNamespace(name=name, args={}) for name in names]
        content = types.Content(
            role="model",
            parts=[types.Part.from_function_call(name=name, args={}) for name in names],
        )
        return SimpleNamespace(
            function_calls=calls,
            text="",
            candidates=[SimpleNamespace(content=content)],
        )


class RecordingClient:
    def __init__(self, plan: dict[str, list[Any]]) -> None:
        self.models = RecordingModels(plan)


def _agent_with(plan: dict[str, list[Any]], monkeypatch: Any) -> tuple[Any, RecordingClient, list[float]]:
    from aicc import operations_agent

    sleeps: list[float] = []
    monkeypatch.setattr(operations_agent, "_sleep", sleeps.append)
    client = RecordingClient(plan)
    agent = OperationsDecisionAgent(FakeStoreClient(), client)
    agent._settings = agent._settings.model_copy(update={
        "gemini_model": "primary",
        "gemini_fallback_model": "backup",
    })
    return agent, client, sleeps


def test_agent_retries_503_twice_then_succeeds(monkeypatch: Any) -> None:
    agent, client, sleeps = _agent_with(
        {"primary": [TransientError(503), TransientError(503)], "backup": []},
        monkeypatch,
    )
    events = list(agent.stream(_request()))

    assert client.models.calls[:3] == ["primary", "primary", "primary"]
    assert "backup" not in client.models.calls
    assert sleeps == [1.0, 2.0]
    assert events[-1]["result"]["source"] == "gemini_tool_agent"
    assert events[-1]["result"]["model"] == "primary"


def test_agent_uses_backup_model_after_retries_fail(monkeypatch: Any) -> None:
    agent, client, sleeps = _agent_with(
        {"primary": [TransientError(503)] * 3, "backup": []},
        monkeypatch,
    )
    events = list(agent.stream(_request()))

    assert client.models.calls[:4] == ["primary", "primary", "primary", "backup"]
    assert sleeps == [1.0, 2.0]
    assert events[-1]["result"]["source"] == "gemini_tool_agent"
    assert events[-1]["result"]["model"] == "backup"


def test_agent_falls_back_to_rules_only_when_everything_fails(monkeypatch: Any) -> None:
    agent, client, sleeps = _agent_with(
        {"primary": [TransientError(503)] * 3, "backup": [TransientError(503)]},
        monkeypatch,
    )
    events = list(agent.stream(_request()))

    # 기본 모델 3번(최초 1 + 재시도 2) → 예비 모델 1번 → 규칙 기반
    assert client.models.calls == ["primary", "primary", "primary", "backup"]
    assert sleeps == [1.0, 2.0]
    assert any(item["event"] == "fallback_started" for item in events)
    assert events[-1]["result"]["source"] == "rule_fallback"
    assert events[-1]["result"]["model"] is None


def test_agent_retries_transient_429_but_not_daily_quota(monkeypatch: Any) -> None:
    agent, client, _ = _agent_with(
        {"primary": [TransientError(429)], "backup": []}, monkeypatch,
    )
    list(agent.stream(_request()))
    assert client.models.calls[:2] == ["primary", "primary"]

    class DailyQuota(Exception):
        code = 429

    agent, client, sleeps = _agent_with(
        {"primary": [DailyQuota("RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel")]},
        monkeypatch,
    )
    events = list(agent.stream(_request()))
    assert client.models.calls == ["primary"]
    assert sleeps == []
    assert events[-1]["result"]["source"] == "rule_fallback"


def test_agent_does_not_retry_non_transient_error(monkeypatch: Any) -> None:
    agent, client, sleeps = _agent_with(
        {"primary": [RuntimeError("bad request")]}, monkeypatch,
    )
    events = list(agent.stream(_request()))

    assert client.models.calls == ["primary"]
    assert sleeps == []
    assert events[-1]["result"]["source"] == "rule_fallback"


def test_agent_stops_retrying_when_time_budget_is_used_up(monkeypatch: Any) -> None:
    from aicc import operations_agent

    agent, client, _ = _agent_with(
        {"primary": [TransientError(503)] * 3, "backup": []}, monkeypatch,
    )
    clock = iter([0.0, 0.0, 0.0] + [100.0] * 50)  # 첫 호출 직후 예산(40초)을 넘긴 것으로 처리
    monkeypatch.setattr(operations_agent, "_monotonic", lambda: next(clock))

    events = list(agent.stream(_request()))

    assert client.models.calls == ["primary"]
    assert events[-1]["result"]["source"] == "rule_fallback"
