"""Verify bounded, manually triggered trace evaluation and dashboard configuration."""

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import yaml

from autographrs.assistant.evaluation import SCORER_NAME, evaluate_traces, parse_trace_limit

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("value", ["", "0", "101", "-1", "1.5", "invalid"])
def test_trace_limit_rejects_invalid_batches(value: str) -> None:
    """Prevent accidentally unbounded or malformed evaluation runs."""
    with pytest.raises(ValueError, match="between 1 and 100"):
        parse_trace_limit(value)


@pytest.mark.parametrize("value", [1, 10, 100])
def test_trace_limit_accepts_supported_range(value: int) -> None:
    """Support the default and both boundaries."""
    assert parse_trace_limit(str(value)) == value


def test_evaluate_existing_traces_and_do_not_run_empty_batches() -> None:
    """Evaluate original traces only when there are candidates."""
    with (
        patch("autographrs.assistant.evaluation.mlflow.get_trace", side_effect=["trace-a", "trace-b"]) as get_trace,
        patch("autographrs.assistant.evaluation.Guidelines") as guidelines,
        patch("autographrs.assistant.evaluation.mlflow.genai.evaluate") as evaluate,
    ):
        evaluate_traces([], "databricks:/example")
        get_trace.assert_not_called()
        evaluate.assert_not_called()
        evaluate.return_value.result_df = pd.DataFrame({f"{SCORER_NAME}/value": ["yes", "no"]})
        evaluate_traces(["a", "b"], "databricks:/example")
        assert [call.args[0] for call in get_trace.call_args_list] == ["a", "b"]
        assert guidelines.call_args.kwargs["name"] == SCORER_NAME
        evaluate.assert_called_once_with(data=["trace-a", "trace-b"], scorers=[guidelines.return_value])


def test_evaluation_fails_if_a_trace_is_missing() -> None:
    """Never mark a partially retrieved batch as successful."""
    with (
        patch("autographrs.assistant.evaluation.mlflow.get_trace", return_value=None),
        patch("autographrs.assistant.evaluation.mlflow.genai.evaluate") as evaluate,
        pytest.raises(RuntimeError, match="retrieve all"),
    ):
        evaluate_traces(["missing"], "databricks:/example")
    evaluate.assert_not_called()


def test_evaluation_exposes_scorer_failures_without_confusing_no_with_error() -> None:
    """A negative assessment is a result; a scorer error fails the job."""
    with (
        patch("autographrs.assistant.evaluation.mlflow.get_trace", return_value="trace"),
        patch("autographrs.assistant.evaluation.Guidelines"),
        patch("autographrs.assistant.evaluation.mlflow.genai.evaluate") as evaluate,
    ):
        evaluate.return_value.result_df = pd.DataFrame(
            {f"{SCORER_NAME}/value": [None], f"{SCORER_NAME}/error_message": ["judge unavailable"]}
        )
        with pytest.raises(RuntimeError, match="evaluations failed"):
            evaluate_traces(["a"], "databricks:/example")


def test_manual_job_and_dashboard_are_environment_scoped() -> None:
    """The manual limit is the only job parameter and each dashboard uses its own catalog."""
    bundle = yaml.safe_load((ROOT / "databricks.yml").read_text(encoding="utf-8"))
    resource = yaml.safe_load((ROOT / "resources" / "assistant_monitoring.yml").read_text(encoding="utf-8"))
    job = resource["resources"]["jobs"]["evaluate_assistant"]
    dashboard = resource["resources"]["dashboards"]["assistant_monitoring"]
    assert "schedule" not in job
    assert job["max_concurrent_runs"] == 1
    assert job["parameters"] == [{"name": "max_traces", "default": "10"}]
    params = job["tasks"][0]["notebook_task"]["base_parameters"]
    assert params == {
        "env": "${bundle.target}",
        "max_traces": "{{job.parameters.max_traces}}",
        "experiment_id": "${var.assistant_experiment_id}",
    }
    assert dashboard["dataset_catalog"] == "${var.monitoring_catalog}"
    assert dashboard["dataset_schema"] == "${var.monitoring_schema}"
    doc = json.loads(
        (ROOT / "resources" / "dashboards" / "assistant_monitoring.lvdash.json").read_text(encoding="utf-8")
    )
    query = "".join(doc["datasets"][0]["queryLines"])
    assert SCORER_NAME in query
    assert "root.parent_span_id IS NULL" in query
    assert "autograph.app_name" in query
    for env in ("dev", "acc", "prd"):
        variables = bundle["targets"][env]["variables"]
        assert variables["monitoring_catalog"] == f"llmops_{env}"
        assert variables["assistant_experiment_id"] in query


def test_dashboard_query_lines_preserve_sql_whitespace() -> None:
    """AI/BI concatenates queryLines verbatim rather than inserting line breaks."""
    doc = json.loads(
        (ROOT / "resources" / "dashboards" / "assistant_monitoring.lvdash.json").read_text(encoding="utf-8")
    )
    for dataset in doc["datasets"]:
        lines = dataset["queryLines"]
        assert lines
        assert all(line.endswith("\n") for line in lines[:-1]), dataset["name"]
        assert "".join(lines) == "\n".join(line.rstrip("\n") for line in lines)


def test_dashboard_user_facing_labels_are_english() -> None:
    """Keep translated dashboard headings and fields alongside unchanged dataset keys."""
    doc = json.loads(
        (ROOT / "resources" / "dashboards" / "assistant_monitoring.lvdash.json").read_text(encoding="utf-8")
    )
    widgets = {item["widget"]["name"]: item["widget"] for item in doc["pages"][0]["layout"]}
    assert widgets["heading"]["multilineTextboxSpec"]["lines"][0] == "# AutoGraph — monitoring"
    assert widgets["summary"]["spec"]["frame"]["title"] == "Summary"
    assert widgets["trace_details"]["spec"]["frame"]["title"] == "Trace details"
    assert widgets["http_summary"]["spec"]["frame"]["title"] == "Requests and duration by route and status"
    assert {dataset["name"] for dataset in doc["datasets"]} == {"assistant_traces", "http_metrics"}
