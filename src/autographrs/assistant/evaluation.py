"""Selection and evaluation of existing assistant traces."""

import mlflow
from mlflow.genai.scorers import Guidelines

SCORER_NAME = "autograph_response_relevance"


def parse_trace_limit(value: str) -> int:
    """Reject invalid or excessive manual evaluation batches."""
    try:
        limit = int(value)
    except ValueError:
        raise ValueError("max_traces must be an integer between 1 and 100") from None
    if not 1 <= limit <= 100:
        raise ValueError("max_traces must be an integer between 1 and 100")
    return limit


def evaluate_traces(trace_ids: list[str], model: str) -> None:
    """Evaluate the response's relevance; assessments are stored on the original traces."""
    if not trace_ids:
        return
    traces = [mlflow.get_trace(trace_id) for trace_id in trace_ids]
    if any(trace is None for trace in traces):
        raise RuntimeError("Could not retrieve all selected traces")
    scorer = Guidelines(
        name=SCORER_NAME,
        guidelines=[
            "The response addresses the user's question or clearly explains why it cannot be answered.",
            "Do not infer factual correctness or citation validity from relevance alone.",
        ],
        model=model,
    )
    result = mlflow.genai.evaluate(data=traces, scorers=[scorer])
    frame = result.result_df
    value_column = f"{SCORER_NAME}/value"
    error_column = f"{SCORER_NAME}/error_message"
    if frame is None or len(frame) != len(traces) or value_column not in frame:
        raise RuntimeError("MLflow did not return one relevance assessment per selected trace")
    if error_column in frame and frame[error_column].notna().any():
        raise RuntimeError("One or more relevance evaluations failed; inspect the MLflow assessment errors")
    if not frame[value_column].isin(["yes", "no", "true", "false", "pass", "fail", True, False]).all():
        raise RuntimeError("MLflow returned missing or unrecognized relevance assessments")
    print(f"Evaluation completed for {len(traces)} traces. Metrics: {result.metrics}")
