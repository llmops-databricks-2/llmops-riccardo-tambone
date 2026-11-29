"""Job-only collection handoff and controlled App lifecycle; never invoked by assistant tools."""

import time
from datetime import timedelta
from typing import Literal

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.apps import (
    App,
    AppDeployment,
    AppDeploymentMode,
    AppDeploymentState,
    ApplicationState,
    ComputeState,
    EnvVar,
)
from databricks.sdk.service.jobs import RunResultState
from loguru import logger
from pydantic import Field, field_validator

from autographrs.assistant.models import StrictModel
from autographrs.storage.delta import _validate_run_id


class CollectionOutput(StrictModel):
    """Small versioned notebook exit payload for a successfully published collection."""

    version: Literal[1] = 1
    env: Literal["dev", "acc", "prd"]
    run_id: str = Field(min_length=1, max_length=160)
    graph_build_id: str = Field(min_length=1, max_length=160)

    @field_validator("run_id", "graph_build_id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        """Use the same identifier contract as the snapshot stores."""
        return _validate_run_id(value)


def resolve_collection(
    workspace: WorkspaceClient, pipeline_task_run_id: int, pipeline_job_id: int, env: str
) -> tuple[int, CollectionOutput]:
    """Resolve the exact Run Job task's child and its successful graph task, never the latest run."""
    if pipeline_task_run_id <= 0 or pipeline_job_id <= 0:
        raise ValueError("Positive Databricks task run and pipeline job IDs are required")
    output = workspace.jobs.get_run_output(pipeline_task_run_id)
    wrapper_state = output.metadata.state if output.metadata else None
    if (
        not output.run_job_output
        or not output.run_job_output.run_id
        or (wrapper_state and wrapper_state.result_state != RunResultState.SUCCESS)
        or (output.error and not wrapper_state)
    ):
        raise ValueError("Pipeline task has no successful child run output; deploy the updated pipeline first")
    child_id = output.run_job_output.run_id
    token = None
    seen_tokens: set[str] = set()
    graph_tasks = []
    while True:
        child = workspace.jobs.get_run(child_id, page_token=token)
        if (
            child.run_id != child_id
            or child.job_id != pipeline_job_id
            or not child.state
            or child.state.result_state != RunResultState.SUCCESS
        ):
            raise ValueError("Referenced pipeline execution is not a successful run of the expected job")
        graph_tasks.extend(task for task in (child.tasks or []) if task.task_key == "build_graph")
        token = child.next_page_token
        if not token:
            break
        if token in seen_tokens:
            raise ValueError("Pipeline enumeration returned a repeated pagination token")
        seen_tokens.add(token)
    if len(graph_tasks) != 1:
        raise ValueError("Expected exactly one build_graph task in the child execution")
    task = graph_tasks[0]
    if not task.run_id or not task.state or task.state.result_state != RunResultState.SUCCESS:
        raise ValueError("Child graph task is not successful")
    graph_output = workspace.jobs.get_run_output(task.run_id)
    notebook = graph_output.notebook_output
    if graph_output.error or not notebook or notebook.truncated or not notebook.result:
        raise ValueError("Child graph output is missing, failed or truncated")
    if len(notebook.result) > 4096:
        raise ValueError("Child graph output exceeds its 4096-character contract")
    collection = CollectionOutput.model_validate_json(notebook.result)
    if collection.env != env:
        raise ValueError("Child collection belongs to a different environment")
    logger.info(
        "Resolved pipeline execution {} to collection {} / {}", child_id, collection.run_id, collection.graph_build_id
    )
    return child_id, collection


def stop_assistant(workspace: WorkspaceClient, app_name: str) -> None:
    """Wait for confirmed stopped compute before any setup can modify grants or Genie."""
    app = workspace.apps.get(app_name)
    if app.pending_deployment:
        raise ValueError("App has a pending deployment; finish it before changing collection")
    if app.compute_status and app.compute_status.state == ComputeState.STOPPED:
        logger.info("Assistant {} is already stopped", app_name)
        return
    stopped = workspace.apps.stop(app_name).result(timeout=timedelta(minutes=20))
    if not stopped.compute_status or stopped.compute_status.state != ComputeState.STOPPED:
        raise RuntimeError("App stop did not confirm stopped compute; setup must not run")
    logger.info("Assistant {} stopped; collection setup may proceed", app_name)


def _wait_for_running(workspace: WorkspaceClient, app_name: str) -> App:
    deadline = time.monotonic() + 180
    while True:
        app = workspace.apps.get(app_name)
        compute = app.compute_status.state if app.compute_status else None
        application = app.app_status.state if app.app_status else None
        if compute in (ComputeState.ERROR, ComputeState.STOPPED) or application == ApplicationState.CRASHED:
            raise RuntimeError("Assistant failed to start; inspect App logs and repair the start task")
        if compute == ComputeState.ACTIVE and application == ApplicationState.RUNNING:
            return app
        if time.monotonic() >= deadline:
            raise TimeoutError("Assistant did not reach running state within 180 seconds")
        time.sleep(3)


def _ensure_compute_active(workspace: WorkspaceClient, app_name: str, app: App) -> App:
    deadline = time.monotonic() + 180
    last_state: ComputeState | None = None
    while True:
        if app.pending_deployment:
            raise ValueError("App has a pending deployment; wait before starting it")
        state = app.compute_status.state if app.compute_status else None
        if state != last_state:
            logger.info("Assistant {} compute state: {}", app_name, state)
            last_state = state
        if state == ComputeState.ACTIVE:
            return app
        if state == ComputeState.STOPPED:
            logger.info("Requesting start of assistant {}", app_name)
            waiter = workspace.apps.start(app_name)
            logger.info("Start accepted for assistant {}; waiting for ACTIVE compute", app_name)
            started = waiter.result(timeout=timedelta(minutes=20))
            if not started.compute_status or started.compute_status.state != ComputeState.ACTIVE:
                raise RuntimeError("App start did not confirm active compute; deployment must not run")
            return started
        if state in (ComputeState.ERROR, ComputeState.DELETING):
            raise RuntimeError(f"App compute is in {state.value} state; inspect App status before retrying")
        if time.monotonic() >= deadline:
            raise TimeoutError("App compute did not reach a startable state within 180 seconds")
        time.sleep(3)
        app = workspace.apps.get(app_name)


def start_assistant(
    workspace: WorkspaceClient,
    app_name: str,
    collection: CollectionOutput,
    source_code_path: str,
    command: list[str],
    experiment_id: str,
    *,
    deploy_revision: bool = False,
) -> None:
    """Restart the existing deployment, or deploy Bundle sources once after the first successful setup."""
    app = workspace.apps.get(app_name)
    if app.pending_deployment:
        raise ValueError("App has a pending deployment; wait before starting it")
    deployment: AppDeployment | None = None
    needs_deploy = not app.active_deployment or deploy_revision
    if needs_deploy and (
        not source_code_path.startswith("/Workspace/")
        or not command
        or not all(isinstance(part, str) and part for part in command)
        or not experiment_id.strip()
    ):
        raise ValueError("App deployment requires Bundle workspace sources, command and MLflow experiment ID")
    app = _ensure_compute_active(workspace, app_name, app)
    if needs_deploy:
        logger.info("Preparing assistant {} deployment after confirming active compute", app_name)
        for previous in (app.active_deployment, app.pending_deployment):
            if previous and previous.status and previous.status.state == AppDeploymentState.IN_PROGRESS:
                if not previous.deployment_id:
                    raise RuntimeError("In-progress App deployment has no ID")
                workspace.apps.wait_get_deployment_app_succeeded(
                    app_name, previous.deployment_id, timeout=timedelta(minutes=20)
                )
            elif previous is app.pending_deployment and previous:
                raise RuntimeError("App has a pending deployment; wait before deploying a new revision")
        deployment = workspace.apps.deploy(
            app_name,
            AppDeployment(
                source_code_path=source_code_path,
                mode=AppDeploymentMode.SNAPSHOT,
                command=command,
                env_vars=[
                    EnvVar(name="UV_NO_DEV", value="true"),
                    EnvVar(name="AUTOGRAPHRS_ENV", value=collection.env),
                    EnvVar(name="AUTOGRAPHRS_APP_NAME", value=app_name),
                    EnvVar(name="MLFLOW_TRACKING_URI", value="databricks"),
                    EnvVar(name="MLFLOW_EXPERIMENT_ID", value=experiment_id),
                    EnvVar(name="MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", value="true"),
                    EnvVar(name="MLFLOW_HTTP_REQUEST_TIMEOUT", value="10"),
                    EnvVar(name="MLFLOW_HTTP_REQUEST_MAX_RETRIES", value="1"),
                ],
            ),
        ).result(timeout=timedelta(minutes=20))
        logger.info("Assistant {} deployment completed", app_name)
    logger.info("Checking assistant {} compute and application status", app_name)
    if deploy_revision and (not deployment or not deployment.deployment_id):
        raise RuntimeError("App deployment did not return a deployment ID")
    running = _wait_for_running(workspace, app_name)
    if (
        deploy_revision
        and deployment
        and (
            running.pending_deployment
            or not running.active_deployment
            or running.active_deployment.deployment_id != deployment.deployment_id
        )
    ):
        raise RuntimeError("Running App does not have the requested deployment active")
    logger.warning(
        "App process is running; collection access, answer and MLflow trace still require human OAuth verification"
    )
