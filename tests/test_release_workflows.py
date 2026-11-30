"""Verify release gates and separation of deployment and runtime identities."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> dict:
    return yaml.load((ROOT / path).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_ci_installs_locked_app_dependencies_and_runs_checks() -> None:
    """CI and release candidates run the same locked pre-commit and pytest checks."""
    ci = _read(".github/workflows/ci.yml")
    assert "workflow_call" in ci["on"]
    steps = ci["jobs"]["test"]["steps"]
    commands = [step["run"] for step in steps if "run" in step]
    assert "uv sync --frozen --no-dev --extra ci --extra app" in commands
    assert any("pre-commit run --all-files" in command for command in commands)
    assert any("pytest" in command for command in commands)


def test_manual_release_requires_ci_acceptance_and_production_environment() -> None:
    """Production follows acceptance and uses an environment-specific federated identity."""
    cd = _read(".github/workflows/cd.yml")
    assert set(cd["on"]) == {"workflow_dispatch"}
    assert cd["jobs"]["ci"]["if"] == "github.ref == 'refs/heads/main'"
    assert cd["jobs"]["acc"]["needs"] == "ci"
    assert cd["jobs"]["prd"]["needs"] == "acc"
    assert cd["jobs"]["prd"]["with"]["target"] == "prd"
    deploy = _read(".github/workflows/deploy-environment.yml")["jobs"]["deploy"]
    assert deploy["environment"] == "${{ inputs.target }}"
    assert deploy["permissions"]["id-token"] == "write"
    assert deploy["env"]["DATABRICKS_AUTH_TYPE"] == "github-oidc"
    assert deploy["env"]["BUNDLE_VAR_assistant_deploy_principal"] == "${{ vars.DATABRICKS_CLIENT_ID }}"
    commands = "\n".join(step.get("run", "") for step in deploy["steps"])
    assert "databricks bundle validate" in commands
    assert "databricks bundle deploy" in commands
    assert "databricks bundle run" in commands and "refresh_assistant" in commands
    assert deploy["steps"][-1]["if"] == "${{ inputs.target == 'prd' }}"
    folder_step = next(step for step in deploy["steps"] if step["name"] == "Grant read access to deployed files")
    assert ".workspace.file_path" in folder_step["run"]
    assert "databricks permissions update directories" in folder_step["run"]
    assert 'permission_level: "CAN_READ"' in folder_step["run"]
    assert "$BUNDLE_VAR_assistant_owner" in folder_step["run"]
    assert deploy["steps"].index(folder_step) > next(
        index for index, step in enumerate(deploy["steps"]) if step["name"] == "Deploy bundle resources"
    )


def test_targets_grant_app_management_to_correct_principal_type() -> None:
    """Use a service-principal ACL for deployment, without changing dev's user ACL."""
    bundle = _read("databricks.yml")
    app = _read("resources/bibliographic_assistant.yml")["resources"]["apps"]["bibliographic_assistant"]
    assert "permissions" not in app
    dev_acl = bundle["targets"]["dev"]["resources"]["apps"]["bibliographic_assistant"]["permissions"]
    assert dev_acl == [{"user_name": "${workspace.current_user.userName}", "level": "CAN_MANAGE"}]
    for target in ("acc", "prd"):
        acl = bundle["targets"][target]["resources"]["apps"]["bibliographic_assistant"]["permissions"]
        assert acl == [{"service_principal_name": "${var.assistant_deploy_principal}", "level": "CAN_MANAGE"}]


def test_release_jobs_grant_only_evaluation_run_access() -> None:
    """Only the deliberately invoked evaluation job grants the owner run access."""
    bundle = _read("databricks.yml")
    jobs = set()
    for path in (ROOT / "resources").glob("*.yml"):
        jobs.update(_read(str(path.relative_to(ROOT))).get("resources", {}).get("jobs", {}))
    for target in ("acc", "prd"):
        target_jobs = bundle["targets"][target]["resources"]["jobs"]
        assert set(target_jobs) == jobs
        for name, job in target_jobs.items():
            level = "CAN_MANAGE_RUN" if name == "evaluate_assistant" else "CAN_VIEW"
            assert job["permissions"] == [{"user_name": "${var.assistant_owner}", "level": level}]
        assert bundle["targets"][target]["resources"]["dashboards"]["assistant_monitoring"]["permissions"] == [
            {"user_name": "${var.assistant_owner}", "level": "CAN_RUN"}
        ]
