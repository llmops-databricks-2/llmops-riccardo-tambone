# Databricks notebook source
"""Run an explicitly requested, bounded relevance evaluation on existing traces."""

import os

import mlflow
from databricks.sdk.runtime import dbutils
from pyspark.sql import SparkSession

from autographrs.assistant.evaluation import SCORER_NAME, evaluate_traces, parse_trace_limit
from autographrs.config import load_config

for name in ("env", "max_traces", "experiment_id"):
    dbutils.widgets.text(name, "")
env = dbutils.widgets.get("env").strip()
limit = parse_trace_limit(dbutils.widgets.get("max_traces").strip())
experiment_id = dbutils.widgets.get("experiment_id").strip()
if not experiment_id.isdecimal():
    raise ValueError("experiment_id must be a numeric MLflow experiment ID")
config = load_config("../../project_config.yml", env=env)
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = config.warehouse_id
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(experiment_id=experiment_id)
spark = SparkSession.builder.getOrCreate()

spans = f"`{config.catalog}`.`{config.db_schema}`.`llmops_otel_spans`"
annotations = f"`{config.catalog}`.`{config.db_schema}`.`llmops_otel_annotations`"
rows = spark.sql(
    f"""
    SELECT root.trace_id
    FROM {spans} root
    WHERE root.parent_span_id IS NULL AND root.name = 'autograph.chat'
      AND root.status.code IN ('OK', 'STATUS_CODE_OK')
      AND try_cast(root.attributes:['autograph.app_name'] AS STRING) = :app_name
      AND try_cast(root.attributes:['mlflow.experimentId'] AS STRING) = :experiment_id
      AND NOT EXISTS (
          SELECT 1 FROM {annotations} a
          WHERE a.target_type = 'TRACE' AND a.target_id = root.trace_id
            AND a.annotation_type = 'FEEDBACK' AND a.name = :scorer_name
            AND a.deleted_at IS NULL AND a.value IS NOT NULL
            AND coalesce(try_cast(a.metadata:['mlflow.valid'] AS BOOLEAN), true)
            AND lower(try_cast(a.value AS STRING)) IN ('yes', 'no', 'true', 'false', 'pass', 'fail')
      )
    ORDER BY root.time ASC, root.trace_id ASC
    LIMIT :trace_limit
    """,
    args={
        "app_name": f"autographrs-rtambone-{env}",
        "experiment_id": experiment_id,
        "scorer_name": SCORER_NAME,
        "trace_limit": limit,
    },
).collect()
if rows:
    evaluate_traces([row.trace_id for row in rows], f"databricks:/{config.llm_endpoint}")
else:
    print("No successful assistant traces are awaiting relevance evaluation.")
