"""Quarterly report-only refit of the lottery sales/popularity constants.

The lottery's only honest model is the EV/sharing model: the advertised
jackpot, its cash value, taxes, and expected co-winner sharing. Two of its
inputs were fitted from real Mega Millions winners data in 2026-08
(`scripts/fit_lottery_sales_popularity.py`): the ticket-sales curve and the
number-popularity coefficients. The daily winners ingest keeps adding draws,
so the fit is re-run here every quarter and the report lands in the Airflow
task log for a human to read.

This DAG deliberately does NOT change serving constants. The harness's own
rule is that `lottery_ev.SALES_ANCHORS` / `lottery_analysis.popularity_score`
are updated by hand only when the evidence is decisive. A non-zero exit
(missing DB, broken feed, parse failure) turns the task red and pages through
the shared Telegram failure callback.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG
from alerting import notify_failure  # shared Telegram failure alerting

default_args = {
    "owner": "auspex",
    "on_failure_callback": notify_failure,
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

with DAG(
    dag_id="lottery_fit_report",
    description="Quarterly report-only refit of the lottery sales/popularity curve",
    default_args=default_args,
    start_date=datetime(2026, 12, 1),
    schedule="0 6 1 */3 *",  # 06:00 UTC on the 1st of Jan/Apr/Jul/Oct
    catchup=False,
    max_active_runs=1,
    # New DAGs start paused on this deployment; a paused report is a silent
    # missing signal, so this one starts live.
    is_paused_upon_creation=False,
    tags=["auspex", "lottery", "report"],
) as dag:

    DOCKER_EXEC = "docker compose -f /opt/auspex/docker-compose.yml exec -T api"

    fit_report = BashOperator(
        task_id="fit_lottery_sales_popularity",
        bash_command=f"{DOCKER_EXEC} python /app/scripts/fit_lottery_sales_popularity.py",
        execution_timeout=timedelta(minutes=15),
    )
