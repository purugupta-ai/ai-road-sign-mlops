"""Monitoring as a Prefect flow: drift check, report in the dashboard, and a retraining recommendation that waits for a person.

    python -m src.orchestration.monitoring_run                 # check now
Scheduled daily by the "monitoring-check" deployment. A recommendation pauses the run in the Prefect dashboard
("Resume" opens a form: approve or reject). Approving starts data -> train -> compare -> register; the register step
still leaves a better model as 'pending-approval', so production changes only when you approve that too.
"""
from __future__ import annotations

from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.input import RunInput

from src.monitoring import decision as dec
from src.monitoring import reference
from src.monitoring import run as monitoring
from src.orchestration import reports

RETRAIN_STAGES = ["data", "train", "compare", "register"]


class RetrainApproval(RunInput):
    approve: bool = False
    by: str = ""


def ask_approval(decision: dict, hours: float) -> RetrainApproval | None:
    """Pause this run until a person answers in the dashboard. None when nobody answered in time."""
    from prefect.flow_runs import pause_flow_run
    get_run_logger().warning("Retraining recommended: " + "; ".join(decision["reasons"]) + ". Open this run in the Prefect dashboard and press Resume.")
    try:
        return pause_flow_run(wait_for_input=RetrainApproval, timeout=int(hours * 3600), key="approve-retraining")
    except Exception as error:                                           # noqa: BLE001 - a timeout leaves the recommendation pending
        get_run_logger().info(f"No answer ({error.__class__.__name__}): the recommendation stays pending.")
        return None


def handle_answer(decision_path: str, answer: RetrainApproval | None, start_retraining: bool, retrain) -> dict:
    """Record the person's answer; start retraining only after an approval."""
    if answer is None:
        return {"status": "pending_approval", "retraining": None}
    done = dec.resolve_decision(Path(decision_path), bool(answer.approve), answer.by or "unknown")
    started = retrain() if (answer.approve and start_retraining) else None
    return {"status": done["status"], "retraining": started}


@task(name="retrain after approval")
def retrain_task() -> dict:
    from src.orchestration.pipeline_flow import pipeline_flow
    return pipeline_flow(stages=RETRAIN_STAGES, profile="full", only_if_data_changed=False, approve=False)


@flow(name="road-sign-monitoring", log_prints=True)
def monitoring_flow(wait_for_approval: bool = True, approval_hours: float = 72, start_retraining: bool = True, rebuild_reference: bool = False) -> dict:
    """wait_for_approval: pause on a recommendation. approval_hours: how long to wait. start_retraining: run the pipeline after an approval."""
    mcfg = monitoring.load_config()
    card, version = monitoring.production_card()
    try:
        _, meta = reference.load(mcfg)
        stale = meta["version"] != version
    except reference.ReferenceError:
        stale = True
    if stale or rebuild_reference:
        print(f"Building the reference for production version {version}")
        reference.build(card, version, mcfg)
    result = monitoring.check(mcfg, card)
    drift, decision = result["drift"], result["decision"]
    print(f"Status: {drift['status']}  drifted: {drift['drifted'] or 'none'}  retraining recommended: {decision['recommend_retrain']}")
    reports.publish(result["report"], "monitoring", "drift check and retraining recommendation")
    outcome = {"status": drift["status"], "recommend_retrain": decision["recommend_retrain"], "report": result["report"], "answer": None}
    if decision["recommend_retrain"] and wait_for_approval and result["decision_path"]:
        outcome["answer"] = handle_answer(result["decision_path"], ask_approval(decision, approval_hours), start_retraining, retrain_task)
    return outcome
