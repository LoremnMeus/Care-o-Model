from __future__ import annotations

from typing import Any

from careo.schemas.action import Action
from careo.schemas.clinical_event import ClinicalEvent
from careo.schemas.observation import Observation
from careo.schemas.trajectory import Step, Trajectory


def observation_from_dict(payload: dict[str, Any]) -> Observation:
    return Observation(
        concept=str(payload["concept"]),
        value=payload.get("value"),
        status=str(payload.get("status", "observed")),
        unit=payload.get("unit"),
        time_delta=float(payload.get("time_delta", 0.0)),
        provenance=str(payload.get("provenance", payload.get("source", "unknown"))),
        modality=str(payload.get("modality", "numeric")),
    )


def observation_to_dict(observation: Observation) -> dict[str, Any]:
    return {
        "concept": observation.concept,
        "value": observation.value,
        "status": observation.status,
        "unit": observation.unit,
        "time_delta": observation.time_delta,
        "provenance": observation.provenance,
        "modality": observation.modality,
    }


def trajectory_to_dict(trajectory: Trajectory) -> dict[str, Any]:
    steps = []
    for step in trajectory.steps:
        payload: dict[str, Any] = {
            "step": step.step,
            "available_evidence": [observation_to_dict(item) for item in step.available_evidence],
            "supervision_mask": dict(step.supervision_mask),
            "elapsed_time": step.elapsed_time,
            "evidence_time": step.evidence_time,
        }
        if step.action is not None:
            payload["action"] = {
                "type": step.action.type,
                "target": step.action.target,
                "time_horizon": step.action.time_horizon,
            }
        if step.returned_observation is not None:
            payload["returned_observation"] = observation_to_dict(step.returned_observation)
        if step.clinical_transition is not None:
            event = step.clinical_transition
            payload["clinical_transition"] = {
                "process_stage": event.process_stage,
                "transition": event.transition,
                "disposition": event.disposition,
                "reason": event.reason,
            }
        steps.append(payload)
    return {
        "patient_id": trajectory.patient_id,
        "episode_id": trajectory.episode_id,
        "source": trajectory.source,
        "steps": steps,
    }


def trajectory_from_dict(payload: dict[str, Any]) -> Trajectory:
    steps = []
    for raw in payload["steps"]:
        evidence = tuple(
            observation_from_dict(item) for item in raw.get("available_evidence", [])
        )
        action = None
        if raw.get("action") is not None:
            action_payload = raw["action"]
            action = Action(
                type=str(action_payload["type"]),
                target=str(action_payload["target"]),
                time_horizon=float(action_payload.get("time_horizon", raw.get("elapsed_time", 0.0))),
            )
        observation = None
        if raw.get("returned_observation") is not None:
            observation = observation_from_dict(raw["returned_observation"])
        event = None
        if raw.get("clinical_transition") is not None:
            event_payload = raw["clinical_transition"]
            event = ClinicalEvent(
                process_stage=event_payload.get("process_stage", event_payload.get("stage")),
                transition=event_payload.get("transition", event_payload.get("target")),
                disposition=event_payload.get("disposition"),
                reason=event_payload.get("reason"),
            )
        steps.append(
            Step(
                step=int(raw.get("step", len(steps))),
                available_evidence=evidence,
                action=action,
                returned_observation=observation,
                clinical_transition=event,
                supervision_mask=dict(raw.get("supervision_mask", {})),
                elapsed_time=float(raw.get("elapsed_time", 0.0)),
                evidence_time=raw.get("evidence_time"),
            )
        )
    return Trajectory(
        patient_id=str(payload["patient_id"]),
        episode_id=str(payload["episode_id"]),
        source=str(payload["source"]),
        steps=tuple(steps),
    )
