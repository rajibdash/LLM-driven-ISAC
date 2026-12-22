# Author: Rajib Dash
"""Slow-loop agent: turns drift reports into validated PHY tool calls."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import jsonschema

from ..config import Environment
from .agent_tools import PhyToolbox, ToolResult
from .env_monitor_agent import DriftReport
from .prompt_constructor import to_json

DECISION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reasoning", "actions"],
    "properties": {
        "reasoning": {"type": "string"},
        "actions": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tool", "arguments"],
                "properties": {
                    "tool": {"enum": ["set_beamwidth", "set_pilot_stride", "set_pilot_boost",
                                      "set_control_ratio", "set_waveform"]},
                    "arguments": {"type": "object"},
                },
            },
        },
    },
}


# Below this share of expected paths the rules strengthen the pilots.
_MIN_PATHS_SHARE = 0.97


@dataclass
class AgentOutcome:
    decision: dict
    source: str  # "llm" or "rules"
    results: list[ToolResult]
    env: Environment


def rule_policy(report: DriftReport, env: Environment) -> dict:
    """Deterministic policy, also the fallback when an LLM reply is unusable.

    Extra pilots cost data rate, so drift alone is no reason to act: the policy strengthens the
    pilots only when the receiver finds fewer paths than there are users plus the LoS path.
    """
    expected = env.sim_config().n_users + 1
    found = report.telemetry["paths_found"]
    drift = f"regimes: {', '.join(report.regimes) or 'none'}"
    if found >= _MIN_PATHS_SHARE * expected:
        return {"reasoning": f"{drift}; {found:.1f} of {expected} paths found, keep configuration",
                "actions": []}
    if env.sim_config().waveform == "otfs":
        action = {"tool": "set_pilot_boost", "arguments": {"db": 26}}
    else:
        action = {"tool": "set_pilot_stride", "arguments": {"stride": 2}}
    return {"reasoning": f"{drift}; only {found:.1f} of {expected} paths found, strengthen pilots",
            "actions": [action]}


def build_agent_prompt(context: dict, report: DriftReport) -> str:
    return (
        "You control an integrated sensing and communication radio.\n"
        f"Context: {to_json(context)}\n"
        f"Detected regimes: {json.dumps(report.regimes)}\n"
        f"Telemetry: {json.dumps(report.telemetry)}\n"
        "Tools: set_beamwidth(degrees), set_pilot_stride(stride: 2 or 4, OFDM), "
        "set_pilot_boost(db: 10 to 28, OTFS), "
        "set_control_ratio(ratio: 0 to 0.25), set_waveform(waveform: ofdm or otfs).\n"
        f"Reply with one JSON object matching this schema and nothing else:\n"
        f"{json.dumps(DECISION_SCHEMA)}\n"
    )


def parse_decision(reply: str) -> dict:
    """Extracts and validates the JSON object in a model reply; raises ValueError if invalid."""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise ValueError("reply contains no JSON object")
    try:
        decision = json.loads(reply[start:end + 1])
        jsonschema.validate(decision, DECISION_SCHEMA)
    except (json.JSONDecodeError, jsonschema.ValidationError) as error:
        raise ValueError(f"invalid decision: {error}") from error
    return decision


def huggingface_generator(name: str, max_new_tokens: int = 256) -> Callable[[str], str]:
    """Text generator for the agent. Use an instruction-tuned model."""
    from transformers import pipeline

    generate = pipeline("text-generation", model=name)

    def run(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        reply = generate(messages, max_new_tokens=max_new_tokens, do_sample=False)
        return reply[0]["generated_text"][-1]["content"]

    return run


class SemanticISACAgent:
    """Asks the LLM (if any) for a decision, validates it, and applies it through guardrails."""

    def __init__(self, llm: Callable[[str], str] | None = None,
                 allowed_waveforms: tuple[str, ...] = ("ofdm", "otfs")):
        self.llm = llm
        self.allowed_waveforms = allowed_waveforms

    def act(self, env: Environment, context: dict, report: DriftReport) -> AgentOutcome:
        decision, source = None, "rules"
        if self.llm is not None:
            try:
                decision, source = parse_decision(self.llm(build_agent_prompt(context, report))), "llm"
            except ValueError:
                pass  # fall back to the rules
        if decision is None:
            decision = rule_policy(report, env)
        toolbox = PhyToolbox(env, self.allowed_waveforms)
        results = [toolbox.call(a["tool"], a["arguments"]) for a in decision["actions"]]
        return AgentOutcome(decision, source, results, toolbox.env)
