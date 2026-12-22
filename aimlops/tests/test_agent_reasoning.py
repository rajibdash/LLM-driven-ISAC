# Author: Rajib Dash
import json
from xml.etree import ElementTree

import jsonschema
import pytest

from aimlops.agents.agent_tools import PhyToolbox
from aimlops.agents.env_monitor_agent import DriftReport, EnvMonitorAgent
from aimlops.agents.prompt_constructor import build_context, to_json, to_text, to_xml
from aimlops.agents.semantic_isac_agent import (DECISION_SCHEMA, SemanticISACAgent,
                                                parse_decision, rule_policy)
from aimlops.config import load_environment, load_scenarios
from aimlops.data import FrameSource
from aimlops.evaluation.benchmark_zero_shot import evaluate


def report(paths_found=4.0, regimes=()):
    return DriftReport(list(regimes), {}, {"paths_found": paths_found})


def test_prompt_has_the_four_sections_of_the_paper(env):
    context = build_context(env)
    text = to_text(context)
    for section in ("<Signal Parameters>", "<Channel Conditions>", "<Deployment Conditions>",
                    "<Task Objectives>"):
        assert section in text
    assert env.sim["waveform"].upper() in text and "3.5 GHz" in text and "72.0 km/h" in text
    assert json.loads(to_json(context)) == context
    assert ElementTree.fromstring(to_xml(context)).find("signal/carrier_ghz").text == "3.5"


@pytest.mark.parametrize("waveform", ["ofdm", "otfs"])
def test_monitor_flags_the_right_regimes_and_stays_quiet_on_nominal(waveform):
    def telemetry(environment, seed):
        fixed = environment.with_sim(snr_min_db=6.0, snr_max_db=6.0)
        return FrameSource(fixed).batch(64, seed).raw["telemetry"]

    nominal = load_environment("sim_env_nominal.yaml", waveform)
    monitor = EnvMonitorAgent().fit(telemetry(nominal, 1))
    assert not any(monitor.observe(telemetry(nominal, s)).drifted for s in range(2, 12))
    scenarios = {s.name: s for s in load_scenarios("sim_env_unseen_shifts.yaml", waveform)}
    for name, regime in (("v2x_fast", "high_mobility"), ("blockage_60", "weak_los"),
                         ("users_8", "dense_users")):
        assert regime in monitor.observe(telemetry(scenarios[name], 1)).regimes, name


@pytest.mark.parametrize("paths_found, acts", [(4.0, False), (2.5, True)])
def test_rules_spend_pilots_only_when_paths_are_missing(env, paths_found, acts):
    drift = report(paths_found, ("high_mobility",))  # drift alone is not a reason to act
    decision = rule_policy(drift, env)
    jsonschema.validate(decision, DECISION_SCHEMA)
    assert bool(decision["actions"]) == acts
    outcome = SemanticISACAgent().act(env, build_context(env), drift)
    assert all(r.accepted for r in outcome.results) and (outcome.env != env) == acts


def test_stronger_pilots_improve_otfs_sensing():
    env = load_environment("sim_env_nominal.yaml", "otfs").with_sim(snr_min_db=2.0, snr_max_db=2.0)
    outcome = SemanticISACAgent().act(env, build_context(env), report(2.5))
    before, after = (evaluate(e, {}, 128, 64)["classical"] for e in (env, outcome.env))
    assert after["velocity_nmse"] < 0.5 * before["velocity_nmse"]
    assert after["rate_bit_per_re"] >= before["rate_bit_per_re"]


@pytest.mark.parametrize("reply", [
    "no json here",
    '{"reasoning": "x"}',
    '{"reasoning": "x", "actions": [{"tool": "rm_rf", "arguments": {}}]}',
    '{"reasoning": "x", "actions": [], "extra": 1}',
    "{broken",
])
def test_invalid_llm_replies_fall_back_to_rules(env, reply):
    with pytest.raises(ValueError):
        parse_decision(reply)
    outcome = SemanticISACAgent(lambda _: reply).act(env, build_context(env), report(2.5))
    assert outcome.source == "rules" and outcome.results[0].accepted


def test_valid_llm_reply_is_applied(env):
    reply = ('Sure: {"reasoning": "narrow", "actions": '
             '[{"tool": "set_beamwidth", "arguments": {"degrees": 25}}]}')
    outcome = SemanticISACAgent(lambda _: reply).act(env, build_context(env), report())
    assert outcome.source == "llm" and outcome.env.sim["n_tx_active"] == 4
    assert env.sim["n_tx_active"] == 1  # the original environment is untouched


def test_guardrails():
    toolbox = PhyToolbox(load_environment("sim_env_nominal.yaml", "ofdm"), ("ofdm",))
    assert not toolbox.call("set_pilot_stride", {"stride": 8}).accepted  # aliases the delay range
    assert not toolbox.call("set_pilot_stride", {"wrong": 2}).accepted
    assert not toolbox.call("set_waveform", {"waveform": "otfs"}).accepted
    assert not toolbox.call("reboot", {}).accepted
    assert toolbox.env.sim["pilot_stride"] == 4
    assert toolbox.call("set_control_ratio", {"ratio": 0.9}).accepted
    assert toolbox.env.sim["control_symbols"] == 8  # clamped to 25 % of 32
    assert not toolbox.call("set_pilot_boost", {"db": 26}).accepted

    toolbox = PhyToolbox(load_environment("sim_env_nominal.yaml", "otfs"))
    assert not toolbox.call("set_pilot_stride", {"stride": 2}).accepted
    assert toolbox.call("set_pilot_boost", {"db": 60}).accepted
    assert toolbox.env.sim["pilot_boost_db"] == pytest.approx(28.27, abs=0.01)
