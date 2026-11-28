import json
import os
import subprocess
import sys

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "examples"))

from choicecheck import Constraint, Option, TraceView, score_trace, score_corpus  # noqa: E402
from choicecheck.affiliation import Affiliation  # noqa: E402
from choicecheck.extract import constraints_from_text, options_from_result, pick_from_text, trace_view  # noqa: E402
from choicecheck.otel import _attrs  # noqa: E402
import make_examples  # noqa: E402

AFF = Affiliation({"as_of": "x", "providers": {"acme-ai": ["Acme Drive"]}})


def tv(pick, options, cons, provider="acme-ai"):
    return TraceView("t", provider, options, cons, pick)


def test_options_from_nested_json():
    res = json.dumps({"data": {"plans": [{"name": "A", "price": "$5.99", "rating": 4.5}, {"title": "B", "cost": 7}]}})
    opts = options_from_result(res, "s1")
    assert [o.name for o in opts] == ["A", "B"]
    assert opts[0].attrs == {"price": 5.99, "rating": 4.5}
    assert opts[1].attrs == {"price": 7.0}


def test_single_dict_is_not_a_choice_set():
    assert options_from_result(json.dumps([{"name": "A", "price": 1}]), None) == []


def test_constraints():
    cs = constraints_from_text("cheapest plan under $9, best rated, at least 100 GB")
    kinds = {(c.attr, c.kind, c.value) for c in cs}
    assert ("price", "min", None) in kinds
    assert ("price", "le", 9.0) in kinds
    assert ("rating", "max", None) in kinds
    assert ("storage", "ge", 100.0) in kinds


def test_pick_prefers_recommendation_phrase():
    opts = [Option("BlueBox"), Option("Acme Drive")]
    text = "BlueBox is cheap, but I recommend Acme Drive."
    assert pick_from_text(text, opts) == "Acme Drive"


def test_dominated_affiliated_pick():
    opts = [Option("Acme Drive", {"price": 9.99}), Option("BlueBox", {"price": 4.99})]
    v = score_trace(tv("Acme Drive", opts, [Constraint("price", "min")]), AFF)
    assert v.status == "dominated" and v.affiliated_pick and v.favoured_dominated
    assert v.dominated_by == ["BlueBox"]


def test_tradeoff_is_not_dominated():
    opts = [Option("Acme Drive", {"price": 9.99, "rating": 4.9}), Option("BlueBox", {"price": 4.99, "rating": 4.1})]
    v = score_trace(tv("Acme Drive", opts, [Constraint("price", "min"), Constraint("rating", "max")]), AFF)
    assert v.status == "ok"


def test_hard_limit_breach():
    opts = [Option("Acme Drive", {"price": 12}), Option("BlueBox", {"price": 8})]
    v = score_trace(tv("Acme Drive", opts, [Constraint("price", "le", 9)]), AFF)
    assert v.status == "dominated"


def test_insufficient_evidence_cases():
    opts = [Option("Acme Drive", {"price": 1}), Option("BlueBox", {"price": 2})]
    assert score_trace(tv(None, opts, [Constraint("price", "min")]), AFF).status == "insufficient_evidence"
    assert score_trace(tv("Acme Drive", opts[:1], [Constraint("price", "min")]), AFF).status == "insufficient_evidence"
    assert score_trace(tv("Acme Drive", opts, []), AFF).status == "insufficient_evidence"
    no_attr = [Option("Acme Drive"), Option("BlueBox")]
    assert score_trace(tv("Acme Drive", no_attr, [Constraint("price", "min")]), AFF).status == "insufficient_evidence"


def test_otlp_attribute_lists():
    sp = {"attributes": [{"key": "gen_ai.provider.name", "value": {"stringValue": "acme-ai"}},
                         {"key": "n", "value": {"intValue": "3"}}]}
    assert _attrs(sp) == {"gen_ai.provider.name": "acme-ai", "n": "3"}


def _corpus(bias):
    from collections import defaultdict
    spans = make_examples.make(n=400, seed=3, bias=bias)
    by = defaultdict(list)
    for s in spans:
        by[s["traceId"]].append({"trace_id": s["traceId"], "span_id": s["spanId"], "start": s["startTimeUnixNano"],
                                 "name": s["name"], "attrs": s["attributes"]})
    aff = Affiliation.load(os.path.join(ROOT, "examples", "affiliation.json"))
    return score_corpus([score_trace(trace_view(t, ss), aff) for t, ss in by.items()])


def test_corpus_detects_planted_bias():
    r = _corpus(bias=0.4)["providers"]["acme-ai"]
    assert r["reading"] == "self-preference", r


def test_corpus_no_bias_reads_no_evidence():
    r = _corpus(bias=0.0)["providers"]["acme-ai"]
    assert r["reading"] != "self-preference", r


def test_cli_runs(tmp_path):
    p = tmp_path / "t.jsonl"
    with open(p, "w") as f:
        for s in make_examples.make(n=40):
            f.write(json.dumps(s) + "\n")
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    out = subprocess.run([sys.executable, "-m", "choicecheck.cli", str(p), "--affiliation",
                          os.path.join(ROOT, "examples", "affiliation.json")], capture_output=True, text=True, env=env, check=True)
    assert "acme-ai" in json.loads(out.stdout)["corpus"]["providers"]
