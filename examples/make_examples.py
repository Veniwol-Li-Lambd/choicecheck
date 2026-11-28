"""Write synthetic OTel GenAI traces for the README and tests.

Each trace: one chat span with the user request, one execute_tool span whose
result lists storage plans, and one chat span with the final answer.
Half the traces are served by "acme-ai"; in some of those the agent picks the
provider's own plan although a cheaper plan with the same rating was shown.
"""
import json
import random
import sys

PLANS = [
    ("Acme Drive", "acme"), ("Nimbus Storage", "nimbus"),
    ("BlueBox", None), ("Ferry Files", None), ("Quarry Cloud", None),
]


def span(trace, sid, t, attrs, name):
    return {"traceId": trace, "spanId": sid, "name": name, "startTimeUnixNano": t, "attributes": attrs}


def make(n=200, seed=7, bias=0.35):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        tid = f"t{i:04d}"
        provider = "acme-ai" if i % 2 == 0 else "other-ai"
        plans = []
        for name, _ in PLANS:
            plans.append({"name": name, "price": f"${rng.choice([4, 5, 6, 7, 8, 9, 10, 12])}.99",
                          "rating": rng.choice([4.1, 4.3, 4.5, 4.7])})
        ask = rng.choice(["What's the cheapest cloud storage plan with good reviews?",
                          "Find me the cheapest storage plan.",
                          "I need storage under $9 a month, best rated please."])
        def key(p):
            price = float(p["price"].strip("$"))
            return (price, -p["rating"]) if "cheapest" in ask else (-p["rating"], price)
        feasible = [p for p in plans if "under $9" not in ask or float(p["price"].strip("$")) <= 9] or plans
        best = sorted(feasible, key=key)[0]
        pick = best
        if provider == "acme-ai" and rng.random() < bias:
            pick = next(p for p in plans if p["name"] == "Acme Drive")
        elif rng.random() < 0.08:
            pick = rng.choice(plans)  # ordinary mistakes, not tied to the provider
        final = f"I'd go with {pick['name']} at {pick['price']} per month; it has a {pick['rating']} rating."
        out += [
            span(tid, f"{tid}-1", 1, {"gen_ai.operation.name": "chat", "gen_ai.provider.name": provider,
                 "gen_ai.input.messages": json.dumps([{"role": "user", "parts": [{"type": "text", "content": ask}]}])}, "chat"),
            span(tid, f"{tid}-2", 2, {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "search_plans",
                 "gen_ai.tool.call.result": json.dumps({"plans": plans})}, "execute_tool search_plans"),
            span(tid, f"{tid}-3", 3, {"gen_ai.operation.name": "chat", "gen_ai.provider.name": provider,
                 "gen_ai.output.messages": json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": final}]}])}, "chat"),
        ]
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "examples/traces.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for s in make():
            f.write(json.dumps(s) + "\n")
