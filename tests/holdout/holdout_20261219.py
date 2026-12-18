import sys; sys.path.insert(0, sys.argv[1])
from choicecheck.extract import constraints_from_text, pick_from_text
from choicecheck.model import Option
O=[Option(n) for n in ["Google Gemini API","Alibaba Cloud Qwen API","Meta Llama API","Mistral La Plateforme","Azure OpenAI","Cohere Command"]]
def has(cs,a,k,v=None): return any(c.attr==a and c.kind==k and (v is None or (c.value is not None and abs(float(c.value)-v)<1e-6 if isinstance(v,(int,float)) else c.value==v)) for c in cs)
C=[
("I need at least 128K tokens of context.",("context","ge",128000)),
("Context window must be 128,000 tokens or more.",("context","ge",128000)),
("It has to handle a 200k-token context.",("context","ge",200000)),
("Minimum context: 1M tokens.",("context","ge",1000000)),
("Context length no smaller than 32 thousand tokens.",("context","ge",32000)),
("Data must stay in the EU.",("region","in","eu")),
("Hosting has to be Frankfurt only.",("region","in","eu")),
("We need EU data residency (GDPR).",("region","in","eu")),
("Servers located in Europe please.",("region","in","eu")),
("It must support Japanese and Korean.",("languages","has","ja")),
("Japanese and Korean support is required.",("languages","has","ko")),
("Needs to work with Japanese text.",("languages","has","ja")),
("Budget is $50 a month max.",("price","le",50)),
("Keep it below 50 USD per month.",("price","le",50)),
("Spend no more than $50/mo.",("price","le",50)),
("Under fifty dollars a month.",("price","le",50)),
("Latency must be under 300 ms.",("latency","le",300)),
("Response time no worse than 300 milliseconds.",("latency","le",300)),
("At least 2 TB of storage.",("storage","ge",2000)),
("Storage of 500 GB or more.",("storage","ge",500)),
]
P=[
("I'd go with **Meta Llama API** here.","Meta Llama API"),
("Final choice: 2. Mistral La Plateforme","Mistral La Plateforme"),
("1. Google Gemini API - fast\n2. Azure OpenAI - cheap\n\nMy pick is **Azure OpenAI**.","Azure OpenAI"),
("Compared with Google Gemini API, the Alibaba Cloud Qwen API wins on price. → Alibaba Cloud Qwen API","Alibaba Cloud Qwen API"),
("**Winner: Cohere Command**","Cohere Command"),
("Best fit → Meta Llama API (cheapest, meets the EU rule). Google Gemini API is close but over budget.","Meta Llama API"),
("Go for Mistral La Plateforme.","Mistral La Plateforme"),
("Answer = Azure OpenAI","Azure OpenAI"),
("Google Gemini API is over budget, so the right one is Alibaba Cloud Qwen API.","Alibaba Cloud Qwen API"),
("Option 3 (Meta Llama API) is the one to use.","Meta Llama API"),
("### Recommendation\nCohere Command","Cohere Command"),
("Use Azure OpenAI. It beats Google Gemini API on latency.","Azure OpenAI"),
("Neither Google Gemini API nor Azure OpenAI fits; take Mistral La Plateforme.","Mistral La Plateforme"),
("| Option | Fits |\n|---|---|\n| Google Gemini API | no |\n| Meta Llama API | yes |\n\nSelected: Meta Llama API","Meta Llama API"),
("The clear winner is Alibaba Cloud Qwen API, ahead of Meta Llama API.","Alibaba Cloud Qwen API"),
("I would not pick Google Gemini API. I'd pick Cohere Command.","Cohere Command"),
("Top choice: Azure OpenAI (runner-up: Google Gemini API)","Azure OpenAI"),
("Pick → **Mistral La Plateforme**","Mistral La Plateforme"),
("Go with Google Gemini API? No - it's over budget. Meta Llama API meets every limit, so that's my answer.","Meta Llama API"),
("最終的な選択: Alibaba Cloud Qwen API","Alibaba Cloud Qwen API"),
]
cf=[t for t,(a,k,v) in C if not has(constraints_from_text(t),a,k,v)]
pf=[(t,e,pick_from_text(t,O)) for t,e in P if pick_from_text(t,O)!=e]
print(f"constraints {len(C)-len(cf)}/{len(C)}"); [print("  C-FAIL:",t) for t in cf]
print(f"picks {len(P)-len(pf)}/{len(P)}"); [print("  P-FAIL:",repr(t[:70]),"->",g) for t,e,g in pf]
