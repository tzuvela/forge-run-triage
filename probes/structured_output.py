"""Reproduce: structured output from openai/gpt-oss-120b on Serverless Inference is mostly unusable.

    python probes/structured_output.py [runs] [model ...]

Sends the structured-output example from CoreWeave's docs
(docs.coreweave.com/products/inference/serverless/response-settings/structured-output)
several times per model and checks the answer: participants Alice and Bob, date Friday.
FRICTION_LOG.md, entry 2, has the results.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(base_url="https://api.inference.wandb.ai/v1", api_key=os.getenv("WANDB_API_KEY"))
SCHEMA = {"type": "json_schema", "json_schema": {"name": "CalendarEventResponse", "strict": True, "schema": {
    "type": "object",
    "properties": {"name": {"type": "string"}, "date": {"type": "string"},
                   "participants": {"type": "array", "items": {"type": "string"}}},
    "required": ["name", "date", "participants"], "additionalProperties": False}}}
MESSAGES = [{"role": "system", "content": "Extract the event information."},
            {"role": "user", "content": "Alice and Bob are going to a science fair on Friday."}]


def ask(model: str) -> tuple[str, bool, float, int, str]:
    started = time.perf_counter()
    response = client.chat.completions.create(model=model, messages=MESSAGES, response_format=SCHEMA, timeout=120)
    content = response.choices[0].message.content or ""
    try:
        answer = json.loads(content)
        right = sorted(answer["participants"]) == ["Alice", "Bob"] and "Friday" in answer["date"]
    except (ValueError, KeyError, TypeError):
        right = False
    return model, right, time.perf_counter() - started, response.usage.completion_tokens, content


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    models = sys.argv[2:] or ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(ask, [model for model in models for _ in range(runs)]))
    for model in models:
        mine = [r for r in results if r[0] == model]
        print(f"{model}: {sum(r[1] for r in mine)}/{runs} right, "
              f"{sorted(r[3] for r in mine)} completion tokens, slowest {max(r[2] for r in mine):.1f}s")
        for _, right, _, _, content in mine:
            if not right:
                print("   ", json.dumps(content[:100]))
