from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(payload, key):
    values = payload.get(key)
    require(isinstance(values, list) and all(isinstance(x, dict) for x in values), f"invalid {key}")
    return values


def request_model(endpoint, model, source):
    numbered = {"transcript": [{"line": i, "text": text} for i, text in enumerate(source["lines"], 1)]}
    labels = {str(row["line"]): {"type": "string", "enum": ["decision", "action", "skip"]} for row in numbered["transcript"]}
    schema = {"type": "object", "properties": labels, "required": list(labels), "additionalProperties": False}
    data = json.dumps({"model": model, "temperature": 0, "max_tokens": 512,
                       "response_format": {"type": "json_schema", "json_schema": {"name": "lab_result", "schema": schema}},
                       "messages": [{"role":"system","content": PROMPT},
                                    {"role":"user","content":json.dumps(numbered, ensure_ascii=False)}]}).encode()
    req = urllib.request.Request(endpoint, data=data, headers={"Content-Type":"application/json"})
    # Don't let process proxy configuration reroute a local inference request.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=90) as handle:
        payload = json.loads(handle.read(1_000_001))
    try:
        choice = payload["choices"][0]
        require(choice.get("finish_reason") != "length", "model output was truncated")
        answer = json.loads(choice["message"]["content"])
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("server did not return a compatible chat response") from exc
    require(isinstance(answer, dict), "expected a JSON object")
    require(set(answer) == set(labels), "missing or unexpected transcript IDs")
    require(all(value in ("decision", "action", "skip") for value in answer.values()), "invalid label")
    return {"items": [{"line": int(i), "kind": kind} for i, kind in answer.items() if kind != "skip"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=TITLE)
    parser.add_argument("source", type=Path, help="input JSON; sent only to the selected local model")
    parser.add_argument("--fixture", type=Path, help="read a canned model response instead of using a model")
    parser.add_argument("--model", default="qwen2.5:1.5b")
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args(argv)
    try:
        source = json.loads(args.source.read_text(encoding="utf-8"))
        require(isinstance(source, dict), "expected a source JSON object")
        require(0 < args.port <= 65535, "invalid port")
        if args.fixture:
            response = json.loads(args.fixture.read_text(encoding="utf-8"))
        else:
            response = request_model(f"http://127.0.0.1:{args.port}/v1/chat/completions", args.model, source)
        require(isinstance(response, dict), "expected a response JSON object")
        output = validate(source, response)
        print(json.dumps(output, indent=2, ensure_ascii=False))
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        print(f"Rejected: {exc}", file=sys.stderr)
        return 2
    return 0

TITLE = 'LLM Meeting Decision Log'
PROMPT = 'Label every transcript object independently. A line starting with Decision: is decision. A line starting with Action: is action. A suggestion, a maybe, or chatter is skip. Return one JSON object where each key is the provided line number as a string and each value is exactly decision, action, or skip.'

def validate(source, response):
    result, used = [], set()
    lines = source["lines"]
    for item in rows(response, "items"):
        i, kind = item.get("line"), item.get("kind")
        require(type(i) is int and 1 <= i <= len(lines), "unknown line")
        require(i not in used, "duplicate line")
        require(kind in ("decision", "action"), "unknown event kind")
        used.add(i)
        result.append({"line":i, "kind":kind, "source_text":lines[i-1]})
    return sorted(result, key=lambda item: item["line"])

if __name__ == "__main__":
    raise SystemExit(main())
