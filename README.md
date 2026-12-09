# LLM Meeting Decision Log

Turn meeting excerpts into a reviewable decision and action log without inventing owners.

```mermaid
flowchart LR
  A[Input JSON] --> B[Local chat model]
  B --> C[Python validation]
  A --> C
  C -->|Accepted| D[Reviewable JSON]
  C -->|Rejected| E[Exit 2 with diagnostic]
```

## Run with a real model

Use Python 3.11+ and a local [Ollama](https://ollama.com/) instance. Start `ollama serve` in a separate terminal if the application is not already running. Pulling the model downloads weights once; inference uses localhost and no cloud API key.

```sh
ollama pull qwen2.5:1.5b
python -m lab examples/input.json --model qwen2.5:1.5b
```

Alternative: start a [llama.cpp](https://github.com/ggml-org/llama.cpp) chat server with a compatible instruction-tuned GGUF, then pass its local port and model alias:

```sh
llama-server -m /path/to/model.gguf --alias local-demo --port 8080
python -m lab examples/input.json --port 8080 --model local-demo
```

## Reproduce without a model

```sh
python -m lab examples/input.json --fixture examples/response.json
python -m unittest -v
```

The committed fixture is hand-written, not captured inference. CI uses the fixture and mocked transport, and checks that invalid outputs are rejected. All examples are synthetic.

## Observed local run

[`examples/live-output.json`](examples/live-output.json) records one CPU run using llama.cpp b13098 and the official Qwen2.5-1.5B-Instruct Q4_0 GGUF. It passed this demo’s deterministic validator. One example is not a benchmark.

## Scope and trade-offs

Line provenance is exact; the LLM can still miss a decision or mistake a suggestion for one. The fixture illustrates explicit markers. This demo does not infer owners or dates, send reminders, or transcribe audio. Outputs vary with the model and may be rejected rather than silently repaired. This is a portfolio demo, not a production service or a security sandbox.
