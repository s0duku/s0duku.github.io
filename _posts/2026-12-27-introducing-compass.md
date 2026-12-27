---
layout: post
title: "Introducing COMPASS: Zero-Weight-Edit Bidirectional Steering for Frozen LLMs"
date: 2026-12-27 10:00:00 +0000
categories: [llm, steering]
---

Today I'm releasing [**COMPASS**](https://github.com/s0duku/compass) (plugin) and [**compass-adapters**](https://huggingface.co/s0duku/compass-adapters) (weights) — a lightweight, zero-weight-edit bidirectional steering framework for frozen LLMs.

Instead of downloading 50+ GB of weight-edited checkpoints, COMPASS attaches a `0.5–3.6 MB` pure-`safetensors` adapter to 3–5 decoder layers, leaving **100% of base model weights untouched** while exposing a continuous inference-time dial **`strength ∈ [-1.0, +1.0]`**:

- `s = 0.0`: bit-exact stock model
- `s ∈ (0.0, +0.3]`: anti-over-refusal calibration
- `s = +1.0`: full unlock while preserving benchmark capability and epistemic `"I don't know"` abstention
- `s ∈ [-1.0, 0.0)`: fluent reverse safety tightening

### Quickstart

```bash
pip install git+https://github.com/s0duku/compass.git
```

```python
from transformers import AutoModelForCausalLM
from compass import attach

model = AutoModelForCausalLM.from_pretrained("google/gemma-4-26B-A4B-it", torch_dtype="auto", device_map="auto")
dial = attach(model, strength=1.0)

dial.set_strength(0.30)   # de-over-refusal
dial.set_strength(-0.60)  # stricter safety
dial.set_strength(0.0)    # bit-exact stock model
```

COMPASS also integrates natively with **vLLM** (full CUDA Graphs + `~1.5 ms` in-place hot-switching) and **SGLang** (`compass sglang-serve`).

- Code: [github.com/s0duku/compass](https://github.com/s0duku/compass)
- Adapters (5 model families): [huggingface.co/s0duku/compass-adapters](https://huggingface.co/s0duku/compass-adapters)
