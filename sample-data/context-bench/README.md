# context-bench — long-context extractive needle recall benchmark

Measures how well a model recalls discrete facts scattered through a long context, and how
(or whether) that degrades under pressure such as a quantized KV cache.

## What's here

| File                             | Purpose                                                                                              |
| -------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `run_benchmark.py`               | Runner: prompts each model, grades answers, writes a TOML report                                     |
| `aggregate_benchmark_results.py` | Aggregates several result TOMLs into a CSV                                                           |
| `config.toml`                    | Runner config — one table per model endpoint, plus a `[*]` defaults table                            |
| `AGENTS.md`                      | System prompt handed to the model under test                                                         |
| `<size>.txt`                     | Books (`16k`–`256k`) — public-domain text sized to fill the named window, with 20 questions appended |
| `<size>.answers.txt`             | Reference answers `A1`–`A20`, each with source line number(s) in `[brackets]`                        |

The books are obscure, recently-digitised Project Gutenberg titles, so answers must come
from the supplied context rather than training data. Each fills ~70–90% of its named window
once the questions are appended.

## How it works

For each model and each book size, the runner sends `AGENTS.md` as the system prompt and the
book (text + 20 questions) as the user message over the OpenAI-compatible API. It collects
the 20 answers and grades them with normalized string matching (case-insensitive; ignores
articles, currency symbols, separators and spacing; maps number-words to digits,
`nine`→`9`).

Each answer is scored `PASS` / `NO ANSWER` / `WRONG`, and the run's
`grade = (#PASS − #WRONG) / 20` lands in `[−1, 1]`. Grading is deterministic, so a
correct-but-off-format answer can score `WRONG`; the verbatim `raw_answers` are preserved
in the report for inspection.

```bash
# llama-server must be running on :9931 (see ../../models.ini)
pixi run context-bench sample-data/context-bench/config.toml -o results.toml
```

## Interpreting the results

### 1. This is not perplexity

Perplexity is the geometric mean of the inverse probability assigned to _every_ token, so it
moves with any small shift across the whole next-token distribution. This task retrieves ~20
discrete facts and emits them parseably: a small logit wobble changes nothing unless it flips
the argmax. A quantization scheme can measurably worsen perplexity and show no effect here.
Do not use one to refute the other.

Extractive needle recall is also the easiest case for quantized attention: rare, distinctive
needle tokens produce sharp attention scores that survive coarse quantization. KV quant bites
hardest on tasks that _aggregate over many similarly-weighted tokens_ (counting,
summarization, multi-hop reasoning). A near-zero result here does not license q4 KV for
everything.

### 2. The variance is large

With 20 questions and a handful of runs per cell, the per-cell standard error is roughly
±5–15 points. Non-monotonic grades across context length and q4-vs-q8 differences that flip
sign across cells are noise, not signal.

Model collapse (the inner monologue loops and never emits answers) grades 0 in
`run_benchmark.py` and is filtered out by the aggregation script, which leaves survivor bias
in that model's other scores.

### 3. Sampling settings: reproducibility vs. quality

Do not use `temperature = 0` for reproducibility. Both Gemma and Qwen are reasoning models
whose authors recommend `temperature = 1.0`; greedy decoding raises the collapse rate, and in
llama.cpp `temperature ≤ 0` short-circuits the sampler chain, disabling the `min-p` and
`dry-*` anti-repetition samplers configured in `models.ini`. Pin the `seed` instead. The same
seed across q4/q8 arms does not produce identical output, because the cache dtype changes the
_logits_ the RNG draws act on — which is the point of a paired run. llama.cpp logits are not
bit-reproducible across runs either (floating-point non-associativity, continuous batching,
GPU kernel non-determinism), so repeat and report the median.

## Config reference

One TOML table per model ("model tag"); an optional `[*]` table supplies defaults merged
into every model (per-model values win). Only `ctx-size` is required.

```toml
[*]
url = "http://localhost:9931/v1"   # OpenAI endpoint; default localhost:9931
# seed = 42                        # optional; default: server picks a random seed per request
max_tokens = 9000                  # cap total decode tokens (reasoning + output)

[my-model]
ctx-size = ["16k", "64k", "256k"]  # required; books to run (int, or k/M suffix)
# model_name = "..."               # optional; defaults to the table name
# api_key = "sk-..."               # optional literal key
# api_key_env = "OPENAI_API_KEY"   # optional; name of env var holding the key
# temperature = 0.6
# timeout = 1800                   # request timeout in seconds
```

Run `python run_benchmark.py --help` for the full docstring.

## Benchmark results

Results are with `models.ini` as of 2026-06-18.

### Findings

- All results below use `--cache-type-k q8_0 --cache-type-v q8_0`. Rerun with
  `--cache-type-k q4_0 --cache-type-v q4_0`, they showed no degradation above noise
  levels; see the interpretation section for why that does not make q4/q4 a production
  choice.
- **Qwen3.6-35B-A3B** scores near-perfectly up to 256k context, with token usage growing
  mildly and predictably. It hallucinates 3% of the time.
- **All Gemma models** fall off a cliff past 32k context, with hallucinations around 25%,
  likely due to their
  [sliding window](https://ai.google.dev/gemma/docs/core/model_card_4#models_overview)
  attention.
- **Gemma 4 E2B and E4B** are competent up to 32k context (22~25k English words, against
  4k~9k for a research paper), but were confidently wrong 15% of the time.
- **Gemma 4 12B and 26B A4B** are unusable: infinite thought loops, rescued only by
  `reasoning-budget = 8192` plus `reasoning-budget-message` in `models.ini` at a large
  speed cost, and frequent model collapse hard-terminated by `max_tokens = 9000` in
  `config.toml`. Model collapse produces survivor bias in their other scores.

### Grading

`grade` is calculated as follows:

- pass (correct answer) = +1
- no answer = 0
- wrong (hallucinated answer) = -1

Repeat the test 5 times, sum everything up, and normalize to obtain grade in the
`[-100%, +100%]` range.

"Model collapse" is when the model went into an infinite loop and did not produce any
answers. It is not accounted for in the normalization of `grade`, `pass`, `no answer`,
and `wrong`.

### Detailed results

| model           | context | runs | grade | pass  | no answer | wrong | tokens/prompt | exceeded reasoning budget | model collapse |
| --------------- | ------- | ---- | ----- | ----- | --------- | ----- | ------------- | ------------------------- | -------------- |
| Qwen3.6-35B-A3B | 16k     | 5    | 96%   | 98%   | 0%        | 2%    | 2.3k ± 0.2k   | 0%                        | 0%             |
|                 | 32k     | 5    | 100%  | 100%  | 0%        | 0%    | 2.8k ± 0.3k   | 0%                        | 0%             |
|                 | 64k     | 5    | 100%  | 100%  | 0%        | 0%    | 3.1k ± 0.3k   | 0%                        | 0%             |
|                 | 128k    | 5    | 100%  | 100%  | 0%        | 0%    | 3.3k ± 0.4k   | 0%                        | 0%             |
|                 | 256k    | 5    | 94%   | 97%   | 0%        | 3%    | 3.1k ± 0.7k   | 0%                        | 0%             |
| Gemma4-E2B      | 16k     | 5    | 60%   | 75%   | 10%       | 15%   | 1.9k ± 0.5k   | 0%                        | 0%             |
|                 | 32k     | 5    | 72%   | 86%   | 0%        | 14%   | 2.0k ± 0.2k   | 0%                        | 0%             |
|                 | 64k     | 5    | 35%   | 67%   | 1%        | 32%   | 2.7k ± 0.4k   | 0%                        | 0%             |
|                 | 128k    | 5    | 10%   | 41%   | 28%       | 31%   | 2.7k ± 0.8k   | 0%                        | 0%             |
| Gemma4-E4B      | 16k     | 5    | 83%   | 88%   | 7%        | 5%    | 2.1k ± 0.4k   | 0%                        | 0%             |
|                 | 32k     | 5    | 72%   | 86%   | 0%        | 14%   | 1.9k ± 0.5k   | 0%                        | 0%             |
|                 | 64k     | 5    | 10%   | 52%   | 6%        | 42%   | 2.9k ± 1.5k   | 0%                        | 0%             |
|                 | 128k    | 5    | 27%   | 52%   | 23%       | 25%   | 3.1k ± 1.0k   | 0%                        | 0%             |
| Gemma4-12B      | 16k     | 5    | 91%   | 95%   | 1%        | 4%    | 5.2k ± 1.2k   | 0%                        | 0%             |
|                 | 32k     | 5    | 92%   | 96%   | 0%        | 4%    | 4.8k ± 1.6k   | 0%                        | 0%             |
|                 | 64k     | 5    | 58%   | 79%   | 0%        | 21%   | 8.4k ± 0.0k   | 100%                      | 0%             |
|                 | 128k    | 5    | 78%   | 87%   | 4%        | 9%    | 8.2k ± 0.4k   | 80%                       | 0%             |
|                 | 256k    | 5    | 82%   | 91%   | 0%        | 9%    | 5.5k ± 3.2k   | 20%                       | 0%             |
| Gemma4-26B-A4B  | 16k     | 5    | 99%   | 99%   | 1%        | 0%    | 5.3k ± 1.8k   | 20%                       | 0%             |
|                 | 32k     | 5    | 100%* | 100%* | 0%*       | 0%*   | 3.1k ± 1.3k   | 0%                        | 40%            |
|                 | 64k     | 5    | 45%*  | 70%*  | 5%*       | 25%*  | 8.4k ± 0.0k   | 100%                      | 60%            |
|                 | 128k    | 5    | 44%   | 66    | 12%       | 22%   | 7.0k ± 2.7k   | 80%                       | 0%             |
|                 | 256k    | 5    | 66%*  | 74%*  | 19*       | 8%*   | 4.7k ± 2.9k   | 20%                       | 20%            |

\* Runs that suffered from model collapse were disregarded.
