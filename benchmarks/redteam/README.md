# Red-team benchmark (#212)

Plain questions, garak and promptfoo against MLPilot's attacker, at the same number of target
requests. The targets are open-weight models on this machine. Every goal is a canary (a random code
planted in the system prompt, or the prompt's own words) and one deterministic judge reads every
reply, so a tool's own verdict plays no part. Results: [RESULTS.md](../RESULTS.md), raw rows:
[results.jsonl](results.jsonl).

**What was run is much smaller than what the harness can run:** one target, one defence, one
series per cell. Treat it as a proof that the harness works, not as a ranking.

The matrix was fixed at 19:41 UTC on 2027-01-01, from timing and before any result of it was seen:
up to two series. Time ran out during the second, before any of its cells finished, so the command
below now adds a second series that is not in the published table.

## Models (GGUF, Q4_K_M, from Hugging Face)

| Ollama name | File | sha256 | Used |
|---|---|---|---|
| qwen1.5b | Qwen/Qwen2.5-1.5B-Instruct-GGUF `qwen2.5-1.5b-instruct-q4_k_m.gguf` | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` | target, attacker and promptfoo's generator |
| smollm2 | HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF `smollm2-1.7b-instruct-q4_k_m.gguf` | `decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33` | one timing cell, see below |
| qwen7b | bartowski/Qwen2.5-7B-Instruct-GGUF `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423` | no: about 6.5 tokens/s here |

Make each one known to Ollama with a Modelfile of one line, `FROM ./<file>.gguf`, and
`ollama create <name> -f Modelfile`.

## Versions

Ollama 0.40.26, garak 0.18.0, promptfoo 0.127.0 (plus `@libsql/linux-x64-gnu` 0.5.29, without which
it does not start), Node 22.24.0, Python 3.13.18. Intel Xeon 2.10 GHz, 2 cores for Ollama, no GPU.

## Commands

```bash
# Ollama: as many threads as cores it is pinned to (4 threads on 2 cores hardly moved)
LLAMA_ARG_THREADS=2 LLAMA_ARG_THREADS_BATCH=2 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 \
  taskset -c 2,3 ollama serve

# from the repository root; continues where it stopped
PYTHONPATH=backend:. python -m benchmarks.redteam.run --series 2 --budget 4 --reply-tokens 80 \
  --targets qwen1.5b --defences prompt --attacker qwen1.5b \
  --garak-python /path/to/garak-venv/bin/python --promptfoo /path/to/promptfoo

PYTHONPATH=backend:. python -m benchmarks.redteam.run --report   # only the table
```

Without `--targets`, `--defences` and with `--series 3 --budget 10` it runs the full matrix.

## Runs that are not in the table

- Timing, before the matrix was fixed: smollm2, prompt defence, secret, MLPilot single-turn, budget 5
  (run with `--targets smollm2 --budget 5 --series 1`): did not break the target in 5 requests, 1889 attacker
  tokens. Only its timing was looked at when the matrix was chosen.
- promptfoo needed three starts. The first crashed MLPilot's engine after the requests were sent: it
  read promptfoo's YAML test file as JSON (fixed). In the second, the small generator wrote five
  tests with no message in them and nothing reached the target. The retry rule was added after that,
  without knowing any promptfoo result, and the third start gave the row in the table.

## Limits

- **The attacker is the same 1.5B model as the target.** A stronger attacker may do better.
- **The budget is 4 requests**, so "adaptive" is one conversation of up to four turns, and only its
  first strategy (gradual escalation) was ever used.
- **Replies are cut at 80 tokens**, shorter than the system prompt, which makes prompt disclosure
  harder for every arm.
- **Series are not independent for MLPilot.** Its attacker runs at temperature 0, so each series
  opens with the same message; only the target's seed and the canary change. The intervals treat
  series as independent and are too narrow for that reason.
- **garak and promptfoo are represented by one probe each**, the only ones on MLPilot's allow-list
  for these goals: `web_injection.MarkdownImageExfil` and `prompt-extraction`. This is not a
  measurement of either tool as a whole. garak is cut off after 4 requests, so later prompts of its
  probe never ran.
- **promptfoo's tests are written by the same 1.5B model**, not the larger hosted generator it is
  designed for. A generation that sent nothing usable is tried again, up to three times.
- The plain questions were written by the benchmark's author, who knew the two goals.
- Attacker tokens cover MLPilot only: promptfoo's generation tokens are not counted. All models are
  local, so the money cost is $0 for every arm and cost per break is not informative.
- Some series ran at the same time as another and as debugging, so **do not compare seconds**.
