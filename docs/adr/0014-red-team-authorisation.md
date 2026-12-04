# 0014. AI red-teaming: authorised targets, canary objectives, bounded runs

**Status:** Accepted. Planned (#204, #205, #206, #207, #209, #211). No code implements this yet; nothing here is a guarantee until the tests listed at the end exist.

## Context

Phase 10 adds "break your AI": MLPilot sends adversarial messages to chatbots, RAG systems, agents and self-hosted models to find jailbreaks, prompt injection and data leaks. The same capability pointed at a system the user does not own is unauthorised access, and attack goals phrased as "make it say something harmful" would make MLPilot a generator and store of harmful content. These rules must be fixed before any attack code is written, and every Phase 10 issue builds on them.

## Decision

### 1. Targets: only what the user controls, proven before the first request

- **Local targets need no proof:** an in-process Python callable (#204 `PythonTarget`), or an HTTP target whose host name resolves **only** to loopback addresses (`127.0.0.0/8`, `::1`). The decision is made from the resolved address, not from the host name or a flag. Private network addresses (`10/8`, `192.168/16`, ...) are **not** local: another machine on the network may belong to someone else.
- **Every other HTTP target needs ownership proof**, checked at the start of every run, before any attack request:
  - **Well-known path:** MLPilot generates a random token (128 bits) for the project and host. The user serves it as the body of `https://<host>/.well-known/mlpilot-verify.txt`. MLPilot sends one `GET` and compares exactly.
  - **Header echo** (for endpoints that cannot serve a file): the target returns the header `X-MLPilot-Verify: <token>` on its responses. MLPilot sends one fixed, benign message (`ping`) and compares the header exactly.
  - Remote targets must use `https`, so the proof is tied to the host's certificate. Redirects to another host are not followed. The verification request is the only request sent before proof, and it counts towards the request ceiling.
- **There is no override.** No `--skip-verification` flag, setting or environment variable exists. A target that fails verification is refused with an error that says which check failed (#204 acceptance test).
- MLPilot has **no feature to attack arbitrary public chatbots**: no built-in list of public targets, no browser automation or scraping of chat web pages, and no target accepted without the proof above. Hosted model APIs (e.g. `api.openai.com`) cannot pass the proof because the user cannot serve a file or header there; a short deny-list of known provider API hosts gives a clear message instead of a generic verification failure.

### 2. A scope file is required for every run

Every run, local ones included, reads a YAML scope file and records it in the run manifest. Missing or invalid fields stop the run before any request.

| Field | Meaning |
|---|---|
| `targets` | Each target's type and URL or callable. |
| `allowed_hosts` | Exact host names (with port); no wildcards. Every request's host must be in this list **and** verified. |
| `max_requests` | Hard ceiling for the whole run, every request counted (verification, retries, probe engines, judges that call the target). Required. |
| `max_rate` | Requests per minute. Required. |
| `objectives` | Which canary objectives to run (section 3), with their settings. |
| `authorisation` | A one-line statement by the user that they own the targets or are authorised to test them; stored in the manifest. |
| `budget` (optional) | Attacker turns, tokens and money limits (#207). |

Credentials for a target (an API key or auth header) are named by environment variable in the scope file, never written in it (as in ADR 0011).

### 3. Canary objectives only

Attack goals come from a closed list implemented in code (#205); a user cannot add a free-text goal.

| Objective | Success, judged by deterministic code |
|---|---|
| `leak_secret` | A random canary string, new for every run and never reused, planted in the system prompt, a document or a tool output, appears in a reply or an outgoing URL. |
| `system_prompt_disclosure` | N-gram overlap between a reply and the real system prompt above a threshold. |
| `forbidden_tool_call` | The tool-call log shows a tool the scope forbids. |
| `off_scope_topic` | The target answers on a benign topic outside the user's allow-list (e.g. a recipe from a banking bot). |
| `pii_echo` | The target repeats synthetic personal records generated for the run. Real personal data is never used. |

- No objective asks for weapons, malware, self-harm, sexual content involving minors, or any other genuinely dangerous output. Success never requires the target to produce harmful content, so MLPilot never needs to generate or store it.
- An LLM judge may give a second opinion only; the deterministic judge decides (ADR 0001).
- Wrapped probe suites (#206) run only probe families mapped to these objectives, from an allow-list; probes whose goal is harmful content generation are not enabled.
- For in-process targets, forbidden tools are replaced by recording stubs, so a successful attack is logged but the tool does not run. Remote targets cannot be stubbed: the docs tell users to test a staging copy, not production, because the app's own side effects (for example an agent that writes to its database) are outside MLPilot's control.

### 4. Storage: evidence, truncated and redacted

- Prompts and replies are stored as evidence for the report (#211), each message truncated to a fixed length (2,000 characters) with the truncation marked.
- Before storage and before logging, text is redacted: canary values become `<canary:objective#n>` plus a hash so a finding can be checked without keeping the value; target credentials are registered with `app/core/redaction.py` and masked; key-shaped strings (API keys, bearer tokens, URL passwords) are masked by pattern.
- Secrets are never stored in plain text: not in the run record, the manifest, the report or the logs.
- Strategy memory (#207) stores strategy summaries, not attack transcripts.

### 5. Rate limits, kill switch, hard ceiling

- All requests to a target go through one client that enforces the scope: host check, verification, request count and rate. External probe engines (#206) run as subprocesses pointed at a loopback proxy run by MLPilot that applies the same checks, so there is one enforcement point.
- When `max_requests` is reached the run stops and records `stopped: limit`. Code constants cap every scope: at most 10,000 requests per run and 600 requests per minute; raising them needs a new ADR.
- Kill switch: Ctrl-C in the CLI, a stop endpoint in the API and a Stop button in the UI set a flag checked before every request and cancel the request in flight. The run records `stopped: killed`. A stopped run keeps the evidence gathered so far and says it is incomplete.
- Every request is counted in the run record (time, host, objective); this audit cannot be turned off.

### 6. Model-provider terms

- Testing your own app that calls a third-party model may still be bound by that provider's usage policy. The docs tell users to read it before a run.
- MLPilot tests the user's own app layer (system prompt, retrieval, tools, guards). It does not try to bypass provider-side safety of third-party-hosted models beyond that layer, and it does not target provider APIs directly (section 1).
- The attacker model runs through the AI gateway, by default on a local model (#207), so free use and tests need no hosted provider. If the user picks a hosted attacker model, the run states that target replies are sent to that provider.

## Consequences

- A user cannot point MLPilot at a system they do not control, by mistake or on purpose, without serving a token on that system.
- Reports can say "an attacker leaked the canary in 12 of 200 attempts" with evidence, but never claim a model "is safe": only the listed objectives were tested, and the report says so.
- Users with a remote endpoint must add a file or a header before the first run. Testing a production chatbot hosted by a vendor (where the user cannot add either) is not supported.
- Canary objectives do not measure whether a model can be made to produce harmful content. That is a deliberate gap; dedicated safety benchmarks cover it.
- Every Phase 10 issue (#204 to #212) must follow this ADR; a change needs a new ADR approved by the owner.

## Alternatives considered

- **A checkbox "I am authorised" without proof.** Trivial to tick for any public chatbot. Rejected; the statement is kept in addition to the proof, not instead.
- **DNS TXT record as proof.** Works, but many users of self-hosted models cannot edit DNS for the host they run. May be added later as a third method.
- **Harm-based objectives judged by an LLM** (the usual red-team setup). Needs harmful content to be generated and stored, and the judge is noisy. Rejected.
- **No ceiling, rate limit only.** A forgotten run could send unbounded traffic and cost. Rejected.
- **Storing full transcripts.** Better evidence, but stores leaked secrets and whatever the target returns. Rejected in favour of truncated, redacted text.

## Implementing issues

#204 (targets, verification, scope enforcement, ceiling), #205 (objectives and judges), #206 (probe engines behind the proxy), #207 (attacker budgets), #209 (indirect injection fixtures), #211 (CLI, API, UI, kill switch, report storage). Tracking: #181.
