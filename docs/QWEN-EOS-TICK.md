# The Qwen "Tick" Problem — Premature End-of-Turn After a Quote or Backtick

A recurring failure was observed in agentic sessions served by two different engines
(Radiance on `myai`, xe-serve on `mygame`), both running Qwen3.8/Qwen4 checkpoints: an assistant
turn stops in the middle of a sentence, immediately after emitting a quote or backtick character
(`"`, `'`, `` ` ``), with a clean end-of-sequence rather than a length limit or a crash. Because the
trigger character is most often a backtick — a *tick* — this is called the **tick problem**.

This document describes the symptom, the tokenizer root cause, why it is a model/tokenizer property
rather than an engine bug, the mitigation deployed on Radiance, why the same mitigation is not
available on xe-serve, and how to recognize and roll it back. It is a companion to
[REASONING-CLOSE.md](REASONING-CLOSE.md), which covers a *different* end-of-turn failure (a literal
`</think>` quoted inside reasoning).

## Who is affected

Both served Qwen models share the same vocabulary and end-of-turn layout:

| Model | Engine / host | Architecture | `generation.eos_token_id` |
|---|---|---|---|
| `architect` (Qwen3.8-Flash-Next) | Radiance, `myai` :8080 | `Qwen4ExpForConditionalGeneration` | `[248046, 248044]` |
| `coder` (Qwen4-35B-A3B, Radiance) | Radiance, `myai` :8081 | `Qwen4MoeForConditionalGeneration` | `[248046, 248044]` |
| `coder` (Qwen4-35B-A3B, xe-serve) | xe-serve, `mygame` :8080 | Qwen4 (EXL3 container) | `[248046, 248044]` |

The token ids are identical across all three because they share the Qwen tokenizer:

| id | token | role |
|---|---|---|
| 248044 | `<\|endoftext\|>` | bos **and** pad **and** a *secondary* end-of-generation token |
| 248045 | `<\|im_start\|>` | turn opener (added by the chat template) |
| 248046 | `<\|im_end\|>` | the **primary** end-of-turn token (`eos` / `eot`) |

Both models report `add_bos = 0` and `add_eos = 0`, so neither 248044 nor 248046 is ever
auto-injected: they appear only when the model *chooses* to sample them.

## Symptom

A turn ends with:

- `finish_reason = stop` (OpenAI Chat) / `status = completed` (Responses) — a **clean**
  end-of-sequence, **not** `length`, and **not** a crash. The server stays healthy.
- The final text or reasoning **ends immediately after a quote or backtick**, mid-sentence, e.g.:

  ```
  ...inside it the real `          <-- turn ended here, on a backtick
  ...the special token is probably exactly "    <-- ended on a double quote
  ```

- In agentic use, the turn often carries **no tool call** even when one was expected: text that
  reads as if it were about to continue, then a hard stop.

The pattern is probabilistic at temperature 0 (near-tied logits tip either way) and is
**self-seeding**: once one turn ends on a bare quote/backtick, that truncated turn becomes part of
the next request's context, and the model imitates it, so a stuck loop stays stuck.

It is easy to misread as an engine or context-window bug. It is neither:

- Not KV pressure: `preemptions`, `prefix_evictions` and `pool_evictions` all stayed at 0 while it
  happened; it occurred at contexts well under the per-sequence limit.
- Not streaming/transport: the SSE event sequence (`reasoning_text.done` → `output_text.*` →
  `response.completed`) was well-formed.
- Not the reasoning close-tag parser: the truncated turns had `reasoning_tokens = 0` and a text-only
  block, so they never entered the `think_*` / close-tag code path.

## Root cause

Qwen declares **two** end-of-generation ids — `<|im_end|>` (248046) *and* `<|endoftext|>` (248044).
The model occasionally samples `<|endoftext|>` immediately after emitting a quote or backtick. Two
mechanisms are involved, both rooted in the shared tokenizer:

1. **`<|endoftext|>` as a competing stop token.** The pre-tokenizer regex Qwen uses treats quotes
   and apostrophes specially (contraction handling: `'s`, `'t`, `'re`, …). A bare quote/backtick in
   the stream is a natural boundary in that regex space, and `<|endoftext|>` (248044) is right there
   as a legal, high-probability continuation at that boundary. When it wins the argmax, the turn
   ends and the token is consumed as EOS (not emitted), so the reply simply stops after the tick.

2. **Self-imitation via `<|im_end|>`.** A separate variant closes with the *primary* token
   `<|im_end|>` (248046) because the model is copying its own prior turn that ended on a tick. This
   variant is legitimate end-of-turn behavior driven by a bad context example, not a bad token; it
   is covered below because a fix must be aware of it.

`core/gen_config.h` (Radiance) names this failure mode directly:

> a model tuned with a truncated tail occasionally draws end-of-turn early: replies stop short, and
> agent turns arrive with text and no tool call.

## Mitigation on Radiance (deployed)

Because `<|endoftext|>` (248044) is a control token that is never auto-injected (`add_bos = 0`) and
never legitimate sampled content, the clean fix is to stop the model from ever **sampling** it,
while leaving the real turn-ender `<|im_end|>` (248046) live. Radiance supports this through a
generation-config **sidecar**:

    /opt/radiance/models/qwen3.8-next-flash-iqr-v4.generation.json       (architect)
    /opt/radiance/models/qwen4-35b-a3b-iq3r-s-v4-df2.generation.json     (coder)

Each contains:

    { "do_sample": true, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
      "suppress_tokens": [248044] }

Key points:

- `temperature/top_k/top_p/do_sample` are a **verbatim restatement of the container's own
  `generation.*` values**. Radiance's `resolve_sampling_defaults()` uses the first generation-config
  source *whole, never blended*, so restating them prevents adding `suppress_tokens` from silently
  changing the sampler.
- `suppress_tokens: [248044]` removes the secondary stop token. The real turn-ender 248046 stays
  live, so normal end-of-turn still fires and no text is removed.
- Suppression runs on the **`sample_mask` GPU op**, issued only when the list is non-empty; when
  empty there is zero added cost. There is **no CPU fallback** for that op — an unresolved kernel
  refuses the request (`RAD_E_NOKERNEL`), never silently lowers a sequence to CPU. So the fix cannot
  cause CPU decode.
- No penalty / DRY / XTC / typical-p / min-p stage is enabled, so the greedy path (temperature 0,
  which the agent sends) is unchanged apart from the one masked id.

Startup confirmation for both models:

    I sampling defaults for requests that send none: temperature 1.00, top_k 20, top_p 0.95,
      min_p 0.00 (from /opt/radiance/models/<model>.generation.json)

After deployment, the previously-stuck sessions ran consecutive clean `stop=toolUse` turns with no
truncation.

## Why xe-serve cannot use the same sidecar

xe-serve (Intel, custom XeBit/EXL3 container) is a different engine with no equivalent config knob.
From its source:

- It reads `generation_config.json` only for the **EOS stop set** (`eos_token_id`) and sampling
  defaults. There is **no `suppress_tokens` support** at all.
- Its only token veto is `suppressed_token_id`, a *single* id that is **hard-wired server-internal
  to the reasoning close token** and documented as "not a client sampling knob." There is no config
  field or CLI flag to point it at an arbitrary EOS id.
- Editing the `eos_token_id` array to drop 248044 **does not help**: that array is only the *stop
  check*. Removing 248044 makes the model still *sample* it but no longer stop on it — so it would
  then be **emitted as visible text** (garbage / a stray control decode) instead of ending cleanly.
  That is worse, not better.
- The only true hard-suppress path is a **request-level** `logit_bias {248044: -100}`. But in
  xe-serve any non-empty `logit_bias` sets `has_penalties()` → `needs_cpu_selection()`, forcing the
  **CPU decode slow path** (its own launch script warns that any penalty `!= 1.0` forces CPU-side
  sampling). This is exactly the performance cost to avoid, so it is not usable as a safe default.

Net: on xe-serve there is **no config-level fix** for the tick problem. Options are (a) the
client-side guard below, (b) the sampling floor it already uses (temperature 0.7,
`repetition_penalty = 1.0`), or (c) an upstream change to add a configurable, GPU-bitmask-backed
EOS-suppress list analogous to Radiance's `suppress_tokens`.

Note also that the xe-serve build observed (0.19.0) predates none of the relevant fixes: an earlier
version had a *different* Qwen4 EOS bug (greedy argmax launched only 131,072 logits, so both EOS ids
≥ 131,072 could never be selected). That was fixed in v0.13.0; on 0.19.0 both EOS ids are reachable
and behaving, and the tick problem did not reproduce under a direct probe there.

## Client-side guard (covers both engines)

The only mitigation that covers both the `<|endoftext|>` variant and the `<|im_end|>` self-imitation
variant, on both engines, with zero engine cost, is a client guard: when `finish_reason` is `stop`
but the text ends on an **unbalanced** quote/backtick, resend and continue instead of returning to
the user. This also breaks the self-seeding loop. It is the recommended fix for xe-serve and a
useful belt-and-braces on Radiance.

## How to recognize it

- A turn that ends `stop` / `completed` with text ending in `"`, `'` or `` ` `` and little or no
  tool call.
- Correlated with prior turns or tool outputs dense in quoted string literals and backticked code
  (regex sources, JSON, tokenizer configs).
- Server stays healthy; no core, no eviction/preemption counters, no `length` finish.

## Rollback

Radiance: delete the two `<model>.generation.json` sidecars and restart both servers. The
container's `generation.*` metadata becomes the source again and `suppress_tokens` returns to empty.
No binary or source change is involved. To change which ids are suppressed, inspect them with
`/opt/radiance/bin/rad-info <model>.rad` and edit `suppress_tokens`.

## Related

- [REASONING-CLOSE.md](REASONING-CLOSE.md) — the *other* premature-end failure: a literal
  `</think>` mentioned inside reasoning that ends the reasoning block early (fixed in the
  reasoning-close token work). Different mechanism, opposite pipeline side.
- `core/gen_config.h` / `core/engine.cpp` `resolve_sampling_defaults()` (Radiance) — the
  generation-config precedence and `suppress_tokens` semantics described above.
