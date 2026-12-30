# BUG: myai-gpu0 leaks assistant answer tokens into the reasoning channel (pi `openai-responses`)

**Date observed:** 2026-12-29 23:56 UTC (session-local 16:22 file mtime)
**Severity:** High (silent content loss in TUI — a user-facing assistant message can become invisible)
**Component:** myai-gpu0 serving stack (reasoning/content channel separation), observed through pi 1.12.0

## Summary

On one assistant turn, the `myai-gpu0` provider streamed the model's **entire final answer —
including everything after the literal `</think>` closing tag — inside the reasoning item**, and
never emitted any `output_text` delta. Pi classified the whole payload as a single `thinking`
block; because the TUI hides thinking by default, the user saw an empty assistant message.
The answer text was not lost (it is recoverable from the session log and via `ctrl+t`), but it
was silently invisible.

This is a **provider-side** defect: pi's Responses adapter separates blocks strictly by the
provider's output-item type (reasoning item → thinking block, `output_text` item → text block)
and, by design, does not re-split reasoning text on literal `</think>` tags. The serving stack
must switch channels when the model's closing think tag is seen.

## Environment

- pi: 1.12.0 (`@earendil-works/pi-coding-agent`)
- Provider: `myai-gpu0`, model `coder`, API `openai-responses`, thinking level `high`
- Session file: `~/.pi/agent/sessions/--home-vit-Projects-Intel-xe-serve--/2026-12-29T23-28-10-076Z_01a2c421-f75c-756d-9495-ce8d2b6bf20b.jsonl`
- Working dir: `/home/vit/Projects/Intel/xe-serve`

## Evidence (from the session log)

### The leaked turn (log line 1151)

Assistant message metadata:

```json
{
  "api": "openai-responses",
  "provider": "myai-gpu0",
  "model": "coder",
  "responseId": "resp_5bf25778c76166210e9aacb8",
  "stopReason": "stop",
  "thinkingLevel": "high",
  "durationMs": 4453,
  "usage": { "input": 4598, "output": 639, "reasoning": 49, "totalTokens": 54389 }
}
```

Content blocks — **exactly one block, of type `thinking`**:

```text
block 0: type=thinking, len=2303
  "I need to investigate this further. Let me check the details.

   Committed on `fix/qwen4-tick-eos-guard` as d4859e2e. Done. Let me summarize with next
   steps attached.</think>Done — Option A (the diagnostic tick-EOS guard) is implemented
   and committed as `d4859e2e` on `fix/qwen4-tick-eos-guard`.

   **What shipped:** ..."   (full user-facing report follows, all inside this block)
```

- The literal `</think>` tag appears at **char 164** of the thinking text.
- Everything after the tag (the actual report, ~2.1 KB of Markdown) is still inside the same
  `thinking` block. There is **no `text` block** in the message.
- `thinkingSignature` shows the payload arrived as an encrypted reasoning item:
  `{"id":"rs_7d287f59126ed880206ce507","type":"reasoning","summary":[],"content":[{"type":"reasoning_text", ...}]}`
  — i.e., the server classified the post-tag answer tokens as reasoning item content.
- Note `usage.reasoning = 49` tokens: the server's own token accounting counted only 49
  reasoning tokens, yet the reasoning item carried ~2.3 KB of text including the answer. The
  accounting and the item content disagree — the answer was appended to the reasoning item
  without being accounted for.

### The control case (log line 917, same provider/model, ~18 min earlier)

The earlier assistant turn from the same session split correctly:

```text
block 0: type=thinking, len=154
block 1: type=text, len=2135   <- "Written to `docs/TICK-PROBLEM-ASSESSMENT.md`. Summary ..."
```

`responseId: resp_87a64816e2f0b973cd0411bb`, `stopReason: stop`. Channel separation worked here,
so the leak is intermittent, not structural — consistent with a tag-detection race (e.g., the
closing tag tokenizing across a streaming boundary, or the model emitting `</think>` in a form
the server's detector misses).

## Pi-side behavior (verified, not a bug)

Pi's stream adapters classify blocks by provider channel only:

- `openai-completions` path: `reasoning_content` / `reasoning` / `reasoning_text` deltas →
  thinking block; `delta.content` → text block. No `</think>` tag splitting.
- `openai-responses` path: reasoning output items → thinking block; `output_text` items → text
  block. No `</think>` tag splitting either (the only `</think>` handling in the bundle is in the
  llama-cpp classifier's prompt-template code, unrelated to streaming).

So when the server puts answer text into the reasoning channel, pi faithfully stores it as
thinking. The fix belongs server-side.

## Impact

- Any user-facing assistant message can silently vanish when thinking display is off (default).
- Tool-call turns are likely unaffected (tool calls are separate items), but plain text answers
  are fully exposed.
- Recovery exists (`ctrl+t` expands thinking blocks; session log retains the text), but nothing
  signals that an answer was swallowed — from the user's side the model simply "went quiet".

## Proposed fix (myai-gpu0 serving stack)

1. When streaming a reasoning-capable model, detect the model's closing think tag (`</think>`,
   including the case where it spans streaming chunk boundaries — buffer the last few bytes) and
   route all subsequent tokens to an `output_text` item / `content` channel instead of the
   reasoning item.
2. Alternatively, enforce a hard server-side reasoning token budget so the reasoning item is
   closed before the answer is generated.
3. Reconcile `usage.completion_tokens_details.reasoning_tokens` with the actual reasoning item
   length so accounting mismatches like `reasoning: 49` vs ~600 reasoning-channel tokens are
   detectable.
4. Optional hardening (pi-side, upstream feature request): warn or surface a visible placeholder
   when a turn ends with a thinking block containing a `</think>` tag plus substantial trailing
   text and zero text blocks.

## Reproduction hints

- Serve the `coder` model with thinking enabled at `high`, run a long agentic session with many
  tool-call turns, and grep session logs for assistant messages whose only content block is
  `thinking` and whose text contains `</think>`:

  ```bash
  python3 - <<'EOF'
  import json, sys
  for line in open(sys.argv[1]):
      o = json.loads(line)
      m = o.get("message") or {}
      if m.get("role") != "assistant": continue
      blocks = m.get("content") or []
      if len(blocks) == 1 and blocks[0].get("type") == "thinking" \
         and "</think>" in (blocks[0].get("thinking") or ""):
          print(o.get("id"), m.get("responseId"), len(blocks[0]["thinking"]))
  EOF
  ```
## Resolution (2026-12-30): root cause found in the serving stack, fixed

The defect is in radiance's reply parser (`core/text/chatparse.cpp`), not in the model or in
pi's adapter. Two defects combined into the observed shape:

### Defect 1 — a closed inline code span never closed (the leak's exact shape)

`think_track_quotes()` tracks inline code spans so a quoted `</think>` mention stays reasoning.
The whitespace gate `quote_can_open(prev)` — meant to keep markup (``name="``) and scrambled
tails (`"{`) from *opening* a region — was also applied to *closing* a span. A span's closing
backtick sits next to its content (`` `fix/qwen4-tick-eos-guard` ``: preceded by `d`), so the
gate rejected it and the span stayed open for the rest of the line. Every later tag spelling on
that line — including the model's real close — then read as a mention *inside* the span, the
reasoning block ran to the reply's end, and the whole answer was emitted on the reasoning
channel. The leaked turn is exactly this shape: a code span in prose, then the real close on
the same line.

**Fix:** the whitespace gate applies to opening only; a run matching the open span's length
closes it unconditionally.

### Defect 2 — the real-close token offset never met the parser's cursor (the escape hatch was dead)

The parser has an escape hatch for precisely this shape: when the server records that a matched
spelling is the format's real close token (`real_close_end`, reply-relative, from `ReasoningCount`
in the pump), the block ends there regardless of surrounding bytes. But the parser's cursor
(`here`) counts the whole stream, including the generation prompt's tail it was seeded with
(`feed_tail`: with thinking on, the tail is the think opener onward — non-empty on **every**
request that reasons), while the server's offset is reply-relative. The comparison
`here(end) == real_close_end` therefore never matched, the escape never fired, and defect 1 had
no rescue. No test covered it: the existing mode-A tests all place the real close after a line
break, where the newline reset closes the block anyway.

**Fix:** reduce the cursor to reply coordinates before comparing (subtract the prompt tail;
on framed formats, add back frame-dropped header bytes via `fr_raw`), mirroring the existing
reply-relative conversion at the call-attempt site (`att_at - P.tail.size()`).

### Evidence the accounting saw the close

`usage.reasoning = 49` on the leaked turn: the server's `ReasoningCount` *did* match the real
close token at ~token 49 — the server knew where the close was; only the parser failed to act
on it, and the usage field could not be reconciled with the ~600 tokens that followed on the
reasoning channel.

### Regression tests

`tests/chatparse_test.cpp`:

- `a_closed_code_span_before_a_close_on_the_same_line_does_not_swallow_the_answer` — the leaked
  turn's shape (code span + same-line real close), content recovered, no offset needed.
- `a_real_close_is_recognised_when_the_stream_carries_the_prompt_tail` — mode-A shape with a
  non-empty prompt tail and the recorded offset: the escape fires (single-feed and split-feed).

Both fail before the fix (content empty, tag inside reasoning), pass after. Full
`rad_suite_legacy`: 150 cases / 30638 checks, 0 failures.

### A separate family, not changed by this fix

The 2026-12-29T17:01 session (`resp_e0b331edebfb5cc67491b41b`, myai-gpu1/`architect`) had a
`</think>` spelling inside a reasoning passage that was a *genuine quoted mention* (the model was
discussing the close token's bytes in a quoted string) and the reply then ended mid-reasoning
with no close and no answer — an EOS-during-reasoning shape (see `docs/QWEN-EOS-TICK.md`), not a
parser leak. The parser keeps that mention as reasoning, correctly; this fix does not alter it.
