# Reasoning Close-Tag Leak

A model that writes `</think>` inside its own reasoning — quoting a passage, naming the token, or
reproducing a prompt — ends the reasoning block early. The remainder of the reasoning is delivered
as answer text. This document describes the failure, why the delimiter-level guards added so far do
not resolve it, and the fix that does: deciding the close from the **token** that produced it rather
than from the bytes it spelled.

## Symptom

With reasoning enabled, a reply's reasoning is split from its answer at the format's
`reasoning_close` delimiter. When the model mentions that delimiter in prose, the split happens at
the mention instead of at the block's real end:

```
reasoning_content: The user asks: "Explain why a parser that splits on the literal string
content:            </think> can be fooled, then say done."      <-- reasoning, delivered as answer
```

Two distinct bad outcomes follow from the same cause:

| Outcome | What the client sees |
|---|---|
| **Leak** | Reasoning prose appears in `content`. Visible garbage. |
| **Empty answer** | The block swallows the real close, `finish()` closes at end of reply, and `content` is empty. The answer is lost. |

The second is the worse of the two, and it is silent: the request succeeds, the reasoning is
plausible, and there is no answer.

## Root cause

`core/text/chatparse.cpp`, `St::Think` (line 2813). The reasoning block is scanned by a DFA
(`class Dfa`, line 38) built over the format's `think_breaks` patterns. The moment the automaton
reaches a word state matching `reasoning_close`, the block ends:

```cpp
case St::Think: {
    const Dfa& d = P.breaks ? F.think_breaks : F.think;
    for (;;) {
        p = scan(d, p, e, &hit, [this](const char* q, size_t n) { think_out(q, n); });
        if (hit != 0) break;
        const std::string& tag = d.pattern(hit);
        if (!quoted_close_tag()) break;
        think_out(tag.data(), tag.size());
    }
    if (hit == 0) { flush_think_hold(true); think_handoff = false; trail = 0; st = St::ThinkCloseWs; }
```

The parser sees **bytes only**. A close written by the model as the single special token is
byte-for-byte indistinguishable from the same characters written as ordinary BPE tokens. There is
nothing in the byte stream that says which happened, so no byte-level rule can decide correctly in
both directions.

`quoted_close_tag()` (line 1667) is the current guard. It keeps a close as reasoning when it lands
next to, or inside, a quoted region:

```cpp
bool quoted_close_tag() const {
    if (think_last == '`' || think_last == '"' || think_last == '\'') return true;
    return think_code != 0 || think_in_quote;
}
```

`think_track_quotes()` (line 1698) lexes the reasoning for open inline code spans (a run of
backticks) and double-quoted strings. Three bounds keep it from being worse than the bug it fixes:
regions end at a line break; a quotation may only open after a space or tab; and a run of three or
more backticks does not open a region.

## Evidence

### The dominant real-world shape needs region tracking, not adjacency

The first guard checked only the single byte before the tag. Live sessions showed that is not the
shape that occurs. The model quotes a user instruction verbatim:

```
The user asks: "Explain in your reasoning why a parser that splits on the literal string </think> can be fooled, then say done."
```

The byte before the tag is a **space**, and the byte after it is a **space**. An adjacent-byte rule
cannot fire, and neither can a one-character lookahead. Only tracking the quote that opened the
passage works. This was confirmed by differential testing against two servers on the same weights:

| server | reasoning | content |
|---|---|---|
| xe-serve | 89 chars, ends `...the literal string ` | ` can be fooled, then say done."...` |
| radiance (before region tracking) | 89 chars, ends `...the literal string ` | ` can be fooled, then say done."...` |

Identical. After the region-tracking guard, both the quoted-passage and the discuss-the-parser
prompts read clean, with the full reasoning intact and a real answer.

### Region tracking fixed the catastrophic shape but not all of them

Session-level scan of a live pi session, counting assistant messages whose reasoning ends mid-
sentence while a substantial text block follows:

| window | assistant messages | spills |
|---|---|---|
| before region tracking | 275 | 24 (8.7%) |
| after | 30 | 3 |

The rate is comparable, but the **character** changed, which is the meaningful signal:

```
before:  think=21   -> text=1592      block closed almost immediately
         think=42   -> text=8740
         think=84   -> text=536
         think=85   -> text=1485

after:   think=4451 -> text=3076      reasoning intact for thousands of chars
         think=2182 -> text=17139
         think=4769 -> text=3651
```

The catastrophic early closes are gone. What remains are the shapes below.

### The four failure modes

| # | Shape | Mechanism | Outcome |
|---|---|---|---|
| **A** | Real close token immediately after a dangling delimiter — ``like `</think>`` with no closing backtick | Byte before the tag is a backtick, so the guard reads it as a mention | **Empty answer.** The reply text is absorbed into reasoning. |
| **B1** | Nested backtick inside a code span — `` `If reasoning ends with \`...` `` | The inner run matches the span's length and closes it, leaving the tag outside any region | **Leak** |
| **B2** | Close tag inside a fenced block — `` ```` ```</think>```` `` | Runs of 3+ backticks are deliberately not tracked, so the tag is unprotected | **Leak** |
| **B3** | Malformed Markdown, nested delimiters of mixed length | Same as B1 | **Leak** |

Mode A is the dangerous one, and it is reproducible deterministically at temperature 0. A prompt
that asks the model to write the literal closing tag produces reasoning ending mid-code-span and
`content` empty, while the same request without the literal-tag clause answers normally — isolating
the delimiter as the cause.

## Why delimiter heuristics are exhausted

Every variant tested trades one failure for another:

| Variant | Leak (modes B1–B3) | Empty answer (mode A) | `chatparse_test` |
|---|---|---|---|
| No tracking | Catastrophic early closes | No | pass |
| **Region tracking, 1–2 backticks, balanced** *(current)* | B1, B2, B3 | Yes | pass |
| Sticky spans, all run lengths | None | **Worse** | **fail** (`content=""`) |

The third row was implemented and measured: making a code span stay open to the end of the line
does protect the tag in all three leak shapes, but on a reply that opens a fence and never closes
it, it swallows the answer and the contract test fails with `content=""`. That converts a visible
leak into a silently lost answer, which is a worse regression, so it was reverted.

No byte pattern separates the cases, because the cases are not distinguished by bytes. Mode A and
mode B2 are the *same* byte sequence — a close tag preceded by backticks — and they require opposite
decisions. The only information that separates them is whether the close came from the format's
close **token**.

## Upstream reference

xe-serve addressed this in PR #518 (`SergiioB/xe-serve`, merged), in
`src/tokenizer.cpp`, `ReasoningSplitter::push` (around line 5338):

```cpp
if (id >= 0 && id == end_tag_id_ && !end_tag_.empty()) {
    // The real close token always ends the block, even when the reasoning right before it
    // ends with a backtick or quotes the tag.
    pos = hold_.rfind(end_tag_);
} else if (pos != std::string::npos) {
    // ... a spelling directly after a quote character never closes it.
```

The relevant commits are `bcbb24aaf`, `de34b2ba` (the reasoning guard) and `24fde7e75` (tool-call
fixes). The PR body documents the residual explicitly:

> The quote guard inspects only the character immediately before the tag. When the model emits a
> quoted mention as the real special token (`248069`) instead of spelling it with ordinary tokens,
> the token-id path closes the block unconditionally and the mention still leaks. [...] Closing it
> fully would need a one-token lookahead.

Differential testing confirms the residual is real: xe-serve leaks on the quoted-passage prompt in
exactly the way described above. Its adjacent-byte rule cannot fire when the tag is preceded by a
space. So neither upstream's guard nor its token-id path is sufficient alone — **radiance's region
tracking plus a real-close signal covers more ground than either does on its own**, and the two
should be combined rather than one substituted for the other.

For the architect model the relevant ids are `248068` (`<think>`) and `248069` (`</think>`).

## The fix

Decide the close from the token that produced it. When the incoming text ends with the format's
close token, the block ends there regardless of delimiters. When it does not, the bytes are a
spelling and the region guard applies.

This resolves all four modes at once:

- **A** — the real token closes definitively, so a dangling backtick before it no longer swallows
  the answer.
- **B1–B3** — a spelling that is not the real close keeps the region guard, so nested backticks and
  fenced blocks no longer leak.

### Why `ReasoningSpan` / `ReasoningCount` is the right source

`core/rad_core.h` already declares everything needed. `ReasoningSpan` (line 699) carries the close
token and its multi-token forms:

```cpp
int32_t close = -1;           /* the token that ends the block; -1: no countable block */
int32_t close_seq[kMaxSeq] = {};
uint8_t n_close  = 0;
int32_t close_alt_last = -1;
```

`ReasoningCount::push(span, tok)` (line 728) advances the block's state one emitted token at a time
and is **already called per token** in the generation loop, immediately before the detokenizer:

```cpp
// core/server/server.cpp, around line 1056
g.think.push(r.sp.reasoning, buf[i].token);
if (r.shape == ApiShape::LlamaNative || r.return_tokens)
    g.tokens.push_back(buf[i].token);
std::string piece = g.detok->push(buf[i].token);
if (!piece.empty()) g.text += piece;
```

So at the moment the close token is generated, the server knows both that it is the close and the
byte offset in `g.text` where its text ends. No per-byte token alignment is needed — one offset per
reply is enough.

### A dead end worth recording

`Generation::stops_floor` (`core/server/server_priv.h:39`) is documented as "where in `text` the
reasoning block's closer ends", which looks like exactly this signal. It is not: it is driven by
the request's `stops_after` string and is only populated when the client supplied one
(`core/server/server.cpp:1100`). It cannot be reused.

### Implementation

1. **Record the offset.** Add `size_t real_close_end = std::string::npos;` to `Generation`
   (`core/server/server_priv.h`). In the generation loop, when `g.think` transitions to
   `ReasoningCount::Done` having matched a close token, set
   `g.real_close_end = g.text.size()` — the offset just past the close token's last piece. Handle
   the multi-token `close_seq` case by recording on the final token of the sequence.

2. **Plumb it to the reader.** Extend `ReplyStream::feed` (`core/text/chatparse.h:191`) with an
   optional argument carrying the reply-wide offset at which the real close ends:

   ```cpp
   void feed(std::string_view bytes, std::vector<ReplyEvent>* out,
             size_t real_close_end = std::string::npos);
   ```

   Two call sites, both of which already have the value in scope:
   - non-streaming: `rd->feed(g.text, nullptr)` at `core/server/server.cpp:1334`
   - streaming: the chunk push at `core/server/server.cpp:1681`, where
     `g.delta->add_token_ids(...)` is already called immediately before

   `ReplyReaderBridge::feed` (`core/server/bridges.h:457`) forwards to the format's stream, so it
   needs the same parameter.

3. **Track an absolute offset cursor inside the parser.** This is the delicate part. `scan()`
   (line 1895) holds back a partial-delimiter prefix in `hold`, and `read_again()` (line 1934)
   re-reads queued bytes, so the position the parser is at is *not* naively the reply offset. The
   cursor must advance by bytes actually consumed and must not double-count bytes re-read through
   `read_again()`. Bound the risk with `ReplyParser::hold_bound()` (documented at
   `core/text/chatparse.h:168`) as the maximum displacement.

4. **Decide in `St::Think`** (line 2813):

   ```cpp
   // Pseudocode for the decision at a matched close ending at absolute offset x.
   if (real_close_end != npos && x == real_close_end)
       close definitively;              // the real token: mode A
   else if (!quoted_close_tag())
       close;                           // a spelling with no quote around it: unchanged behaviour
   else
       keep as reasoning;               // a spelling inside a quoted region: modes B1-B3
   ```

   Keeping `quoted_close_tag()` as the fallback means a format with no countable reasoning block
   (`ReasoningSpan::known()` false, so no offset is ever recorded) behaves exactly as it does today.

5. **Guard the failure direction.** If the recorded offset never materialises — the model never
   emits a real close — `finish()` already closes the block at end of reply, so the damage from an
   over-eager region is bounded to one turn. Preserve that.

### Test plan

Add to `tests/chatparse_test.cpp` (suite `rad_suite_legacy`, run with
`ctest -R '^chatparse_test$'`):

| Test | Shape | Asserts |
|---|---|---|
| `a_real_close_token_ends_the_block_after_a_dangling_delimiter` | Mode A | reasoning ends at the close; `content` is **not** empty |
| `a_nested_backtick_does_not_open_a_region_around_the_close` | Mode B1 | the spelling stays in reasoning |
| `a_close_tag_inside_a_fenced_block_stays_in_reasoning` | Mode B2 | the spelling stays in reasoning |
| `a_text_spelling_with_no_quote_around_it_still_closes` | regression | unchanged behaviour when no region is open |
| `no_recorded_close_offset_behaves_as_before` | regression | formats without a countable block are unaffected |

Existing coverage to keep green: `a_quoted_reasoning_close_inside_reasoning_does_not_end_the_block`
and `a_close_tag_inside_a_quoted_region_stays_in_the_reasoning`, plus
`adversarial_replies_agree_with_the_old_path_or_differ_as_documented` and
`fuzzed_replies_never_break_the_contract`, which are the two that rejected earlier variants.

Baseline to reproduce: `cmake --build build -j8` then `ctest -L fast -E 'images_test|videos_test'`
should be 203/203. (`images_test` and `videos_test` fail for an unrelated missing-ffmpeg reason.)

### Rollback

The change is confined to the reasoning-close decision. Reverting the `feed()` argument and the
`St::Think` branch restores current behaviour exactly, since the fallback path is the existing one.
Deployed binary for reference: `/opt/radiance/bin/radiance`, md5
`29792f857a8ce7aa7efc5826922fe80e`, configs `/opt/radiance/conf/gpu0_coder.yaml` and
`gpu1_qfn.yaml`.

## Note on the measurements above

The session used for the spill counts was itself a debugging session for this bug: its reasoning
repeatedly contains literal `</think>`, backtick fences and `\n` literals, because that is what was
being analysed. That makes it a worst-case corpus and inflates the apparent leak rate relative to
ordinary coding work, where reasoning rarely contains the delimiter. The counts establish the
*shapes* of the remaining failures, not a production leak rate.

## Companion deployment fix: suppressing the premature ` end token

This section is **not a source change** and is not part of the five commits. It is a
runtime model-configuration mitigation deployed beside the Qwen checkpoints. It shares
root-cause space with this document (a turn ending earlier than it should) but sits on the
opposite side of the pipeline: the commits fix an *output*-side close-tag **leak** (reasoning
delivered as answer), while this removes an *input*-side premature **end-of-turn**.

### The failure it targets

A second truncation signature was observed in the pi agent sessions (`radiance_gh`, `tt-infer`):
an assistant turn ending `stopReason=stop`, `rawStopReason=completed` (a clean end-of-sequence,
not `length`, not a crash), with text cut off mid-sentence immediately after a quote or backtick,
often with no tool call. This is the failure mode `core/gen_config.h` names verbatim:

    "a model tuned with a truncated tail occasionally draws end-of-turn early: replies stop
     short, and agent turns arrive with text and no tool call."

Both served models declare two end-of-generation ids:

    generation.eos_token_id = [248046, 248044]   # [<|im_end|>, <|endoftext|>]

`248046` (`<|im_end|>`) is the real turn-ender. `248044` (`<|endoftext|>`, also the pad/bos id) is
a secondary stop token the model occasionally samples right after a quote/backtick. It is a
control token with `add_bos = 0` / `add_eos = 0`, so it is never auto-injected and never
legitimate sampled content.

### The change

A generation-config sidecar for each model suppresses `248044`:

    /opt/radiance/models/qwen3.8-next-flash-iqr-v4.generation.json      # architect :8080
    /opt/radiance/models/qwen4-35b-a3b-iq3r-s-v4-df2.generation.json    # coder     :8081

Each holds `temperature 1.0, top_k 20, top_p 0.95, do_sample true` (a verbatim restatement of the
container's own `generation.*` values) plus `"suppress_tokens": [248044]`. The restatement is
required because `resolve_sampling_defaults` (core/engine.cpp) uses the first generation-config
source *whole, never blended* — a file stating only `suppress_tokens` would otherwise drop the
container's sampler values. Verified with a harness linked against `gen_config`: it resolves to
`served temp 1.0, top_k 20, top_p 0.95, min_p 0, suppress_tokens=[248044]`.

Startup confirmation (both models):

    I sampling defaults for requests that send none: temperature 1.00, top_k 20,
      top_p 0.95, min_p 0.00 (from /opt/radiance/models/<model>.generation.json)

### Why it cannot affect performance or drop a sequence to CPU

- `suppress_tokens` is applied by the `sample_mask` GPU op (`op_mask_` in core/sample/sampler.cpp),
  issued **only when the list is non-empty**; empty means zero added cost.
- There is **no CPU fallback** for that op: an unresolved kernel refuses the request with
  `RAD_E_NOKERNEL`; it is never silently lowered to CPU. So no sequence drops to host execution.
- No penalty / DRY / XTC / typical-p / min-p stage is enabled, so none of those kernels are added
  and the greedy path (temperature 0, which pi sends) is unchanged apart from the one masked id.

### Scope and honest limits

Suppression removes the `248044` trigger only. It deliberately leaves the real turn-ender `248046`
(`<|im_end|>`) live, because blocking it would break normal end-of-turn. A *separate* trigger — the
model imitating its own prior turn that itself ended on a quote and closing with `<|im_end|>` —
is therefore **not** cured by this file. That self-seeding variant is best broken client-side (a
continue-on-unbalanced-quote guard) and by not leaving dangling quotes at turn ends.

Empirically after the restart: the live `radiance_gh` session that had been aborting almost every
turn ran 6 consecutive `stop=toolUse / raw=completed` turns with no truncation, and the real
aborted tt-infer context replayed 6/6 clean (reasoning + content, never ending on a quote).

### Rollback

Delete the two `.generation.json` files and restart both servers; the container `generation.*`
metadata becomes the source again and `suppress_tokens` returns to empty. No binary or source
change is involved.
