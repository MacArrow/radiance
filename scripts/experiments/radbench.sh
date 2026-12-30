#!/bin/sh
# radbench.sh -- prefill + decode benchmark for a running radiance server, shaped like the
# strata protocol (prompts of ~4096 and ~40061 tokens, 512 generated tokens, greedy).
#
#   P=8100 NS="4096 40061" scripts/experiments/radbench.sh
#
# Uses the server's own reported timings (usage.timings: prompt_per_second,
# predicted_per_second, ttft_ms, draft_n_accepted). Every request gets a fresh leading
# nonce so the prefix cache cannot serve it; cached_tokens is printed to prove it.
P="${P:-8100}"
H="${H:-127.0.0.1}"
ROOT="${ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
. "$ROOT/scripts/serve-common.sh"
URL="http://$H:$P"
CORPUS=/dev/shm/radbench-corpus.txt
BPT=4
NS="${NS:-4096 40061}"

rad_build_corpus "$CORPUS" $((${NS##* } * BPT + 8192)) "$ROOT"

ask() { # $1=tokens $2=max_tokens $3=suffix-or-empty -> prints one summary line
    f=/dev/shm/radbench-p-$$.txt
    { printf 'nonce %s %s\n\n' "$RANDOM" "$(date +%s%N)"
      head -c $(($1 * BPT)) "$CORPUS"
      [ -n "$3" ] && printf '%s' "$3"
    } > "$f"
    jq -Rs --argjson mt "$2" '{prompt: ., max_tokens: $mt, temperature: 0, stream: false}' < "$f" \
      | curl -s --max-time 3600 -X POST "$URL/v1/completions" \
          -H 'Content-Type: application/json' --data-binary @- > /dev/shm/radbench-o-$$.json
    rm -f "$f"
    jq -r --arg l "$1/$2" '
        .timings as $t | .usage as $u |
        "\($l)\tprompt \($u.prompt_tokens) tok (cached \($u.prompt_tokens_details.cached_tokens // 0))" +
        "\tprefill \($t.prompt_per_second | tostring | .[0:6]) tok/s" +
        "\tdecode \($t.predicted_per_second | tostring | .[0:6]) tok/s" +
        "\tgen \($u.completion_tokens)" +
        "\tdraft \($t.draft_n_accepted // 0)/\($t.draft_n // 0)" +
        "\tttft \($t.ttft_ms | tostring | .[0:7]) ms"' /dev/shm/radbench-o-$$.json
    rm -f /dev/shm/radbench-o-$$.json
}

echo "== prefill (max_tokens 1; two reps each, both shown) =="
for N in $NS; do
    ask "$N" 1 ""
    ask "$N" 1 ""
done

echo "== decode (512 generated) =="
for N in $NS; do
    ask "$N" 512 ""
done
# The 4K corpus text can end in a spot greedy stops immediately; steer it to keep generating.
ask 4096 512 $'\n\nContinue the document above in the same style, at length.'