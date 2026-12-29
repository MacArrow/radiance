# RDNA3 (gfx1100) register spills: what to fix, in priority order

Audit of `radiance_home/kernels/libr3d.so` (2.13.0, 3450 kernels, 325 spilling
families, 371 using local memory) joined with the actual kernel selection and
per-op timings of the qwen4exp model `coder`
(qwen4-35b-a3b-iq3r-s-v4-df2.rad) on an RX 7900 XT. Numbers come from a
`profile-ops: true` decode probe at 4K prompt and the `debug-graph` band dump
(kept on myai at ~/scratch/coder-probe.log and ~/scratch/coder-graph.log).

Method: `python3 /opt/strata/engine/terminal/tools/hip/spill_audit.py <libr3d.so> --arch gfx1100`
(reports per family: spilled regs and private_segment bytes; /opt/rocm/llvm/bin/llvm-readelf
--notes reads sgpr_spill_count/vgpr_spill_count per kernel). Selection ground
truth: radiance `debug-selection: true` + `debug-graph: true` on the gfx1100 card.

## Fix these (they run on the served decode path)

1. **halo_gemm_bf16_nt_m16_kernel** — libhalo/halo_gemm_bf16_nt_m16.hip:367,
   row `gemm_nt_bf16_m16_halo` (r3d_rows.cpp:4966).
   ALL 32 instantiations spill: 98 regs / 140 B chained (96/132 unchained).
   Hot: `gemm_nt` bf16, 5615 calls, ~124 ms total, ~195 us/call, roughly 5-8%
   of decode device time (ple_key and qsa gate projections). Worst spiller
   actually on the path. Start with the chained variant (it costs +2 regs);
   the MT/TEMPORAL/CH template set carrying M=1..16 rows suggests one tile
   accumulator set is one waveframe too large - try moving epilogue staging to
   LDS or dropping MT for the decode geometries.

2. **r3dh_gemm_w2a8_kernel<1,8,*>** — r3dh_gemm_w2a8.hip, row
   `gemm_nt_q_w2a8_halo` (r3d_rows.cpp:4850). 36 regs / 148 B chained.
   Runs in the DFlash2 draft head every speculative round (~282 us/call).
   Cheaper win than #1: only the M<=2 decode instantiation matters.

3. **r3dh_gdn_recurrent_update_kernel (chained)** — r3dh_gdn_recurrent_update.hip:48/:296,
   row via r3d_rows.cpp:3690 (`gdn_conv_recurrent_update_had`). 15-16 regs /
   64 B chained (11-12 / 44-48 B unchained), 2340 calls, ~106 ms total. The
   chained-launch form is consistently ~4 regs worse than unchained; if the
   chain prologue is what pushes it over, gate chaining for this kernel.

4. Minor, only if free: `r3dh_attn_prefill_kernel<24,48,256,8,4,0,1178359307,0>`
   (r3d_attn_prefill_h256.hip:1249) 14 regs / 60 B - prefill only;
   chained `iqr_gemv_kernel<FormT<6u,B...>>` B=4/5 5-6 regs (r3dh_gemm_iqr.hip:90,
   decode gemv for the i8a8 IQR projections); `gemm_mxfp4a8_mrow_kernel<8,4>`
   9 regs (dflash fc). All under ~1% of time individually.

## Do NOT prioritize (big spillers that are not on this model's path)

ds41_index_score_kernel (202-215 regs), gemm_i8a8_tile_kernel<*,256> in
r3d_gemm_i8a8.hip:220 (198 regs / 564 B - qwen4 uses the halo rows instead),
post_collapse_norm_kernel (172), halo_attn_dense_kernel (100-134, qwen4 is
paged), moe_gemm_q_kernel<3,false,8u,4u,2u,...> e4m3/w4a8 rows (125 / 364 B -
qwen4 uses moe_gemm_iqr, which is clean), qsa_score_mx_* (mxfp4 QSA),
qsa_score_kernel<6-8,*> (heads=6..8 models; qwen4 heads=4 is clean).

## What is already clean on the qwen4 decode path

attn_decode_ghq_h256_gqa8_bs4_i8, moe_gemm_iqr (moe_iqr_kernel), logits_gemm_i8,
halo i8a8 m16/tiled gemms, hc_*, router_gemm_topk_scatter, qsa_score<4,8>,
gdn_chunk_scan/kkt_solve. Measured steady state on the 7900 XT: ~387 tok/s
single-stream decode, ~645 tok/s with 4 concurrent sequences.

## Verify after any change

Re-run the audit (`spill_audit.py`, expect the family gone or regs <= ~64),
then re-run the profile probe: `profile-ops: true` + `debug-selection: true`
config, radbench-style request, compare `us/call` for the touched op family.
Rule of thumb (as used in strata prof/README): a family is worth touching only
if it both spills AND takes >2% of measured total time; otherwise the spill is
noise until the kernel changes for another reason.

---

# Status after the 2026-11 pass (this working tree)

## #1 halo_gemm_bf16_nt_m16_kernel -- FIXED

`libhalo/halo_gemm_bf16_nt_m16.hip`. The dot loop ran to a runtime `niter`, so
`wbuf[t]` was a dynamic index into a 32-VGPR array; the allocator could not
honour that and put the tiles in the private segment. Changed to a fixed eight
with `if (t >= niter) break;` under `#pragma unroll`, so every `wbuf[t]` is a
static index. The sums are unchanged, in the same order: tile t contributes
exactly when `t < niter`, as before.

- All **64** instantiations (not 32 -- the audit's `--top` cut the list):
  98 spilled regs / 140 B private -> **0 / 0 B**.
- Library-wide: 325 spilling families -> **261**, 371 using local memory ->
  **307**. The 64-family drop is exactly this kernel.
- Speed, `rad-kbench --op gemm_nt --timing-only --report`, best of two runs,
  all 15 geometries: **-0.2% total, never slower on any single geometry**.
  (A first single-run comparison read +0.9%; that was a 2% graphics-clock
  difference between runs, 2940 vs 2885 MHz, not the change.)
- Correctness: `rad-kbench --op gemm_nt --all-rows`, 936 checked / 936 passed /
  0 diverged, including the `gemm_nt_bf16_m16_halo` row at M=1,2,4,8,16.

Note the doc's suggestion (move epilogue staging to LDS, or drop MT) was not
needed: the spill was never the epilogue, it was the dynamic array index.

## #2 r3dh_gemm_w2a8_kernel<1,8,*> -- NOT A REAL TARGET

The named instantiation is not the one that runs. The row resolves
`mb=1, npw=1`, so the launch is `r3dh_gemm_w2a8_kernel<1,1,...>`, which is
**clean on both arches**: 0 spilled regs on gfx1100, and on gfx1201
`<1,1,false/true,r4dchain/R4dUnchained>` is 0 spilled / 0 B. The 36-reg
`<1,8,*>` family exists but nothing selects it. Same for the RDNA4 side:
`r4d_gemm_w2a8_nt_kernel<4,4,*>` spills 100 regs / 400 B, also unselected.

## #3 / #4 gdn recurrent update and the rest -- measured, left alone

The GDN kernel keeps its 64-element state in registers, so its spill is
structural. Two things were measured to decide:

- Making the quantised-output pointer a compile-time constant (the kernel
  branches on a runtime `oq`, so all four epilogues are compiled in) moves the
  count only 16 -> 14 regs chained and 11 -> 9 unchained. The epilogue is not
  the pressure; the state is. Not worth the instantiation doubling.
- The kernel is latency-bound, not bandwidth-bound: 32 blocks x 128 KB of state
  in ~51 us is ~78 GB/s on a card with ~640 GB/s, so the ~23% extra spill
  traffic is not what limits it.

`r3dh_attn_prefill_kernel` (prefill only) and the `iqr_gemv` / `mxfp4a8_mrow`
minors were left as they are: all under 1% of time.

## RDNA4 (gfx1201) check on the qwen4 path

Ran the same model on the R9700 (`ROCR_VISIBLE_DEVICES=1`; note `cards: [1]` in
a config is ignored when the card is not enumerated, so use the env var).
Selection differs from RDNA3 in ways that matter:

| op | RDNA3 (gfx1100) | RDNA4 (gfx1201) | RDNA4 spills |
|---|---|---|---|
| `gemm_nt` M<=16 | `gemm_nt_bf16_m16_halo` | `gemm_bf16_nt_m16` -> forwards to the WMMA m64 kernel | 0 (19 instantiations) |
| `gemm_nt_q` i8a8h | `gemm_nt_q_iqr_m64` | `gemm_iqr_nt_m64` | 0 (2240 iqr kernels) |
| `gemm_nt_q` w2a8 | `gemm_nt_q_w2a8_halo` | `gemm_w2a8_nt` | 0 at `<1,1,*>` |
| `gdn_conv_recurrent_update_had` | oq_i8=0 + separate had_quant | **fuses the quantiser**, oq_i8=2 | **35 regs / 112 B** |
| `qsa_score` | `<4,*>` clean | `<4,*>` clean | 0 |
| attn / moe / hc / logits / router | clean | clean | 0 |

So RDNA4 has **no** equivalent of the RDNA3 #1 problem -- it has no scalar m16
kernel at all, and the WMMA m64 kernel it forwards to is clean.

The one RDNA4 kernel worth watching is the GDN recurrent update, which is
*worse* than RDNA3's because it fuses the quantiser:
`r4d_gdn_recurrent_update_kernel<1,3,1,1,1,0,0,1,r4dchain,TREE=0>`,
**35 spilled VGPRs / 112 B private**, at 3.26% of decode device time
(420 calls, 51.4 us/call) -- above the 2% bar, but for the same structural
reason as #3 above. The TREE=1 variant of the same family is worse still
(36 VGPR + 166 SGPR / 136 B) and is the speculative-tree path.

RDNA4 device-time shares for reference (4K prompt, 96 tokens):
moe_gemm_q 24.9%, gemm_nt_q 19.6%, hc_read 10.2%, attn_paged 4.9%,
hc_write_read 4.5%, moe_gather 3.6%, hc_enter 3.5%, gdn 3.3%.

## Method notes for the next pass

- `spill_audit.py --top N` truncates: it reported 32 instantiations of the m16
  kernel where there are 64. Use a large `--top`, or the per-kernel reader in
  `~/scratch/spillfix/spill_grep.py`, which reads the metadata out of a linked
  `.so` or a `.o`.
- The worst spillers in the library are mostly *not* on this model's path
  (`ds41_index_score_kernel` 215 regs, `gemm_i8a8_tile_kernel<*,256>` 198).
  Confirm a kernel actually launches before spending time on it: a temporary
  `RADIANCE_KTRACE` print at the launch site is the cheap way, and the patch
  is kept at `~/scratch/spillfix/ktrace-instrumentation.patch`.
- Compare timings best-of-N with the MHz column checked; a 2% clock difference
  between runs is larger than most kernel-level effects here.

## Correction: `architect` on the R9700 is NOT qwen4

The RDNA4 section above ran `qwen4-35b-a3b-iq3r-s-v4-df2.rad` on the R9700. The
model that card actually serves is `qwen3.8-next-flash-iqr-v4.rad` ("architect",
port 8080). Both containers report `arch=qwen4exp`, so they share the plugin and
~120 rows, but they are not the same kernel set.

Differences that matter (selection graphs: `~/scratch/spillfix/graph-arch.txt`
for architect, `graph-rdna4.txt` for qwen4):

| | architect (qwen3.8-next-flash) | coder (qwen4-35b-a3b) |
|---|---|---|
| layers | 48 | 40 |
| attention | GQA **12** (`attn_*_h256_gqa12_i8`) | GQA **8** (`attn_*_h256_gqa8_bs4_i8`) |
| hyper-connection | **e4m3** (`hc_read_e4m3`, `hc_write_read_e4m3`, `mtp_enter_e4m3`) | bf16 |
| MoE | **`moe_gemm_w4a8i8`** | `moe_gemm_iqr` + `gemm_mxfp4a8_*` |
| speculation | MTP (`num-speculative-tokens: 3`) | DFlash2 |

10 rows are architect-only, 28 are qwen4-only. qwen4 uses four `gemm_mxfp4a8_*`
rows (104 matched selections) that architect never touches; architect uses
`moe_gemm_w4a8i8`, `gemm_iqr_gated` and the e4m3 hc/mtp rows that qwen4 never
touches.

### architect's device time on gfx1201 (4K prompt, profile-ops)

| op | share | row | kernel | spills |
|---|---|---|---|---|
| `moe_gemm_q` | **55.72%** | `moe_gemm_w4a8i8` | `moe_gemm_q_kernel`, `moe_w4_rows_kernel`, `moe_i8_pf_kernel`, `moe_i8_sdot_gu_kernel`, `moe_down_dec_kernel` | **0 -- all clean** |
| `gemm_nt_q` | 17.23% | `gemm_iqr_nt_m64`, `gemm_iqr_gated` | iqr | 0 |
| `hc_write_read` | 7.24% | `hc_write_read_e4m3` | hc | 0 |
| `gdn_conv_recurrent_update_had` | 3.05% | `..._k128_v128_bf16` | `r4d_gdn_recurrent_update_kernel` | **35 v / 112 B** |
| `logits_gemm` | 2.57% | `logits_gemm_i8` | | 0 |
| `gemm_nt` | 2.19% | `gemm_bf16_nt_m16` -> m64 | | 0 |
| `router_gemm_topk_scatter` | 2.16% | | | 0 |
| `gemm_nt_q_gated` | 1.63% | `gemm_iqr_gated` | | 0 |
| `attn_paged` | **0.44%** | `attn_*_h256_gqa12_i8` | `r4dchain_attn_decode<1,16,256,12,4,0,...>` | 31 v / 80 B |

So architect's dominant cost is a MoE path whose kernels are **all spill-free**,
and the only spilling kernel above the 2% bar is the same GDN recurrent update
already covered above. architect is MoE-bound; qwen4 is not (its `moe_gemm_q` is
24.9% and its `attn_paged` is 4.85%, eleven times architect's).

The one architect-specific spiller worth naming is prefill attention:
`r4d_attn_prefill_kernel<24, 48, 256, 12, 4, 0, ...>` -- **177 spilled VGPRs /
368 B**, the GQA-12 form reached through `r4d_attn_paged_h256_gqa12.hip`, which
includes `r4d_attn_paged_gqa8.hip` and launches the shared prefill kernel. It is
nearly free at decode (attention is 0.44% of the time above) but would matter on
a prefill-heavy workload, where architect already runs ~2.9x slower than qwen4
(1846 tok/s vs 5348 tok/s at 4K).

### Another false positive found

`r4d_gemm_w4a8_nt_m64_kernel<4,8,*,*>` spills **1397 regs / 2360 B** (chained
form 1523 / 2316 B) -- by far the worst spiller in libr4d after the GDN family.
The row is `gemm_w4a8_nt_m64` (`r4d_rows.cpp:5295`), and **neither model ever
selects it**: zero occurrences in either selection graph. Same pattern as the
RDNA3 `r3dh_gemm_w2a8_kernel<1,8,*>` -- the worst-looking numbers in the library
are usually not on the path.

### Net

Of the two RDNA4 models, neither has a spill problem worth fixing today. The GDN
recurrent update is the only kernel above 2% that spills, on both, and its spill
is structural (64-element state in registers). The prefill attention kernel is
the one to revisit if architect's prefill throughput becomes the target.
