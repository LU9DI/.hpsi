# HPSI — test-time optimization (test-speed protocol)

Mother rule: **triage only fails early, never approves**. Gate unchanged
(≥3.50×, PPL ≤+5% per window + aggregate, hashes); approval only with a
complete measurement of the 4 windows. Thresholds pre-fixed in
`triage.py`; changing a threshold after seeing a result invalidates the
round's triage.
Savings numbers = **estimate** (`estimate.py`), not measurement.

Fact that drives the design: encode = 2300–5500s of a 4000–8100s run.
Eval is the smaller slice; the big lever is not finishing the encode of
a dead candidate and not re-encoding a tensor that did not change. And
the worst window (w1_replica; v17 +18.14% vs +8.79% aggregate) is the
real constraint: getting it to +5% requires an excess ratio of 0.293
(aggregate: 0.579).

## 1. Staged triage (execution order)

| Stage | What | Aborts if (pre-fixed) |
|---|---|---|
| 0 | Local synthetic + sampled canary (already exists) | canary fails the mechanism |
| 1 | Encode with checkpoints at 25/50/75% of **sensitivity** (sum of weighted canary error, not layer count): applies the partial to the model, measures 2 seqs of the worst window, projects excess ÷ fraction | projection >+10% (25%), >+7.5% (50%), >+6.5% (75%); or partial alone >+5% with ≥50% |
| 1b | Aggregate canary during encode (no eval) | projected excess ratio vs previous version >0.75 at 50% (needs ≤0.579 aggregate / 0.293 worst window to get out of v17) |
| 2 | Full encode → **worst window first**, seq by seq | accumulated >1.15× the window's total budget (+ allowance −0.005 NLL/token for the rest); window closed >+5% ⇒ gate failed, does not measure the other 3 (gate mode) |
| 3 | Worst window ≤+5% ⇒ measures the other 3 + aggregate + hashes | — (complete measurement, the only one that approves) |

Implementation notes (for the parent to apply post-v18, not touched here):
- A partial checkpoint is viable in the current pipeline: calibration
  already captured, encoded tensors already on disk; applying the
  partial destroys the original only of an already-encoded tensor. If
  it continues, it encodes the rest (still original); if it aborts, the
  run ends. No restore.
- **Gate mode ≠ mechanism mode**: aborting after the worst window loses
  the aggregate, hence loses the pre-registered excess ratio vs the
  previous version. A mechanism round declares beforehand: either it
  measures everything, or the round's estimand is only the worst window
  (not comparable to the pooled one).
- v17 replay at the thresholds (local test): it would abort at the 50%
  checkpoint and, if it reached eval, at seq 3/8 of the worst window. A
  true +6% or +4.9% candidate **never** aborts at the checkpoints (test).

## 2. Cache between runs (hash invalidation, fail-closed)

`cache_key`/`cache_usable`/`CACHE_REQUIRED_FIELDS` in `triage.py`:
key = SHA-256 of the canonical JSON of type+full config. Shielding
common to **all** cache types: `code_config_sha256`,
`inputs_sha256`, `environment` and `dtype` are always required
(on top of each type's specific fields). Any of them absent or
empty ⇒ fail-closed (`cache_usable` false and `cache_key` raises
`ValueError`, without generating a reusable key); changing any of them
changes the key. An unknown cache type is also fail-closed.

| Cache | Reuses when | Does not save |
|---|---|---|
| Baseline PPL (per window/seq/token worst window) | same model/revision/shards/windows/tokenizer/dtype/PPL code/GPU — **independent of the codec**, valid across v15–v18+ | download/load (model must reside for calibration+encode) |
| Calibration moments | same domains/seqs/offsets/model/capture code | — |
| Eval/calibration tokens | same dataset/tokenizer/windows | little time; gains determinism |
| Hash/revision manifest | always as a reference | checking the downloaded shard continues (integrity) |
| **Encoded tensor + per-tensor canary** | same tensor/codec/bits/moments/encode code | 1st run; requires storing ~8.4GB between Kaggle sessions (dataset) or reusing within the session |

The last one is the lever of Lucas's plan B (raise bits only on the
sensitive ones, 3.1–3.3×): encodes each tensor 1× per bit variant,
composes allocations without re-encoding what did not change, triages
each composition only on the worst window, confirms the winner in full.

## 3. Early stopping inside encode/evaluation

Encode: checkpoints §1 + aggregate canary §1b (cuts without eval).
Evaluation: worst window first + accumulated seq-by-seq budget §2
of stage 2. Honesty: intra-window only helps an extreme candidate
(v17 type: cuts at seq 3/8); a +9% candidate only cuts ~seq 6/8 — the
real savings of stage 2 is skipping the other 3 windows.

## 4. Partial encode / cheap sensitivity sweep

1. **Proxy without PPL first**: layer×projection ranking by the
   moment-weighted canary error (already computed in encode; cache it).
   ~Zero marginal cost. Only confirm the top of the ranking in PPL.
2. **One-group-at-a-time** (SWEEP_GROUPS already exists in the script):
   only the worst window, 4 seqs, groups from the top of the proxy —
   not all 5 every time.
3. **Bit-allocation sweep** via cached encoded tensor (§2):
   each composition = decode/apply + worst window, without re-encode.
4. Do not use: encoding only sensitive layers and extrapolating PPL as
   if it were the whole model (interaction disappears); it serves for
   ranking, not for a verdict.

## 5. Estimated savings per lever (estimate, `estimate.py`)

Labeled assumptions: rest of the run (non-encode) split into
encoded eval 15%, baseline 15%, calibration 10%, fixed 60%;
a checkpoint costs 60s. Low/medium/high scenarios = run 4000/6000/8100s.

| Lever | Low | Medium | High |
|---|---|---|---|
| A worst window first (fails, skips 3 windows) | 191s | 225s | 292s |
| A2 + intra-window stopping (v17-type candidate) | 231s | 272s | 353s |
| B baseline+calibration cache | 425s | 500s | 650s |
| C abort checkpoint 50% (total with A2+B) | **1746s (44%)** | **2712s (45%)** | **3693s (46%)** |
| D reuse 70% of tensors in the sweep (post-1st run) | 1610s | 2800s | 3850s |
| Candidate near the gate (nothing aborts) | run −8% | −6% | −7% |

Reading: a clearly-out candidate (the whole 14B trajectory so far)
drops ~45% (≈6000→3300s in the medium); a candidate near the gate pays
no toll — cache offsets the checkpoints. If the split of the rest is
wrong, A/B change, C/D (encode) dominate and are robust.

## 6. False-positive / false-negative risks

- **Gate FP: zero by design** — triage never approves; passing triage
  only buys a complete measurement.
- **FN (aborting one that would pass)**: (i) partial projection assumes
  excess ~additive in sensitivity-weighted log; strong subadditive
  interaction would break it — a 1.5–2× margin over the gate protects
  whoever is close (+5–7.5% projected continues); (ii) intra-window
  assumes the rest ≥ −0.005 NLL/token — very negative future excess is
  implausible but not impossible; (iii) canary is a weighted-error
  proxy, not PPL.
- **Selection bias**: choosing a variant by the worst window and then
  gating on the same window optimizes for it (optimistic estimate on
  it). Mitigation: triage decides *continue/abort*, fine selection
  among close variants only with 4 windows; record the number of
  variants triaged on the same window.
- **Poisoned cache**: a field that affects the result outside the key =
  silently wrong baseline/moment. Mitigation: fail-closed required
  list (incl. `code_config_sha256`/`inputs_sha256`/
  `environment`/`dtype` in all types) + store the code hash
  (not just the version) + 1 cache-vs-no-cache check run before
  trusting it.
- **Checkpoint changes the object**: applying the partial and continuing
  to encode requires guaranteeing that encoding the rest reads the
  original tensor (not the applied one) — mandatory regression test in
  the integration.

## Files
- `tools/test-speed/triage.py` — thresholds, decisions, cache keys
  (pure, without torch)
- `tools/test-speed/test_triage.py` — 7 tests, incl. v17 replay,
  near-the-gate and cache shielding in all types (passing)
- `tools/test-speed/estimate.py` — reproducible estimated-savings table
- `docs/test-speed-protocolo.md` — this design

Not done (out of scope/local): integrate into the Kaggle script (v18
running), measure real eval/calibration times to replace assumption
with measurement — do it in the next run recording `seconds` per stage
(the script already records per window; per pipeline stage is missing).

## 7. Gemini A/B/C funnel (19/12, approved by Lucas)

`tools/test-speed/funnel.py` + `test_funnel.py` (12 tests):
- **A (seconds, 1 layer)**: `dense_bytes_materialized==0`,
  bpw ≤4.50, alignment multiple of 64B, rel_RMSE ≤0.15.
  Broken layout/kernel dies before encode/eval. Kernel≠PPL separation:
  A validates layout, never quality.
- **B (PPL triage)**: 15–20% of the windows incl. the historical worst;
  aborts aggregate >+9% or worst >+22%. A sample without the worst
  window or a fraction out of range = protocol abort (fix the sample).
  Honesty: B alone would NOT kill v17 (+8.79/+18.14) —
  encode checkpoints (§1, stricter) remain in charge;
  B is a safety net for an extreme candidate.
- **C**: complete evaluation, the only stage that approves a gate.
- New fail-closed cache types: `fp16_nll_per_window` and
  `calib_stats` with `activation_kind` raw≠propagated (Qronos
  requires propagated X̃; pure X is never reused).
- `timing_report` (t_load/calib/quant/pack_io/eval/bench, absent stage
  = missing, never silent zero) + `funnel_audit`
  (rejection per stage, false-negative in periodic audit).
- Fast proxy before the full 14B and layer-by-layer checkpoint
  remain design (§4), not implemented in this slice.
