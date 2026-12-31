# Exact prefix cache + difficulty router (CPU, stdlib)

Generic/public code, with no secret or private recipe. No GPU, no
external dependency (only the Python 3 standard library).

## What it is

1. **Exact hash-chained prefix cache** (`prefix_router/cache.py`)
   - Prompt split into fixed blocks of 512 characters (only full blocks
     are cacheable; the partial tail is never served from the cache).
   - Chained hash: `h_i = SHA-256(h_{i-1} || block_i)`, with `h_-1`
     derived from a namespace (e.g.: model id). A block is a hit only if
     **all** previous blocks are too, in the same order — it is an exact
     prefix, not approximate/semantic search.
   - On read, the stored block text is compared character by
     character with the requested block (a hit does not depend only on the hash).
   - **Invalidation on file change, per block**: with
     `insert_segments([...])`, each block depends only on the exact slices
     of the source files that compose it (`FileSliceDep`: path +
     character range + SHA-256 of the slice). Before serving
     any hit, the slices are re-verified on disk. Editing the end
     of a file keeps the intact prefix as a hit; the first block
     whose slice changed is evicted and stops the chain — zero stale hits,
     without losing an intact block. The legacy `file_deps` mode
     (`path -> SHA-256` of the whole file, attached to all
     blocks) remains available and invalidates everything on any edit.
     `invalidate_changed_files()` does the sweep proactively (with
     slices, it evicts only the blocks whose slice changed).
   - `lookup()` returns the stored opaque values for the hit blocks
     (`LookupResult.values`, in block order), not just the hit count.
   - Slice re-verification reads only up to the slice end (bounded
     incremental decode), never the whole file for a slice near the
     start of a large file.
   - Bounded capacity with deterministic LRU eviction by both entry
     count (`max_blocks`) and estimated resident bytes (`max_bytes`,
     default 64 MiB; block text + shallow value size + deps).

2. **Deterministic difficulty router** (`prefix_router/router.py`)
   - Same input ⇒ same route, always (no randomness, no model).
   - Score from auditable signals: size (approx. tokens), code
     fences, stack trace, mathematical symbols, complex-task
     verbs (PT/EN), number of questions/constraints, cited files.
   - Risk override (security/crypto/production/deploy/legal/
     medical/financial) **only with a command**: the risk term must
     be in the same clause as an action imperative (PT examples:
     "faça deploy em produção"), a polite request (PT example:
     "pode fazer deploy?") or a need (PT example: "preciso fazer deploy").
     An informational question about
     the topic (PT examples: "como funciona o deploy?", "resuma o documento de
     deploy") is worth +1 and does not go to the heavy model for that reason. Accent-insensitive
     matching (PT example: "faca deploy em producao" is also a command). Very
     large context ⇒ heavy model.
   - Output: `small_local` (trivial) or `heavy` (complex), with score and
     list of reasons.

Tokens are a **labeled approximation**: `chars/4`. It is not a real tokenizer;
it serves to compare relative reuse, not for billing.

## Benchmark pre-registration (written BEFORE running)

Registered on 2026-12-30, before the first run of `benchmark.py`.
This section will not be changed afterwards; results go in the final section.

**Real workspace files** (read-only; none is modified;
paths external to the repo, cited without backticks): the README, STRUCTURE and
DEPLOY of the filtraai-seo-fix project as base context, and the README of
custom-skills entering in the middle of the conversation.

**Pre-registered multi-turn sequence (10 turns)**: each turn's
prompt = generic system instruction + the 3 base files (with
path header) + accumulated history of simulated short questions/answers
+ new question. In turn 6, the custom-skills README
is added to the context (before the history), as happens when the
user attaches a new file in the middle of the conversation. Fixed questions, in
order, about the documents (summary, structure, deploy, risks, etc. —
literal list in `benchmark.py`, defined together with this pre-registration).

**Edit phase (invalidation)**: a temporary copy of a real file is
cached, then edited on disk. It measures (a) lookup of the old prompt
with file dependency — must give **zero stale hits**; (b) lookup of the
prompt rebuilt with the new content — the changed excerpt cannot
come from the old cache.

**Metrics**: per turn and in total — approx. prompt tokens
(`chars/4`), reused prefix tokens, token hit rate
(reused/total, **including the cold turn 1** — stricter criterion),
benchmark CPU time, router route distribution across the 10
questions.

**Gate (PASS/KILL)**:
- PASS if total token hit rate (turns 1–10) **≥ 50%** AND
  **zero stale hits** after the edit.
- Otherwise, KILL (report numbers as they come out, without adjusting the
  sequence or the gate after seeing the result).

**Honest limits**: this measures prefix reuse in text, not
real KV-cache savings in a model (there is no model here). The real gain
would depend on the model runtime accepting precomputed KV per block.
The router is a deterministic heuristic, not a trained classifier: it errs
on boundary cases; exposed reasons allow auditing each decision.

## How to run

From the repository root:

```sh
cd prefix-router
python3 -m unittest discover -s tests -v
python3 benchmark.py            # prints table + gate verdict
python3 benchmark.py --json     # same, in JSON
```

The benchmark uses the documents packaged in `benchmark_docs/` by default;
`--docs-dir` allows pointing to another copy with the same file
layout. No fixed external path is required.

## Results (first run, 2026-12-30)

Tests: **18/18 OK** (`python3 -m unittest discover -s tests`, 0,010 s;
pytest is not installed in the environment, unittest is the runner).

Benchmark (approx. tokens `chars/4`, labeled):

| turn | approx. tok | reused | hit | route |
|------:|----------:|-------------:|----:|------|
| 1 (cold) | 1444,5 | 0 | 0,0% | small_local |
| 2 | 1474,5 | 1408 | 95,5% | small_local |
| 3 | 1504,2 | 1408 | 93,6% | heavy |
| 4 | 1531,8 | 1408 | 91,9% | small_local |
| 5 | 1553,5 | 1408 | 90,6% | small_local |
| 6 (new file) | 2667,5 | 1408 | 52,8% | small_local |
| 7 | 2699,2 | 2560 | 94,8% | small_local |
| 8 | 2725,8 | 2688 | 98,6% | heavy |
| 9 | 2745,2 | 2688 | 97,9% | small_local |
| 10 | 2776,5 | 2688 | 96,8% | small_local |

- **Total: 17.664 / 21.123 approx. tok reused = 83,6%** (turns
  1–10, including the cold one); warm turns 2–10: 89,8%.
- **Stale hits after edit: 0 blocks.** Prompt rebuilt with the
  new content: 0 hit blocks (see limit below).
- Router: 8× `small_local`, 2× `heavy`. Benchmark CPU: ~0,015 s.
- **GATE: PASS** (83,6% ≥ 50% and zero stale hits).

Observed defects (not fixed post hoc so as not to alter the result):
1. Turns 3 and 8 went to `heavy` only because of the word "deploy" in an
   informational question — the risk override does not distinguish asking
   about deploy from ordering a deploy. Next step: require an imperative
   verb together with the risk term.
2. The file dependency is attached to all prompt blocks:
   editing the end of a file also invalidates previous unchanged
   blocks (safe, but conservative — rebuilt prompt gave
   0 hits instead of reusing the intact prefix). Next step:
   per-block dependency, only on the blocks that contain an excerpt of the file.

## Results (second run, 2026-12-30, after fixing the 2 defects)

Fixes: (1) risk override only with an imperative/command in the same
clause as the risk term; (2) per-block dependency via slices
(`insert_segments`). 10-turn sequence, questions, files and
gate thresholds **unchanged**; the prompt text is identical to the
first run. The edit phase now edits inside the last full
block (instead of appending at the end) to measure both halves of the
requirement: intact prefix remains a hit **and** zero stale blocks
(a block served from the first changed block onward; an intact-prefix hit
is not stale).

Tests: **34/34 OK** (18 original + 11 per-block dependency +
5 router risk/command), 0,012 s.

Benchmark (approx. tokens `chars/4`, labeled): same reuse numbers
as the first run — **17.664 / 21.123 approx. tok reused
= 83,6%** (turns 1–10, incl. cold); warm 2–10: 89,8%.

- Router: **10× `small_local`, 0× `heavy`** — turns 3 (PT example: "Como
  funciona o deploy…?") and 8 (PT example: "Qual documento fala de deploy?") now
  score 1 (informational mention), no longer `heavy`. Risk commands
  (PT examples: "faça deploy em produção", "revise a segurança", "pode fazer
  deploy?") remain `heavy` in the tests.
- Edit in block 2 of 3 (last full block): intact prefix
  **2 hit blocks** in the old prompt and **2 hit blocks** in the rebuilt
  prompt (before: 0); **stale hits: 0 blocks**.
- Benchmark CPU: ~0,005 s.
- **GATE: PASS** (83,6% ≥ 50% and zero stale hits), with the two
  defects from the first run fixed.

## v1.1 — self-contained benchmark and serverless template (2026-12-30)

The original runs above used files external to the repository
(cited without backticks in the pre-registration), which prevented running `benchmark.py`
without editing. In this version:

- The fixed paths were removed: the benchmark reads by default the
  documents packaged in `benchmark_docs/` (same layout of 3 base files
  + 1 file attached in turn 6) and accepts an optional `--docs-dir`.
- The benchmark runs unchanged from the root or from `prefix-router/`
  and keeps the same gate, the same 10-turn sequence and the same edit
  phase on a temporary copy.
- Current numbers with the packaged corpus (approx. tokens `chars/4`):
  **10.112 / 12.295 = 82,2%** reused in total (turns 1–10, incl.
  cold); warm turns 2–10: **89,1%**; edit in block 1 of 2 with
  **1 block** of intact prefix as a hit (old and rebuilt prompt) and
  **0 stale hits**; router **10/10 `small_local`**; **GATE: PASS**.
- The serverless template (`serverless/`, scale-to-zero, stdlib only,
  redaction before forwarding, no paid resources) was integrated into
  this branch; local tests: **6/6 OK** (`python3 -m unittest discover
  -s serverless/tests -v`).
