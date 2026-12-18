# Decision: opt-in incremental detokenizer (2026-12-18, local slice)

## Problem

The queued generation loop (night7) emits token ids; nothing in the
merged code or the nights 1–16 queue turns ids into streamed text.
Naive prefix re-decode is O(n^2) work, emits U+FFFD when byte-level
BPE pieces split a multi-byte UTF-8 character, and leaks the first
half of a stop string that spans tokens.

## Decision

Add `hpsi/qwen_detokenizer.py`: `IncrementalDetokenizer`, stdlib-only,
opt-in (`enabled=True` required), fail-closed (validation and UTF-8
decode happen before any state mutation). Caller supplies the
token-id -> piece-bytes mapping; no tokenizer files or weights are
read. Holdback is bounded: <= 3 pending UTF-8 bytes plus at most
`max(len(stop)) - 1` held characters. A completed stop string
truncates exactly and is never partially emitted; `flush()` emits an
uncompleted stop prefix and raises on a stream ending mid-character.
Nothing imports it yet; wiring into the generate loop is a separate
slice. No quality/latency/7B claim — evidence is synthetic only.
