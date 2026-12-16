# Pre-gate purpose evidence, round 21 (2026-12-15) — NOT a gate approval

Provenance verification no longer loads a hostile envelope into RAM;
no format or codec change, no criterion invented.
Base HEAD before this round: `2078a0b87252dd20a155330eed4229991715ba44`.

## Fixed (real defect, reproduced before the fix)

- `verify_container_reader` called `read_tensor` on the
  `hpsi.provenance.envelope` tensor before any signature check.
  A legitimate envelope is a fixed-size manifest (tensor root
  digest, no per-tensor entries) plus at most two signatures and
  producer claims — a few KiB — but the reader limits alone allow
  an 8 GiB tensor, so a hostile artifact could force verification
  to materialise gigabytes (reproduced with a 4 MiB garbage
  envelope: fully read into memory, then rejected as non-JSON).
- Signing had the mirror gap: unbounded producer claims could mint
  an envelope of any size.
- Fix: `MAX_ENVELOPE_BYTES` (1 MiB, far above any legitimate
  envelope; same class as the CLI key-file and inspect `--json`
  caps). Verification refuses by descriptor `logical_bytes` before
  reading the payload; signing refuses claims that alone bust the
  cap before hashing/crypto and re-checks the exact encoded
  envelope, so it cannot produce an envelope verification refuses.
  Envelope bytes for ordinary claims are unchanged.

## Tests

New `ProvenanceEnvelopeCapTests` in
`tests/test_file_io_hardening.py` (oversized envelope refused with
`read_tensor` rigged to fail if called, envelope exactly at the cap
still reaches JSON parse as boundary control, oversized claims
refused before crypto). Directed run (pre-gate evidence + directory
CRC + identity uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance): 131 tests OK, 6 skipped (ML-DSA
absent in this environment). Wider run (malformed + security audit
+ block access): 64 OK.

## Limitations pinned (not waived)

The cap is a fixed policy bound, not a format rule: an envelope
signed elsewhere with >1 MiB of claims (never producible by this
signer now) is refused at verification. `verify_container_file`
still CRC-streams every block first (bounded memory, unbounded
time on a huge file within reader limits). `sign_container_file`
still materialises all tensors in RAM. Synthetic fixtures; CRC-32
integrity, not cryptographic authenticity; raw codec only, so no
compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
