# Feature 007 — Integrity records and representation descriptor (PROPOSED)

Status: **Proposed, not implemented.** Drafted 2026-12-11 from the
security audit findings M-02/M-04 so the format decision is recorded in
Spec Kit form. Nothing in this document changes the v0.1 format, the
reader, or the writer. Implementation starts only after Lucas decides
the open questions below; CRC-32 must not be quietly re-labelled as
authentication in the meantime.

## Why this feature, and why now

Two verified gaps in the current v0.1 container (audit 2026-12-11):

1. **Integrity is corruption detection only (M-02).** The header and
   each payload carry CRC-32, but the tensor/block directory contents
   have no checksum at all, and CRC-32 is recomputable by anyone who
   edits the file. Swapping two blocks' `payload_offset`+CRC entries in
   the directory passes `verify()` and silently changes which bytes a
   tensor reads. There is no cryptographic hash, signature, manifest or
   provenance record, although README §3/§7 and the owner direction
   (integrity/provenance) point that way.
2. **Codec semantics are not bound to the artifact (M-04).** The format
   knows only codec `raw`; codes/codebooks/scales are raw tensors with
   generic names and their parameters (dim, K, bits, group, stages,
   expected dtypes/shapes) live in benchmark code, which reshapes on
   reload to the shape it already had in memory. A swapped codebook of
   the same shape, or parameters that differ from the reader's
   expectation, produce silently wrong output. README §2.5/§3.1 require
   codec + parameters + version recorded in the file.

Both gaps are contained while artifacts are synthetic and self-produced.
They become load-bearing at the first loader of an external artifact, so
the decision should be made before that loader exists, not after.

## User story

As an HPSI developer loading an artifact I did not produce, I can verify
that its directories and payloads are exactly what the producer wrote
(cryptographic integrity, optionally authenticated), and I can read from
the file itself which representation each tensor uses with which
parameters, validated against the actual tensors — so a tampered or
mismatched artifact fails deterministically instead of computing wrong
answers.

## Scope (draft, pending decisions)

In scope, once approved:

1. An integrity record section: cryptographic hash (algorithm to
   decide, e.g. SHA-256) covering at minimum both directories and each
   payload, with the algorithm identified in the file; verification at
   open (directories) and per block read/`verify()` (payloads),
   preserving the Feature 001 rule that opening never reads payloads.
2. A representation descriptor per encoded tensor: codec id + version,
   dim, K, bits/group/stages as applicable, component tensor references
   (codes/codebook/scales) with expected shape/dtype, accumulation
   precision — validated by the reader/loader against the directory
   before any kernel runs (constitution principles 4 and 6).
3. Versioning and migration: explicit major/minor decision, writer
   emission rules, and what a v0.1 reader does with a new artifact
   (must reject mandatory features, never guess — principle 7).
4. Tests: tamper matrix (directory swap, payload swap, descriptor
   mismatch, hash mismatch), round-trip, fuzz, and a loader test that
   reconstructs a representation solely from file contents.

Out of scope: signature/key management design beyond recording whether
authentication is required (separate decision), model conversion,
real-tensor claims, the D-15 fixture (G0 untouched, see Blockers), any
change to kernel mathematics.

## Decisions required from Lucas before implementation

- D1. Threat model: is CRC-32 acceptable until external artifacts
  exist, or is cryptographic integrity required now?
- D2. Hash coverage and algorithm; is a signature/provenance record
  (producer, source model, converter version) required, and who signs?
- D3. Descriptor encoding: new directory section vs. tensor metadata
  extension; which codec ids get registered first (codebook VQ,
  additive, scaled, INT baselines)?
- D4. Version bump: minor with mandatory flag, or major? Migration for
  existing benchmark artifacts (regenerate vs. dual-read)?
- D5. Relation to the Rust lineage branches (not in this clone), which
  reportedly explored manifest/digest designs: port, supersede, or
  keep the Python main as the measured reference?

## Draft functional requirements (to refine after D1–D5)

- FR-001: Every directory byte and payload byte of a new-format file is
  covered by a named cryptographic hash recorded in the file.
- FR-002: Opening validates directory integrity before trusting any
  descriptor; block reads validate payload integrity before returning
  bytes; failures are deterministic typed errors.
- FR-003: Each encoded tensor's representation descriptor declares
  codec, version and all parameters needed to interpret its component
  tensors; the loader rejects shape/dtype/parameter mismatches.
- FR-004: A representation can be reconstructed and executed from the
  file alone, with no out-of-band shape/parameter knowledge.
- FR-005: Unknown mandatory integrity/descriptor features are rejected
  with `UnsupportedVersionError`; nothing is guessed or skipped.

## Blockers recorded 2026-12-11 (not part of this feature)

- **Canonical fixture D-15 G0:** the external 166,029,852-byte fixture
  is not in this repository and no synthetic substitute is allowed.
  Update (Feature 024, 2026-12-11): its origin was found in the
  repo's historical branches (D-15BE): Pythia-70m-deduped pinned
  revision, SHA-256 `3da38833...`; download verified by size+hash
  and a real-tensor evaluation recorded in
  `specs/024-real-tensor-canonical-fixture/converge.md`. D-15 G0
  itself remains not approved (G0-09 not executed).
- **CI / Workflows permission (audit M-01):** `.github/` does not exist
  in the repo, so there is no CI gate; `specs/001-hpsi-container/
  tasks.md` T014 was marked done and is corrected to open/blocked in
  the same change that adds this proposal. Creating a workflow waits
  for Lucas's Workflows-permission decision; until then "tests green"
  means a local run, recorded with its exact command and result.
