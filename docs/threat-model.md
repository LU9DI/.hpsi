# HPSI threat model (alpha / research preview)

Scope: the `.hpsi` container reader/writer, CLI, codec kernels, the
experimental pipeline in this repository, and the experimental
`dnm_remote` TCP transport (`hpsi/memory/dnm_remote.py`:
`RemoteForwardServer` / `RemoteForwardClient`, DNM remote
full-forward + exact speculative verification). This is a launch
checklist document, not a security audit; no audit has been performed.

## Assets and trust boundaries

- **Model files are untrusted input** (constitution §6). A `.hpsi`
  container from any source must not cause out-of-bounds reads,
  unbounded allocation, silent data corruption, or code execution.
- **Integrity/provenance:** checksums (CRC-32 per block, header CRC)
  detect corruption; they are not authenticity. Provenance signatures
  (opt-in, hybrid Ed25519 + ML-DSA, `hpsi/provenance.py`) are verified
  only when a policy with pinned trusted keys is supplied; absence of
  a policy means the envelope is *not* verified and must not be
  presented as trusted.
- **Benchmark integrity:** results are only as trustworthy as their
  recorded artifacts. Selection on calibration text and verdicts on
  fresh slices, honest byte accounting including overhead, and
  publishing negative verdicts are part of the measurement protocol,
  not optional reporting choices.

## Threats and current mitigations

| Threat | Mitigation in tree | Residual risk |
|---|---|---|
| Malformed container (bad offsets/lengths, overlaps, trailing bytes) | Bounds-checked parsing, checked arithmetic, allocation caps, deterministic errors (`docs/hpsi_format.md` invariants), CLI fuzz tests, exhaustive single-byte mutation corpus (`tests/test_reader_mutation_fuzz.py`: every offset, truncation and trailing append either rejected at open or fails `verify()`, never silently corrupt) plus CRC-recomputed semantic mutations (`tests/test_reader_crc_recomputed_mutations.py`: header/tensor/block fields re-sealed with correct CRCs still rejected by semantic validation at open) and deterministic multi-byte mutations (`tests/test_reader_multibyte_mutation_fuzz.py`: seeded 2-16 byte mutations, range overwrites, paired header fields re-sealed -- never silently corrupt) and out-of-contract handle reads (`tests/test_reader_hostile_handle.py`: read(n) returning >n or non-bytes rejected deterministically at open/payload/verify instead of hanging or unbounded allocation) and out-of-contract seek/tell (`tests/test_reader_hostile_seek_tell.py`: non-int tell, mislanding/no-op seek, raising seek/tell/read rejected deterministically (use-after-close keeps pinned ValueError), lying tell cannot hide trailing bytes, seek returning None still accepted) and post-open mutation (`tests/test_reader_post_open_mutation.py`: append/truncate after open and same-size header/directory swaps rejected by verify()'s length+directory-digest re-pin at the end of each CRC pass and read_block()'s single end re-pin before bytes return (mutation landing before/mid-read, incl. same-size directory swap, rejected too; one re-pin, not start+end, to halve the FR-008 header+directory read cost); lying tell cannot hide a post-open append (re-pin probes past pinned EOF) and non-zero alignment padding flipped after open rejected at read_block/verify; restoring original bytes verifies again; mutation landing during open itself (torn parse: append/truncate/header-directory flip after the length probe or after those bytes were read) rejected at open by end-of-parse length+directory-digest re-pin, padding still verify-only; zero-length range/empty-tensor reads re-pin too instead of returning b"" after append/close; payload flipped after its block passed CRC during verify()'s first pass rejected by a second CRC pass, flip during the second pass itself remains an inherent TOCTOU window) | Parser bugs remain possible; in-tree corpus is not an external audit/fuzz campaign, none recorded |
| Unknown version/flags/codec silently misread | Rejected (`UnsupportedVersionError`), never guessed (constitution §7) | Future minor-version additions need the same discipline |
| Corrupted payload reaching kernels | Block checksum verification before payload use; `hpsi verify` | CRC-32 is corruption detection, not tamper resistance |
| Forged/tampered artifact presented as genuine | Opt-in provenance verification, fail-closed when policy set; overhead counted in compression | Default path does not verify; key management is the operator's problem |
| Resource exhaustion via crafted shapes | Shape/product checks, kernel limits (`KernelLimits`), input validation on token ids; extreme declared counts/sizes/offsets (field maxima, CRCs re-sealed) pinned as rejected before proportional allocation (`tests/test_reader_resource_bounds.py`, peak < 1 MiB); `inspect --json` enforces its byte cap while streaming, without materialising metadata/JSON first (`tests/test_cli_inspect_json_bounded.py`); experimental-pipeline manifest capped at 16 MiB by descriptor size before materialising/JSON-parsing it (same cap enforced on write) and v4 aux freq tables refused by exact descriptor size before reading (`tests/test_pipeline_manifest_bounded.py`) | Whole-model encode/inference memory on real artifacts not yet bounded by measurement (G0/T18) |
| Overclaimed results (compression/quality/speed) | Measured-never-claimed discipline, pre-registered thresholds, negative results recorded, G0 explicitly not approved | Social/process risk; mitigated by review, not code |
| Supply chain (dependencies) | Core is stdlib-only; NumPy only for codec/benchmarks (`numpy>=1.26,<3`); `cryptography` only for opt-in provenance; declared-dependency SBOM in tree (`sbom.cdx.json`, CycloneDX, regenerated/pinned by `tools/sbom.py` + `tests/test_sbom.py`) | SBOM records declared ranges only — no resolved lockfile, pinned versions or hashes yet; CI runs the unittest suite on push/PR |

## `dnm_remote` transport (experimental, single-operator)

`RemoteForwardServer` serves one resident target model over TCP with
length-prefixed JSON frames (4-byte big-endian length, 64 MiB frame
cap enforced on send and receive). It is a single-operator research
transport, not multi-user serving.

- **Trust boundary / what crosses the wire:** the client sends token
  ids (full prefix + draft tokens), the burst seed, the protocol
  string and `model_id` in the `hello` handshake, and — when
  configured — the shared `auth_token`. The server replies with
  accept/correction token ids (`verify`) or full logit rows
  (`forward`). Whoever operates the server sees the token context;
  token ids are not redactable. Local secret redaction
  (`redact_payload`, on by default in the client) only scrubs
  credential-shaped strings/keys in payloads before sending
  (including cookie/auth/jwt/session/bearer/dsn/connection_string
  keys and any `*_key` key); it does not
  make the context private from the server operator. Zero retention
  (forward-and-discard, no logging of tokens in this module) is a
  code behaviour, not an attestation about a given deployment.
- **TLS/auth fail-closed off loopback:** binding or connecting to a
  non-loopback host without both a TLS context and an `auth_token`
  is refused at construction, on server and client. TLS contexts
  require TLS >= 1.2 (`make_server_tls_context` /
  `make_client_tls_context`); the client verifies certificates by
  default, and `check_hostname=False` is an explicit opt-out the
  operator owns. The auth token is compared with
  `hmac.compare_digest` in `hello`, and `verify`/`forward` before a
  successful authenticated `hello` are refused. Residual risks: the
  token is a single shared secret (no per-user identity, expiry,
  replay protection or rate limiting), and on loopback plaintext
  without auth remains allowed — any local process can then talk to
  the server, so loopback is a trust decision, not a sandbox.
- **Handshake is not authenticity:** protocol + `model_id` matching
  refuses mismatched peers fail-closed, but neither proves the
  server is who it claims to be; that rests on TLS certificate
  verification and the auth token.
- **Fail-closed numerics:** `gumbel_sample` (and `acceptance_alpha`,
  `verify_burst`, and the server `forward` reply) reject NaN/+inf/
  -inf logits with an error instead of sampling from a poisoned
  distribution; a server error never becomes a token.
- **Connection lifecycle / DoS residual:** the server is
  thread-per-connection with no connection cap, no per-connection
  read timeout and no rate limiting — a hostile or stuck client can
  hold threads and memory (bounded per frame by the 64 MiB cap).
  Do not expose it beyond a trusted network/operator boundary.
  `RemoteForwardServer.stop()` tracks every active client
  connection and handler thread, closes the listener, shuts down
  and closes each tracked connection (waking handlers blocked in
  `recv`), and joins the threads with a bounded wait; it is
  idempotent. A handler stuck inside the injected `forward`
  callable cannot be interrupted by `stop()`.
- Regression coverage: `tests/test_b5_b8_review_blocks.py` (NaN/inf
  refusal, `stop()` closing idle and partial-frame connections) and
  `tests/test_dnm_remote.py` (auth refusal, non-loopback refusal,
  TLS roundtrip, plaintext-against-TLS failure).

## Out of scope (today)

Multi-user serving, MoE routing, GPU kernels, and the Aurix
integration are not implemented; their threat models do not exist
yet and must be written before those surfaces ship. The `dnm_remote`
transport above is experimental and single-operator only. Metadata
privacy / post-quantum transport are project goals, not current
properties of this code.

## Disclosure

See `SECURITY.md`.
