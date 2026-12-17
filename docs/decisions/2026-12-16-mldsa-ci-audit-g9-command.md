# ML-DSA skips: exact fix, workflow blocker + audit-g9 command (2026-12-16)

Stacked on PR #131. No GO, no G9 approval, FINAL_GO BLOCKED.

## 17 ML-DSA skips: cause, fix, blocker
CI installs only numpy; 17 provenance tests (ProvenanceTests 10 +
PipelineProvenanceTests 1 + CliProvenanceTests 6) skipUnless
cryptography with ML-DSA. pyproject already pins extra
provenance = ["cryptography>=51,<52"] (51.0.1, ML-DSA-44/65/87).
Exact fix, one line in BOTH .github/workflows/tests.yml and its
mirror docs/ci/tests.yml:
  pip install "numpy>=1.26,<3" "cryptography>=51,<52"
Attempted here: GitHub App PUT on .github/workflows/tests.yml
returned 403 (no workflows permission). Changing only the mirror
broke CI (runs 49893946849, 49894008863) because a test enforces
mirror equality, so the mirror change was reverted in this PR.
Lucas/GPT: apply the one line to both files via web. Expected
skips 17 -> 0; R-MLDSA-SKIPS closes only when CI shows 0 ML-DSA
skips. No test weakened, no skip removed by hand. Alternative:
formal skip acceptance by Lucas recorded in the event log.

## Fixture (re-verified this round, before any campaign)
EleutherAI/pythia-70m-deduped @ e93a9faa9c77e5d09219f6c868bfc7a1bd65593c
outside Git ~/workspace/.hpsi-fixture/: model.safetensors 166029852 B
SHA256 3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd
= pin exact; tokenizer.json 2113710 B SHA256
c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624.
Deterministic package: docs/gates/audit-g9-package.json (PR #131,
CI green 3/3).

## audit-g9 single reproducible command (after PRESENT-LOCAL flip + Lucas execution go-ahead)
```bash
cd <clone .hpsi at candidate SHA> && \
MODEL=~/workspace/.hpsi-fixture/model.safetensors TOKENIZER=~/workspace/.hpsi-fixture/tokenizer.json && \
echo "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd  $MODEL" | sha256sum -c - && \
echo "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624  $TOKENIZER" | sha256sum -c - && \
python3 tools/fixture_readiness.py --model-file "$MODEL" && \
python3 benchmarks/alloc84_86.py --cycle 86 --model-file "$MODEL" --tokenizer-file "$TOKENIZER" && \
sha256sum "$CONTAINER" && \
python3 benchmarks/g0_gate.py --model-file "$MODEL" --container "$CONTAINER" --t17-passed && \
python3 tools/hpsi_final_readiness.py
```
$CONTAINER = .hpsi container written by cycle 86; its SHA256 is the
audited artifact checksum. Any exit != 0 stops the campaign.
Pre-registered tolerances (do not move after run): compression
>=3.50x incl. provenance; T17 slice/pooled <=5%, spread <=3pp;
T15 max rel err <1e-4, dense bytes 0; T18 native faster INT4/FP16.
No KL metric exists in current code; any KL threshold must be
pre-registered before the campaign. PASS != G9 != FINAL_GO.

## Blockers / Lucas decisions
Campaign not executed: local cloned code failed workspace
execution-risk check (needs Lucas go-ahead, ~20-30min) and
PRESENT-LOCAL flip must land with g9_gate/g9_evidence verifier
updates. Lucas decides: workflow line, execution, G9, FINAL_GO.
Nothing here declares GO.
