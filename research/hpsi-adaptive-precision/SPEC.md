# HPSI Adaptive Precision — specification (maintainer proposal adopted, 25/12/2026)
Incremental evolution, without rewriting: sensitivity analyzer →
Precision Controller (error+bytes budget) → runtime over compressed data
→ PPL/integrity/memory/speed verifier. Storage ≠ execution:
codes+persistent precision metadata+scales; fp16/bf16 buffer/accumulator.
Preserved principles: compressed access, own runtime, verifiability,
efficiency (not solving it by turning into BF16).
Precision corrections to the text: (1) the 3,50× gate is total COMPRESSION; speed
is measured separately (prefill/decode), not presumed from compression. (2) BF16 only
for norms/biases/small patches — a large BF16/INT8 region blows the budget
(embed6+lm8 already consumes the margin: 3,5017× without protecting down). Real ladder:
int4 g128→int4 g64→int5→int6→int8, only where MEASURED sensitivity justifies it.
(3) The controller only protects, never downgrades: gate/up int4 floor always (strong).
Profiles: Compact=S0 pure method 3,7621×; Balanced=controller target 3,55×;
Accuracy=controller target 3,50× (not a candidate if <3,55× design).
5 stages and kill criteria in experimentos.py; Kaggle screening ≤600min of the 30h,
slice→subset→full only by touching, one account, no charge.
