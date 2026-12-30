# HPSI scale-free validation (CPU, zero cost)
Verdict: PASS_SCALE_FREE. Gates pre-registered at the top of validacao.py.
- G1 virtual model 1TB logical/65.536 blocks, budget 256MiB: resident peak 16 blocks, concurrent dedup 1 fetch/64 threads, corruption 1000/1000 rejected, oversize fail-closed, crash-recovery manifest preserved.
- G2 MoE 128 experts cache16 200k events: zipf LRU .552 LFU .678 Belady .735; bursty LRU .766 LFU .326 Belady .900; localized LRU .875 Belady .902; adversarial LRU/LFU 0.000 Belady .937 (online policy collapses, needs adaptive).
- G3 speculative vocab32 60k/scenario: empirical TV .007-.008 (<.02), high acceptance .849 low .342 identical 1.0; greedy parity 10000/10000.
- G4 labeled reuse 29/12: context -83,8% recall 100% (small model), RTT50 17,57 vs 13,35 tok/s (real hardware), combined E2E -62% (projection/modeled).
Origin of each number in evidence_manifest.json: sintetico|modelo_pequeno|hardware_real|projecao.
Does NOT prove: real 70B+ performance, compression quality at scale, universal compatibility, large E2E throughput, representativeness of real MoE traces.
## Gemini round 1 (hardened gates)
- Fail-closed manifest: 4/4 invalid rejected (schema/missing origin/invented origin/empty nao_prova).
- Physical RSS budget 64MiB: delta ~47MiB (≤ budget+25%), SIGKILL during write: intact manifest, version preserved.
- MoE weighted byte cost, adaptive shadow selector (LRU/LFU/ARC/admission, window 2000, physical transition paid): zipf +5,2%, bursty +23,8%, adversarial +88,0% vs best LRU/LFU; uniform -0,4% and localized -0,5% (no gain, declared). Belady is only a reference.
- Speculative small vocab: statistical correction only (60k/scenario), no throughput extrapolation.
## GPT round 1 (cuts, no universal simulator)
- Independent oracle: 10k ops, implementation hits=reference=339, identical resident set.
- 100 injected faults (40 corruption/30 oversize/30 missing source): 0 wrongly accepted.
- Physical IO 64MiB: write/read measured via /proc/self/io, SHA-256 integrity OK (MiB/s in the manifest, hardware_real).
- G2: 1M trace events in total, 10k streaming sequences equivalent to the reference.
- Manifest: evidence_class per number + extrapolation.allowed=false (top-level and per number), fail-closed validator.
