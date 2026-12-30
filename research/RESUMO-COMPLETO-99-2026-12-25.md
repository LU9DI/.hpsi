# Complete summary at 99% — 25/12/2026 23:14 America/Sao_Paulo

Rule applied: upon reaching 99%, stop work and deliver a complete summary of everything, including Filtra.AI, with the exact Kaggle location and Google account in use, placed on GitHub.

## Exact accounts and locations

- Kaggle in use: account `lu9di10`, exact notebook https://www.kaggle.com/code/lu9di10/hpsi-kaggle-v5
- Kaggle quota `lu9di10`: verified 25/12 21:41 BRT at 30h available out of 30h, preserved; no GPU started in the stuck 21:05 run.
- Old Kaggle: https://www.kaggle.com/code/lu9di10/notebook51ad717c76
- Kaggle `dinodino10`: quota 00:00/30h full, but without phone verification; do not use, do not reuse a number, do not circumvent verification. Draft: https://www.kaggle.com/code/dinodino10/notebook3530b3fde0/edit
- Main Google account in use (Colab/Kaggle): `bostavacabosta@gmail.com`
- Reserve Google account: `projetosaas1@gmail.com` — use only one at a time; reserve only if the main one fails or by express order.
- Main Colab: GPU quota exhausted, verified 25/12 21:15 BRT, no subscription/units.
- Reserve Colab `projetosaas1@gmail.com`: free plan, 0 units, verified 21:21 BRT.
- ModelScope: account `lucasbessa99`, GPU Failed due to volume, quota 26h40 intact, CPU Stopped.
- GitHub: `LU9DI`; HPSI PR #195 https://github.com/LU9DI/.hpsi/pull/195 ; Aurix PR #219 https://github.com/LU9DI/AURIX/pull/219 — open, no merge without green checks.

## HPSI

- Frozen gate: total compression ≥3,50× and ΔPPL ≤+5% per window and pooled. Speed is measured separately, with a TTFT/prefill/decode/latency/memory/energy per token panel.
- Qwen2.5-7B previously approved: 3,878×, pooled PPL +1,04%.
- Qwen2.5-14B current method FAILED in a full Colab run 25/12 19:38 BRT: pooled ΔPPL +33,55% (windows +71,61/+62,37/+5,42/+8,30%), total compression 2,9147×. Do not repeat this method.
- Adopted direction: HPSI Adaptive Precision / global error budget, six mechanisms one at a time (diagnosis, calibration/group, adaptive precision, residual correction, autotuning, hierarchical cache/format), universal vision 14B→32B→70B→MoE→another family, roadmap P0–P10, represent≠load≠execute, no mechanism in the core without measured gain on Qwen 14B.
- Local packages/PR #195: adaptive-precision, seis-mecanismos, visao-universal, ataque-fracos, bits-mistos, tokens-velocidade. Synthetic PASS are not a gate. Balanced closes 3,55× on paper; residual and cache not yet proven.
- Next real step: P0 diagnosis by layer/projection in optimized Kaggle triage (slice→subset→full only when touching the gate, ceiling 600 min of the 30h), parity/protocol first, controller only allocates with measured sensitivity.
- Pending: revoke Modal tokens pasted in chat, change Google password pasted in chat, confirm modelscope.ai OAuth from 22/12.

## Aurix

- Formal gate remains FAIL, held-out 600 locked, 144/180 target not legitimately reached. Multiagent/AVIA/Forensic blocked.
- Public English corpus: 9.037.155 unique, BM25 Recall@10 451/700 (64,4%); combined short layer 12.968.217, coverage 74,7%→95,6%, rerank 472/700; attack on the weak PASS in the public round 526/700 (75,1%), HotpotQA 278/300, DBpedia 144/200, Arguana 104/200. This is not the formal gate in Portuguese.
- Structural decision: do not rewrite; minimal correction driven by blockers — R99/R101 provenance (VERIFIED/MISSING/MISMATCH, evidence_manifest/v1 byte for byte, do not reconstruct missing), PT validation in a new sealed batch without touching held-out 600, real sandbox with demonstrated isolation, only then integrated formal gate.
- PR #219 open with corpus/shorts/attack on the weak.
- Next: R99/R101 inventory, default rerank/gating, distilled student with training qrels, Wikipedia EN when the download closes/verifies, consented human questions/LGPD and sealed qrels.

## Zion

- Canary 0/72h NO-GO, credit 0h. Deaths at 4h55 due to the end of the GitHub Actions window with state only in memory; checkpoint/ledger correction tested 26/26 without turning it back on.
- Estimated exposure 1,13–1,36% above the 1% ceiling; real assumptions not measured.
- AWS closed/post-closure, US$100 stuck until 23/06/2027, US$0 due. Do not create a second account.
- Next: CPU alternative without a card for the 4th domain, assumptions+worst case <1% and GO before 72h soak.

## AEGIS

- No real WAN proof, no WAN/95%/privacy/ZK claim. Validator ready for 3 hops×30/30.
- Blockers: Android Termux cryptography 48.0.1 < ≥50, Render without UDP, TURN key not registered, disputed Render topology.
- Next: proof on 3 distinct real networks, TURN directly into the vault, decide whether to relax delay.

## Filtra.AI (summary, scope of the other tab)

- Production reported healthy; official Dot WhatsApp live, engine levels 0–4, plans without Ultra+, PayPal+Pix, Stripe off by order.
- Core function: rating 1–3 sees a Google button with a neutral notice offering optional WhatsApp help; rating 4–5 goes straight to Google Reviews.
- Meta app not yet published and company not verified: a real customer cannot connect yet.
- SEO: Index removed from GSC and from code PR #367 (410 on /indice/*), still need to republish Workers, purge /indice/* cache and resend clean sitemap-index.xml. PR #366 cache also awaiting Worker republication.
- GSC 17–23/12: 0 clicks/70 impressions/position 23,3; indexing 20/12: 36.116 indexed, 126.348 not indexed. Title test to measure 15/01/2027.
- Real backup pending: external database provider not identified, allowlist it; no validated backup yet.
- Alibaba AI Catalyst applied 24/12, pre-revenue with no paying customer, response 4–5 business days, realistic range US$1.000, no protocol number.
- Associated Facebook account blocked 23/12, unblocking pending. Render filtra-ia-api incident resolved (Free hibernation); filtra-indice recovery not confirmed.
- Commercial email: founder@filtraai.com; ChatGPT agent https://chatgpt.com/b/filtra-ai

## Tax, lot, PC, clouds

- Tax: hardening/MEI/Postgres/IRPF merged, Render off, name/domain/brand not closed; activation awaiting a decision.
- Lot Villa Verde Goiânia Quadra 10M Lote 15: still in Maria's name in the Provenda registry, paid off without a deed, needs assignment of rights; draft for Gabriel ready and not sent; Maria's full name, year of sale and buyer are missing.
- PC: moving C→D pending read-only inventory; SSH did not connect.
- Startup clouds: Microsoft US$200 Azure to redeem but account stuck at payment; GCP stuck verification/hold rejected; Cloudflare started with no confirmed submission; no large hold or surprise charge.

## State when stopping

- Work stopped at 99% by order. Aurix and HPSI were the active lines in parallel; Zion/AEGIS stopped awaiting a route/window.
- No new gate approved tonight. Real advances: Aurix public corpus 526/700 in the public round; HPSI failure diagnosis closed and adaptive architecture specified, without burning Kaggle quota.
