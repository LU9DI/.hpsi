"""Cycle 1: stability/sensitivity of the integrated pipeline (PR #100
config: QKV6 fp16 residual + scaled+calib5 rest, PPL +0.72%, 2.00x)
to distinct inputs. Grid: 2 calibrations x 3 evaluations, 512 tokens
each, every text distinct (SHA-256 of text and token ids recorded;
calibration != evaluation in every cell). One encode->container->load
per calibration; kernel inference per cell. Thresholds fixed BEFORE
running (committed before execution): PASSOU iff every cell PPL
degradation vs fp16 <=5% AND eval spread per calibration <=3pp AND
calibration sensitivity per evaluation <=2pp AND linears compression
>=1.9x AND dense=0. 70M only; PASS does not approve G0 / maturity.
Fixture outside Git, size+SHA verified by load_weights; no download.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, feature027 as F
from hpsi.experimental_pipeline import (
    encode_model, input_fingerprint, linear_names, load_encoded,
    stability_verdict, write_encoded)

MAX_DEGRADATION, MAX_EVAL_SPREAD = 0.05, 0.03
MAX_CAL_SENSITIVITY, MIN_COMPRESSION = 0.02, 1.9

CAL_B = ("A small bakery on the corner sells rye bread, plum jam and "
"strong coffee to commuters who queue before sunrise. The river "
"flooded the lower fields in March, so farmers moved their cattle "
"to higher ground and repaired the fences along the old road. "
"Interest rates shape how families borrow for houses, how firms "
"finance new machines, and how savers judge the risk of bonds. "
"Bees communicate the direction of flowers through a waggle dance, "
"and the colony adjusts its foraging as seasons turn. The orchestra "
"rehearsed the symphony twice, argued about tempo, and finally "
"agreed to let the oboe lead the slow movement. ") * 8
EVAL_B = ("Ancient ports grew where rivers met the sea, because ships "
"could shelter from storms while merchants exchanged grain, timber, "
"salt and metalwork. Maps from those centuries mix careful coastline "
"surveys with imagined islands, yet sailors still trusted them more "
"than memory alone. When printing spread, pamphlets carried news "
"faster than horses, and arguments about taxes, religion and trade "
"reached villages that had never seen a capital city. Historians "
"compare letters, ledgers and ruins to separate what people claimed "
"from what they actually built, bought and buried. ") * 6
EVAL_C = ("Photosynthesis converts light, water and carbon dioxide "
"into sugars that feed nearly every ecosystem on Earth. Engineers "
"borrow ideas from leaves when they design solar panels, but silicon "
"cells still waste much of the spectrum as heat. A compiler "
"translates source code into machine instructions, checking types "
"and optimising loops so programs run faster without changing what "
"they compute. Networks route packets through many small decisions, "
"and protocols recover from loss by retransmitting only what never "
"arrived. Careful measurement separates a real improvement from "
"noise in either a laboratory or a data centre. ") * 6
CALIBRATIONS = {"cal_a_cooking_city": F.CAL, "cal_b_bakery_river": CAL_B}
EVALUATIONS = {"eval_a_steam": F.EVAL, "eval_b_ports": EVAL_B,
               "eval_c_leaves_code": EVAL_C}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file", required=True)
    ap.add_argument("--tokenizer-file", required=True)
    a = ap.parse_args()
    W = F.load_weights(a.model_file)
    encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
    cal_ids = {k: np.array(encode(v)[:512]) for k, v in CALIBRATIONS.items()}
    eval_ids = {k: np.array(encode(v)[:512]) for k, v in EVALUATIONS.items()}
    prints = {**{k: input_fingerprint(CALIBRATIONS[k], v)
                 for k, v in cal_ids.items()},
              **{k: input_fingerprint(EVALUATIONS[k], v)
                 for k, v in eval_ids.items()}}
    hashes = [p["text_sha256"] for p in prints.values()]
    assert len(set(hashes)) == len(hashes), "inputs must be distinct"
    assert all(len(v) == 512 for v in {**cal_ids, **eval_ids}.values())
    fp16 = {k: F.ppl(W, v)[0] for k, v in eval_ids.items()}
    fp16_linears = sum(W[n].size for n in linear_names(6)) * 2
    # Checkpoint outside Git: a runtime restart must not lose cells.
    ckpt_dir = Path.home() / "workspace/.hpsi-checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / "pipeline_stability_cells.json"
    cells = json.loads(ckpt.read_text()) if ckpt.exists() else []
    done = {c["calibration"] for c in cells}
    for cal_name, cal in cal_ids.items():
        if cal_name in done:
            print("resume: skip", cal_name, flush=True)
            continue
        t = time.perf_counter()
        encoded = encode_model(W, cal)
        encode_s = time.perf_counter() - t
        path = str(ckpt_dir / f"hpsi-stability-{cal_name}.hpsi")
        write_encoded(path, encoded)
        model = load_encoded(path)
        compression = fp16_linears / model.linears_payload_bytes
        for eval_name, ids in eval_ids.items():
            t = time.perf_counter()
            ppl, nll = model.perplexity(ids)
            cells.append(dict(
                calibration=cal_name, evaluation=eval_name,
                fp16_ppl=fp16[eval_name], ppl=ppl, nll=nll,
                ppl_degradation=ppl / fp16[eval_name] - 1,
                compression=compression,
                container_bytes=model.container_bytes,
                dense_bytes=int(model.stats.dense_weight_bytes_materialized),
                encode_s=encode_s, inference_s=time.perf_counter() - t))
            ckpt.write_text(json.dumps(cells))
            print(cal_name, eval_name,
                  round(cells[-1]["ppl_degradation"], 5), flush=True)
    v = stability_verdict(cells, max_degradation=MAX_DEGRADATION,
                          max_eval_spread=MAX_EVAL_SPREAD,
                          max_cal_sensitivity=MAX_CAL_SENSITIVITY,
                          min_compression=MIN_COMPRESSION)
    r = dict(experiment="pipeline stability 2 calibrations x 3 evaluations, "
                        "QKV6 residual+calib5, pythia-70m, not G0",
             thresholds=dict(max_degradation=MAX_DEGRADATION,
                             max_eval_spread=MAX_EVAL_SPREAD,
                             max_cal_sensitivity=MAX_CAL_SENSITIVITY,
                             min_linears_compression=MIN_COMPRESSION,
                             no_dense="dense_bytes==0"),
             inputs=prints, fixture=dict(size=F.EXPECTED_SIZE,
                                         sha256=F.EXPECTED_SHA256),
             cells=cells, **{k: v[k] for k in
                             ("worst_degradation", "eval_spread",
                              "cal_sensitivity", "checks")},
             verdict="PASSOU" if v["passed"] else "FALHOU")
    out = Path(__file__).parent / "results/pipeline_stability.json"
    out.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: r[k] for k in ("worst_degradation", "eval_spread",
                                        "cal_sensitivity", "checks",
                                        "verdict")}, indent=2))
    return 0 if v["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
