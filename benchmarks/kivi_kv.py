"""Synthetic benchmark for KIVI-style KV quantization. Invented data,
downloaded_bytes=0. Compares attention-output relMSE vs exact fp
attention: KIVI 2/4-bit vs naive per-token asymmetric int2 (both K/V,
same grouping axis) vs night9-style int8 symmetric per token.
No quality/latency/7B claim."""
import json
import math
import random
import struct

from hpsi.kivi_kv import KiviKVCache

SEQ, DIM, GROUP, RESIDUAL, NQ = 1024, 128, 32, 32, 64


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def gen(rng, scenario):
    k_chan = [1.0] * DIM
    v_chan = [1.0] * DIM
    if scenario == "A_k_channel_outlier":
        for ch in (3, 40, 77, 110):
            k_chan[ch] = 20.0
    if scenario == "D_v_channel_outlier":
        for ch in (3, 40, 77, 110):
            v_chan[ch] = 20.0
    K, V = [], []
    for t in range(SEQ):
        ks = 20.0 if (scenario == "C_k_token_outlier"
                       and t % 32 == 0) else 1.0
        K.append([f16(rng.gauss(0, k_chan[ch] * ks)) for ch in range(DIM)])
        V.append([f16(rng.gauss(0, v_chan[ch])) for ch in range(DIM)])
    return K, V


def attend(K, V, q):
    s = [sum(a * b for a, b in zip(q, k)) / math.sqrt(DIM) for k in K]
    mx = max(s)
    w = [math.exp(x - mx) for x in s]
    tot = sum(w)
    return [sum(w[t] * V[t][i] for t in range(len(K))) / tot
            for i in range(DIM)]


def quant_asym(vals, bits):
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return [lo] * len(vals)
    scale = (hi - lo) / ((1 << bits) - 1)
    return [lo + min((1 << bits) - 1,
                     max(0, round((v - lo) / scale))) * scale
            for v in vals]


def naive_per_token(K, V, bits):
    # both K and V: asymmetric per token over channel groups of GROUP
    def conv(M):
        out = []
        for row in M:
            r = []
            for g0 in range(0, DIM, GROUP):
                r.extend(quant_asym(row[g0:g0 + GROUP], bits))
            out.append(r)
        return out
    return conv(K), conv(V)


def int8_symmetric_per_token(K, V):
    def conv(M):
        out = []
        for row in M:
            scale = max(abs(x) for x in row) / 127.0 or 1.0
            out.append([min(127, max(-127, round(x / scale))) * scale
                        for x in row])
        return out
    return conv(K), conv(V)


def rel_mse(got_list, ref_list):
    num = sum((a - b) ** 2 for g, r in zip(got_list, ref_list)
              for a, b in zip(g, r))
    den = sum(b * b for r in ref_list for b in r)
    return num / den


def main():
    rng = random.Random(47)
    queries = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(NQ)]
    results = {}
    for scenario in ("A_k_channel_outlier", "B_iid_gaussian",
                     "C_k_token_outlier", "D_v_channel_outlier"):
        K, V = gen(random.Random(hash(scenario) & 0xFFFF), scenario)
        ref = [attend(K, V, q) for q in queries]
        entry = {}
        for name, (qk, qv) in {
            "naive_int2_per_token": naive_per_token(K, V, 2),
            "int8_sym_per_token_night9style":
                int8_symmetric_per_token(K, V),
        }.items():
            entry[name] = rel_mse([attend(qk, qv, q) for q in queries],
                                  ref)
        for bits in (2, 4):
            cache = KiviKVCache(DIM, bits=bits, group=GROUP,
                                residual=RESIDUAL, enabled=True)
            for t in range(SEQ):
                cache.append(K[t], V[t])
            entry[f"kivi{bits}"] = rel_mse(
                [cache.attend(q) for q in queries], ref)
            entry[f"kivi{bits}_stored_bytes"] = cache.stored_bytes()
        results[scenario] = entry

    # Byte accounting at SEQ=1024, DIM=128 (single head, K+V)
    elems = 2 * SEQ * DIM
    byte_table = {
        "fp16": elems * 2,
        "int8_sym_per_token": elems + 2 * SEQ * 4,      # f32 scale/token
        "naive_int2_per_token": elems // 4
        + 2 * SEQ * (DIM // GROUP) * 4,                 # fp16 scale+min
        "kivi2": results["B_iid_gaussian"]["kivi2_stored_bytes"],
        "kivi4": results["B_iid_gaussian"]["kivi4_stored_bytes"],
    }
    # Qwen2.5-7B KV geometry, formula only (NOT encoded/run):
    # 28 layers x 4 KV heads x head_dim 128, ctx 32768
    per_token_fp16 = 28 * 4 * 128 * 2 * 2
    kivi2_bpw = byte_table["kivi2"] * 8 / elems
    geometry = {
        "ctx": 32768, "fp16_bytes": per_token_fp16 * 32768,
        "kivi2_effective_bpw_at_seq1024": kivi2_bpw,
        "kivi2_bytes_formula": int(per_token_fp16 * 32768
                                   * kivi2_bpw / 16),
        "note": "formula only; model not downloaded or run",
    }
    a = results["A_k_channel_outlier"]
    verdict = ("PASS" if a["kivi2"] < a["naive_int2_per_token"] / 4
               else "FAIL")
    out = {"synthetic": True, "downloaded_bytes": 0,
           "seq": SEQ, "dim": DIM, "group": GROUP,
           "residual": RESIDUAL, "queries": NQ,
           "metric": "attention-output relMSE vs exact fp attention",
           "scenarios": results, "bytes_single_head": byte_table,
           "qwen25_7b_geometry_formula_only": geometry,
           "criterion": "scenario A: kivi2 relMSE < naive int2 / 4",
           "verdict": verdict}
    with open("benchmark_kivi_kv.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
