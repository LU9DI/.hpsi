"""Cycle PQ: hybrid Ed25519+ML-DSA-65 provenance for .hpsi containers.

Mechanism: opt-in signed envelope tensor (hpsi.provenance) binding
every container tensor via a SHA-512 root digest; hybrid signatures
over domain-separated canonical manifest bytes with the algorithm
inside the signed bytes; verifier pins trusted public keys (the
artifact carries only fingerprints). No home-grown algorithm
(cryptography library, feature-detected fail-closed, no download).
Default unsigned format/loading unchanged.

Thresholds fixed BEFORE running (committed before execution):
PASSOU iff
  * hybrid sign/verify roundtrip 100/100 on synthetic containers;
  * tamper trials rejected 100% in every category: container tensor
    byte, signed manifest field, signature byte, downgrade
    hybrid->ed25519-only, downgrade hybrid->mldsa65-only, unsigned
    artifact under hybrid policy, wrong pinned key;
  * alloc39 container (best measured, 3.451x/+4.625%, payload
    10938534 B of fp16 linears 37748736 B) signed copy verifies,
    exact overhead <= 8192 bytes counted in the honest payload, and
    signed compression >= 3.44x;
  * sign and verify of the alloc39 container each <= 10 s.
Official ML-DSA test vectors are NOT used: none are vendored in the
repo and downloading unverified vectors is out of scope; declared
here rather than claimed. This measures artifact
provenance/integrity only -- not model safety or quality -- and
does not approve G0. Fixture/container stay outside Git; signing
keys are generated ephemerally for the measurement and discarded.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import statistics
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi import provenance
from hpsi.provenance import ProvenanceError, ProvenancePolicy
from hpsi.reader import HpsiReader
from hpsi.writer import TensorInput, build_container

ROUNDTRIPS = 100
TAMPER_TRIALS = 25
MAX_OVERHEAD_BYTES = 8192
MIN_SIGNED_COMPRESSION = 3.44
MAX_SIGN_S = 10.0
MAX_VERIFY_S = 10.0
ALLOC39_PAYLOAD = 10938534
FP16_LINEARS = 37748736


def _tensors(seed: int):
    payload = hashlib.shake_256(f"hpsi-pq-{seed}".encode()).digest(4096)
    return [
        TensorInput("a.weight", (len(payload),), "u8", payload),
        TensorInput("b.bias", (16,), "u8", bytes(range(16))),
    ]


def _verify(data: bytes, trusted, policy) -> bool:
    try:
        with HpsiReader(io.BytesIO(data)) as reader:
            provenance.verify_container_reader(reader, trusted, policy)
        return True
    except ProvenanceError:
        return False


def _mutate_envelope(signed_tensors, mutate) -> bytes:
    out = []
    for tensor in signed_tensors:
        if tensor.name == provenance.PROVENANCE_TENSOR_NAME:
            envelope = json.loads(tensor.data)
            mutate(envelope)
            data = json.dumps(envelope, sort_keys=True).encode()
            tensor = TensorInput(tensor.name, (len(data),), "u8", data)
        out.append(tensor)
    return build_container(out, allow_reserved_names=True)


def main():
    ap = argparse.ArgumentParser()
    ck = Path.home() / "workspace/.hpsi-checkpoint"
    ap.add_argument("--container-in", default=str(
        ck / "hpsi-predictive-alloc39.hpsi"))
    ap.add_argument("--signed-out", default=str(
        ck / "hpsi-predictive-alloc39-signed.hpsi"))
    ap.add_argument("--result-out", default=str(
        Path(__file__).parent / "results/provenance_mldsa.json"))
    a = ap.parse_args()

    import cryptography
    policy = ProvenancePolicy()
    keys = provenance.generate_signing_keys()
    trusted = provenance.public_keys(keys)

    # 100/100 roundtrip; fresh keypair every 10 containers.
    roundtrip_ok = 0
    sign_times, verify_times = [], []
    for i in range(ROUNDTRIPS):
        if i % 10 == 0:
            keys_i = provenance.generate_signing_keys()
            trusted_i = provenance.public_keys(keys_i)
        t = time.perf_counter()
        signed = build_container(provenance.sign_container_tensors(
            _tensors(i), keys_i, claims={"trial": i}),
            allow_reserved_names=True)
        sign_times.append(time.perf_counter() - t)
        t = time.perf_counter()
        ok = _verify(signed, trusted_i, policy)
        verify_times.append(time.perf_counter() - t)
        roundtrip_ok += bool(ok)
    print("roundtrip", roundtrip_ok, "/", ROUNDTRIPS, flush=True)

    # Tamper categories, TAMPER_TRIALS each, all must reject.
    base_signed = provenance.sign_container_tensors(
        _tensors(7), keys, claims={"trial": 7})
    envelope_only = [t for t in base_signed
                     if t.name == provenance.PROVENANCE_TENSOR_NAME]
    wrong_trusted = provenance.public_keys(
        provenance.generate_signing_keys())
    rejected = {}

    def trial(category, data, trusted_keys=trusted):
        rejected[category] = rejected.get(category, 0) + (
            not _verify(data, trusted_keys, policy))

    for i in range(TAMPER_TRIALS):
        payload = bytearray(_tensors(7)[0].data)
        payload[i * 37 % len(payload)] ^= 1
        tampered = [TensorInput("a.weight", (len(payload),), "u8",
                                bytes(payload)), _tensors(7)[1]]
        trial("container_tensor", build_container(
            tampered + envelope_only, allow_reserved_names=True))
        trial("manifest", _mutate_envelope(
            base_signed,
            lambda e, i=i: e["manifest"].update(tensor_count=100 + i)))
        def flip_sig(envelope, i=i):
            entry = envelope["signatures"][i % 2]
            raw = bytearray(base64.b64decode(entry["signature"]))
            raw[i % len(raw)] ^= 1
            entry["signature"] = base64.b64encode(bytes(raw)).decode()
        trial("signature", _mutate_envelope(base_signed, flip_sig))
        trial("downgrade_ed25519_only", _mutate_envelope(
            base_signed,
            lambda e: (e.update(algorithm="ed25519"),
                       e.update(signatures=e["signatures"][:1]))))
        trial("downgrade_mldsa65_only", _mutate_envelope(
            base_signed,
            lambda e: (e.update(algorithm="mldsa65"),
                       e.update(signatures=e["signatures"][1:]))))
        trial("unsigned", build_container(_tensors(i)))
        trial("wrong_key", build_container(
            base_signed, allow_reserved_names=True),
              trusted_keys=wrong_trusted)
    print("rejected", rejected, flush=True)

    # Real artifact: sign alloc39 copy, verify, exact overhead.
    unsigned_bytes = Path(a.container_in).stat().st_size
    t = time.perf_counter()
    provenance.sign_container_file(
        a.container_in, a.signed_out, keys,
        claims={"artifact": "alloc39", "producer": "hpsi-benchmark"})
    sign_alloc39_s = time.perf_counter() - t
    t = time.perf_counter()
    manifest = provenance.verify_container_file(
        a.signed_out, trusted, policy)
    verify_alloc39_s = time.perf_counter() - t
    signed_bytes = Path(a.signed_out).stat().st_size
    overhead = signed_bytes - unsigned_bytes
    with HpsiReader.open(a.signed_out) as reader:
        overhead_layout = provenance.provenance_overhead_bytes(reader)
        envelope_bytes = reader.tensor(
            provenance.PROVENANCE_TENSOR_NAME).logical_bytes
    signed_payload = ALLOC39_PAYLOAD + overhead
    compression_unsigned = FP16_LINEARS / ALLOC39_PAYLOAD
    compression_signed = FP16_LINEARS / signed_payload
    print("alloc39 overhead", overhead, "envelope", envelope_bytes,
          "compression", compression_unsigned, "->", compression_signed,
          "sign_s", sign_alloc39_s, "verify_s", verify_alloc39_s,
          flush=True)

    checks = dict(
        roundtrip_ok=roundtrip_ok == ROUNDTRIPS,
        tamper_all_rejected=all(
            v == TAMPER_TRIALS for v in rejected.values())
        and len(rejected) == 7,
        alloc39_verifies=manifest["tensor_count"] > 0,
        overhead_ok=overhead <= MAX_OVERHEAD_BYTES
        and overhead == overhead_layout,
        signed_compression_ok=compression_signed
        >= MIN_SIGNED_COMPRESSION,
        sign_time_ok=sign_alloc39_s <= MAX_SIGN_S,
        verify_time_ok=verify_alloc39_s <= MAX_VERIFY_S,
    )
    passed = all(checks.values())
    r = dict(
        experiment="provenance hybrid Ed25519+ML-DSA-65 envelope on "
                   ".hpsi containers + alloc39 artifact, not G0",
        g0_approved=False,
        thresholds=dict(roundtrips=ROUNDTRIPS,
                        tamper_trials_per_category=TAMPER_TRIALS,
                        max_overhead_bytes=MAX_OVERHEAD_BYTES,
                        min_signed_compression=MIN_SIGNED_COMPRESSION,
                        max_sign_s=MAX_SIGN_S, max_verify_s=MAX_VERIFY_S),
        backend=dict(library="cryptography",
                     version=cryptography.__version__,
                     algorithm=provenance.DEFAULT_ALGORITHM,
                     official_test_vectors="not used: none vendored, "
                                           "no unverified download"),
        roundtrip_ok=roundtrip_ok, roundtrips=ROUNDTRIPS,
        tamper_rejected=rejected,
        tamper_trials_per_category=TAMPER_TRIALS,
        small_sign_median_s=statistics.median(sign_times),
        small_verify_median_s=statistics.median(verify_times),
        alloc39=dict(
            unsigned_container_bytes=unsigned_bytes,
            signed_container_bytes=signed_bytes,
            overhead_bytes=overhead,
            overhead_layout_bytes=overhead_layout,
            envelope_tensor_bytes=envelope_bytes,
            tensor_count=manifest["tensor_count"],
            payload_bytes_unsigned=ALLOC39_PAYLOAD,
            payload_bytes_signed=signed_payload,
            fp16_linears_bytes=FP16_LINEARS,
            compression_unsigned=compression_unsigned,
            compression_signed=compression_signed,
            sign_s=sign_alloc39_s, verify_s=verify_alloc39_s),
        checks=checks, verdict="PASSOU" if passed else "FALHOU")
    Path(a.result_out).write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({"checks": checks, "verdict": r["verdict"]}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
