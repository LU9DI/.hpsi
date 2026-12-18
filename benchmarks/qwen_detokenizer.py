"""Synthetic evidence for IncrementalDetokenizer. No weights/tokenizer
files downloaded (downloaded_bytes=0); pieces are invented byte chunks,
including pieces that split multi-byte UTF-8 characters."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi.qwen_detokenizer import IncrementalDetokenizer

rng = random.Random(20261218)
# Invented vocab: ASCII words + byte fragments of é/€/😀 split mid-char.
fragments = [b"the ", b"quick ", b"brown ", b"fox ", b"0123 ",
             "é".encode()[:1], "é".encode()[1:],
             "€".encode()[:2], "€".encode()[2:],
             "😀".encode()[:3], "😀".encode()[3:], b"\n"]
pieces = {i: p for i, p in enumerate(fragments)}
# Keep fragment pairs adjacent so the stream stays valid UTF-8: build
# token groups, then flatten.
groups = [[0], [1], [2], [3], [4], [5, 6], [7, 8], [9, 10], [11]]
n_tokens_target = 200_000
ids = []
while len(ids) < n_tokens_target:
    ids.extend(rng.choice(groups))
# Append a stop string split across two tokens, then junk after it.
stop = "<|end|>"
pieces[len(pieces)] = stop[:4].encode()
pieces[len(pieces)] = stop[4:].encode()
pieces[len(pieces)] = b"JUNK-AFTER-STOP"
ids += [len(pieces) - 3, len(pieces) - 2, len(pieces) - 1]

d = IncrementalDetokenizer(pieces, stop_strings=(stop,), enabled=True)
out = d.feed_many(ids)

raw = b"".join(pieces[i] for i in ids)
oracle = raw.decode("utf-8")
oracle = oracle[:oracle.index(stop)]
# Naive prefix re-decode work: sum of prefix byte lengths (formula).
prefix, naive_work = 0, 0
for i in ids[:d.tokens_fed]:
    prefix += len(pieces[i])
    naive_work += prefix

result = {
    "evidence": "synthetic only; invented byte pieces, no tokenizer/weights",
    "downloaded_bytes": 0,
    "tokens_offered": len(ids),
    "tokens_consumed": d.tokens_fed,
    "bytes_fed": d.bytes_fed,
    "chars_emitted": d.chars_emitted,
    "exact_vs_full_decode_oracle": out == oracle,
    "replacement_chars_emitted": out.count("�"),
    "stop_leaked": stop in out or "JUNK" in out,
    "stopped": d.stopped,
    "peak_holdback_chars": d.peak_holdback_chars,
    "max_holdback_chars_bound": d.max_holdback_chars,
    "peak_pending_utf8_bytes": d.peak_pending_bytes,
    "naive_redecode_work_bytes_formula": naive_work,
    "incremental_decode_work_bytes_upper_bound": d.bytes_fed + 3 * d.tokens_fed,
}
result["verdict"] = ("PASSOU" if result["exact_vs_full_decode_oracle"]
                     and result["replacement_chars_emitted"] == 0
                     and not result["stop_leaked"] and result["stopped"]
                     and result["peak_holdback_chars"]
                     <= result["max_holdback_chars_bound"]
                     and result["peak_pending_utf8_bytes"] <= 3
                     else "FALHOU")
out_path = (Path(__file__).parent / "results"
            / "qwen_detokenizer_20261218.json")
out_path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
