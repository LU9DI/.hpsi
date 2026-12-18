"""Synthetic evidence only (downloaded_bytes=0). No model, no latency/
quality claim. Measures: tokens fed before exact-cycle detection on
synthetic looping streams vs a no-guard cap, and false positives on
random + legitimately-repetitive synthetic streams."""
import json, random
from hpsi.loop_guard import LoopGuard

CAP = 512  # hypothetical max_new_tokens without a guard

def run(stream, **kw):
    g = LoopGuard(enabled=True, **kw)
    v = g.feed_many(stream)
    return v

out = {"downloaded_bytes": 0, "synthetic": True, "cap_no_guard": CAP}
# Looping streams: 20 novel tokens then an exact cycle to the cap.
for period in (1, 3, 8, 32):
    rng = random.Random(period)
    prefix = [rng.randrange(1000, 50000) for _ in range(20)]
    cycle = [rng.randrange(1000, 50000) for _ in range(period)]
    stream = (prefix + cycle * CAP)[:CAP]
    v = run(stream)  # defaults max_period=32, min_repeats=4
    out[f"loop_period_{period}"] = {
        "detected": v.detected, "period": v.period,
        "detected_at": v.position,
        "forwards_saved_vs_cap": CAP - v.position if v.detected else 0}
# Controls.
rng = random.Random(7)
v = run([rng.randrange(50000) for _ in range(20000)])
out["random_control_20k"] = {"detected": v.detected}
# Legit repetition (e.g. table rows "a | b |" token pattern): WILL fire.
v = run([10, 20, 30, 40] * 50)
out["legit_repetitive_control"] = {"detected": v.detected,
                                   "detected_at": v.position,
                                   "note": "false positive by design; caller decides"}
# Near-loop: cycle with 1 mutation per repeat -> exact guard misses it.
stream = []
for i in range(100):
    stream += [1, 2, 3, 1000 + i]
v = run(stream)
out["mutating_near_loop"] = {"detected": v.detected,
                             "note": "exact-cycle only; fuzzy loops out of scope"}
print(json.dumps(out, indent=2))
with open("benchmark_loop_guard.json", "w") as f:
    json.dump(out, f, indent=2)
