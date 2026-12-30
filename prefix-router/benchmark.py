#!/usr/bin/env python3
"""CPU benchmark: exact prefix reuse over a pre-registered multi-turn
sequence built from bundled repo docs (read-only), plus a file-edit
invalidation phase on a temp copy. See README 'Pré-registro' (written
before first run). Tokens are a labelled approximation: chars/4.

Gate: PASS iff token hit rate over turns 1-10 (incl. cold turn 1) >= 50%
AND zero stale hits after editing the copied file.

V2 (after fixing the two defects noted in the first run): prompts are
inserted as sourced segments, so each cache block depends only on the
file slices it contains. The turn sequence, questions, files and gate
thresholds are unchanged. The edit phase now edits inside the last
full block instead of appending, so it can measure both halves of the
requirement at once: the intact prefix before the edited block must
still hit (old and rebuilt prompt), and zero blocks at/after the first
changed block may be served (that is what "stale" means; an intact
prefix hit is not stale).

V1.1: the original benchmark read hardcoded paths under ~/workspace.
It now defaults to the bundled docs in ./benchmark_docs (repo-relative)
and accepts --docs-dir to point at another copy with the same layout.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prefix_router import PrefixCache, Segment, file_segment, route

DEFAULT_DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "benchmark_docs")
BASE_FILES = ["filtraai-seo-fix/README.md",
              "filtraai-seo-fix/STRUCTURE.md",
              "filtraai-seo-fix/DEPLOY.md"]
EXTRA_FILE = "custom-skills/README.md"  # attached at turn 6

SYSTEM = ("Você é um assistente técnico. Responda com base apenas nos "
          "documentos abaixo, citando o arquivo de origem.\n")

# Pre-registered fixed questions (see README). Short simulated answers
# are appended to history each turn, like a real chat transcript.
TURNS = [
    ("Resuma o projeto descrito nos documentos.",
     "Resumo: os documentos descrevem estrutura, deploy e operação."),
    ("Qual é a estrutura de pastas citada?",
     "A estrutura está detalhada no arquivo STRUCTURE.md."),
    ("Como funciona o deploy segundo os documentos?",
     "O deploy segue o processo descrito em DEPLOY.md."),
    ("Quais arquivos foram citados até agora?",
     "README.md, STRUCTURE.md e DEPLOY.md."),
    ("O que é um cache de prefixo?",
     "É reutilizar o processamento de um início de prompt idêntico."),
    ("Com o novo documento anexado, o que muda no contexto?",
     "Entra um documento adicional sobre skills reutilizáveis."),
    ("Liste os documentos agora presentes no contexto.",
     "Quatro documentos: os três iniciais mais o de skills."),
    ("Qual documento fala de deploy?",
     "DEPLOY.md."),
    ("Resuma em uma frase tudo o que foi discutido.",
     "Discutimos estrutura, deploy e o documento de skills."),
    ("Qual é o próximo passo sugerido pelos documentos?",
     "Seguir o processo de deploy descrito e validar em produção."),
]


def context_segments(rels, docs_dir):
    """Same prompt text as the original context block, but each file is
    a sourced segment so cache blocks depend only on their own slices."""
    segs = []
    for r in rels:
        segs.append(Segment(f"\n--- arquivo: {r} ---\n"))
        segs.append(file_segment(os.path.join(docs_dir, r)))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR,
                    help="directory with the bundled benchmark docs layout")
    args = ap.parse_args()
    docs_dir = os.path.abspath(args.docs_dir)
    missing = [r for r in BASE_FILES + [EXTRA_FILE]
               if not os.path.isfile(os.path.join(docs_dir, r))]
    if missing:
        ap.error("missing benchmark docs under %s: %s"
                 % (docs_dir, ", ".join(missing)))

    t0 = time.perf_counter()
    cache = PrefixCache(namespace="benchmark")
    history = ""
    rows = []
    routes = []
    for i, (question, answer) in enumerate(TURNS, start=1):
        rels = BASE_FILES + ([EXTRA_FILE] if i >= 6 else [])
        segments = ([Segment(SYSTEM)] + context_segments(rels, docs_dir)
                    + [Segment("\n--- conversa ---\n" + history
                               + f"\nUsuário: {question}\nAssistente:")])
        prompt = "".join(s.text for s in segments)
        res = cache.lookup(prompt)
        cache.insert_segments(segments)
        total_tok = len(prompt) / 4.0          # approx, chars/4
        hit_tok = res.hit_chars / 4.0          # approx, chars/4
        r = route(question)
        routes.append(r.target)
        rows.append({"turn": i, "prompt_tokens_approx": round(total_tok, 1),
                     "reused_tokens_approx": round(hit_tok, 1),
                     "hit_rate": round(hit_tok / total_tok, 4)
                     if total_tok else 0.0,
                     "route": r.target, "route_score": r.score})
        history += f"\nUsuário: {question}\nAssistente: {answer}"

    total = sum(r["prompt_tokens_approx"] for r in rows)
    reused = sum(r["reused_tokens_approx"] for r in rows)
    hit_rate = reused / total if total else 0.0
    warm = rows[1:]
    warm_rate = (sum(r["reused_tokens_approx"] for r in warm)
                 / sum(r["prompt_tokens_approx"] for r in warm))

    # --- edit phase: temp copy of a real file, never the original ---
    # Edit inside the LAST full block: prefix before it is intact and
    # must keep hitting; the edited block (and beyond) must never hit.
    with tempfile.TemporaryDirectory() as d:
        copy = os.path.join(d, "README.md")
        shutil.copyfile(os.path.join(docs_dir, BASE_FILES[0]), copy)
        c2 = PrefixCache(namespace="benchmark-edit")
        segments = [Segment(SYSTEM), file_segment(copy)]
        old_content = segments[1].text
        old_prompt = "".join(s.text for s in segments)
        c2.insert_segments(segments)
        full_blocks = len(old_prompt) // c2.block_chars
        assert c2.lookup(old_prompt).hit_blocks == full_blocks  # warm
        first_changed = full_blocks - 1
        pos = first_changed * c2.block_chars + 10 - len(SYSTEM)
        original = old_content[pos:pos + 20]
        replacement = "".join("Y" if ch == "X" else "X"
                              for ch in original)
        new_content = (old_content[:pos] + replacement
                       + old_content[pos + 20:])
        with open(copy, "w", encoding="utf-8") as fh:
            fh.write(new_content)
        # (a) old prompt + edited file: intact prefix hits, zero stale
        old_res = c2.lookup(old_prompt)
        intact_prefix_hits = old_res.hit_blocks
        stale_hits = max(0, old_res.hit_blocks - first_changed)
        # (b) rebuilt prompt: same intact prefix reused, edited block
        # not served from the old cache entry
        new_prompt = SYSTEM + new_content
        rebuilt_hit_blocks = c2.lookup(new_prompt).hit_blocks

    elapsed = time.perf_counter() - t0
    gate_pass = hit_rate >= 0.50 and stale_hits == 0
    report = {
        "docs_dir": os.path.relpath(docs_dir, os.path.dirname(os.path.abspath(__file__))),
        "tokens": "aprox chars/4 (rotulado, nao e tokenizer real)",
        "turns": rows,
        "total_prompt_tokens_approx": round(total, 1),
        "total_reused_tokens_approx": round(reused, 1),
        "hit_rate_all_turns_incl_cold": round(hit_rate, 4),
        "hit_rate_warm_turns_2_10": round(warm_rate, 4),
        "edit_phase": {
            "full_blocks": full_blocks,
            "first_changed_block": first_changed,
            "intact_prefix_hit_blocks_old_prompt": intact_prefix_hits,
            "stale_hits_after_edit": stale_hits,
            "rebuilt_prompt_hit_blocks": rebuilt_hit_blocks,
        },
        "stale_hits_after_edit": stale_hits,
        "rebuilt_prompt_hit_blocks": rebuilt_hit_blocks,
        "router_distribution": {t: routes.count(t) for t in set(routes)},
        "cpu_seconds": round(elapsed, 3),
        "cache_stats": cache.stats,
        "gate": "PASS" if gate_pass else "KILL",
        "gate_rule": "hit>=50% tokens (turnos 1-10) e zero hit obsoleto "
                     "(blocos servidos a partir do primeiro bloco "
                     "alterado; prefixo intacto nao e obsoleto)",
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"{'turno':>5} {'tok aprox':>10} {'reuso':>9} {'hit':>7} rota")
        for r in rows:
            print(f"{r['turn']:>5} {r['prompt_tokens_approx']:>10} "
                  f"{r['reused_tokens_approx']:>9} {r['hit_rate']:>7.1%} "
                  f"{r['route']} (score {r['route_score']})")
        print(f"\nTotal: {reused:.0f}/{total:.0f} tok aprox reutilizados "
              f"= {hit_rate:.1%} (turnos 1-10, incl. frio); "
              f"quentes 2-10: {warm_rate:.1%}")
        print(f"Edicao no bloco {first_changed} de {full_blocks}: "
              f"prefixo intacto {intact_prefix_hits} blocos hit "
              f"(prompt antigo e reconstruido: {rebuilt_hit_blocks}), "
              f"hit obsoleto {stale_hits} blocos")
        print(f"Roteador: {report['router_distribution']} | "
              f"CPU: {elapsed:.3f}s")
        print(f"GATE: {report['gate']}  ({report['gate_rule']})")
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
