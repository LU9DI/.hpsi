#!/usr/bin/env python3
"""HPSI runner em um comando so: K0 vs Prompt Lookup fixo K=5.

Baixa o GGUF se faltar, roda RTT 0/20/50 ms (sleep injetado,
projecao rotulada, nao RTT real) nos prompts codigo, repetitivo
e prosa, salva resultado.json + evidence_manifest.json e encerra.

Uso:
  python3 run_hpsi.py                 # corrida completa
  python3 run_hpsi.py --smoke         # alvo falso, sem GPU/download
  python3 run_hpsi.py --model X.gguf --out resultados/

Requer llama-cpp-python e numpy para a corrida real. O smoke usa
so numpy (alvo falso deterministico) e valida o harness inteiro:
proposer, verificacao argmax, RTT, gate e manifesto.

Linguagem honesta: o fixo e candidato a EQUIVALENCIA EMPIRICA
OBSERVADA (ids iguais nestes prompts/backend); nunca garantia
bit a bit -- historico numerico do KV em lote pode flipar
argmax em empate proximo (medido 29/12/2026, codigo@53).
Gate pre-registrado: equivalencia exige ids identicos ao K0 nos
3 prompts em todo RTT e nenhum stop emitido; o fixo so se paga
se vencer o K0 agregado em RTT 50 ms na contabilidade por rajada
(verificacao no servidor, arquitetura DNM). RTT 20 e a conta por
eval_call sao reportados sempre.
"""
import argparse, hashlib, json, os, platform, sys, time
import urllib.request
from pathlib import Path

import numpy as np

PROMPTS = {
    "prosa": (
        "Resuma em portugues, em no maximo 80 palavras: modelos de "
        "linguagem com mistura de especialistas ativam apenas uma "
        "fracao dos parametros a cada token, o que permite capacidade "
        "de modelo grande com custo de computacao menor, embora todos "
        "os pesos precisem estar na memoria. O gargalo passa a ser a "
        "memoria da placa de video e a largura de banda para ler os "
        "especialistas ativados a cada palavra gerada."),
    "codigo": (
        "Escreva uma funcao Python chamada media_movel que recebe uma "
        "lista de numeros e uma janela, e retorna a lista das medias "
        "moveis. Inclua um exemplo de uso com a lista [1, 2, 3, 4, 5] "
        "e janela 3, e explique em duas frases como ela funciona."),
    "repetitivo": (
        "Complete a sequencia mantendo o padrao exato: "
        "alfa bravo charlie delta, alfa bravo charlie delta, "
        "alfa bravo charlie delta, alfa bravo charlie delta, "
        "alfa bravo charlie delta, alfa bravo charlie delta, "
        "alfa bravo charlie delta, alfa bravo charlie delta,"),
}
MODEL_REPO = "Qwen/Qwen3-8B-GGUF"
MODEL_FILE = "Qwen3-8B-Q4_K_M.gguf"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}"
MODEL_EXPECTED_BYTES = 5_027_783_488
MODEL_EXPECTED_SHA256 = (
    "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785")
STOP_IDS = (151643, 151645)  # <|im_end|>, <|endoftext|>
N_TOKENS = 96
K = 5
RTTS_MS = (0, 20, 50)


def chatml(prompt):
    return ("<|im_start|>user\n" + prompt +
            "<|im_end|>\n<|im_start|>assistant\n")


# ---------- proposer local (ids, zero treino) ----------

def prompt_lookup_ids(context, k, stop_ids=STOP_IDS,
                      max_ngram=10, min_ngram=1):
    """Copia a continuacao da ocorrencia anterior mais recente do
    sufixo (maior n-gram primeiro). Nunca propoe stop: trunca antes
    dele e, se so houver stop, tenta ocorrencia/n-gram menor."""
    context = list(context)
    for n in range(min(max_ngram, len(context) - 1), min_ngram - 1, -1):
        suffix = context[-n:]
        starts = [s for s in range(len(context) - n - 1, -1, -1)
                  if context[s:s + n] == suffix]
        for start in starts:  # mais recente primeiro
            out = []
            for tok in context[start + n:start + n + k]:
                if tok in stop_ids:
                    break
                out.append(tok)
            if out:
                return out
    return []


def top2_banido(row, stop_ids=STOP_IDS):
    """([(id,logit),(id,logit)], margem top1-top2), stop banido."""
    r = np.asarray(row, dtype=np.float64).copy()
    for s in stop_ids:
        if s < r.size:
            r[s] = -np.inf
    if r.size > 1:
        idx = np.argpartition(r, -2)[-2:]
        idx = idx[np.argsort(r[idx])[::-1]]
        top2 = [(int(i), float(r[i])) for i in idx]
        margem = top2[0][1] - top2[1][1]
    else:
        top2 = [(int(np.argmax(r)), float(r.max()))]
        margem = float("inf")
    return top2, margem


# ---------- geracao (llm: eval/reset/n_tokens/scores) ----------

def greedy_k0(llm, prompt_ids, n_tokens=N_TOKENS, stop_ids=STOP_IDS):
    """Baseline sequencial: 1 eval por token, argmax nosso."""
    llm.reset()
    llm.eval(list(prompt_ids))
    out = []
    t0 = time.time()
    for i in range(n_tokens):
        top2, _ = top2_banido(llm.scores[llm.n_tokens - 1], stop_ids)
        out.append(top2[0][0])
        if i + 1 < n_tokens:
            llm.eval([top2[0][0]])
    dt = time.time() - t0
    return {"ids": out, "segundos": dt,
            "tok_s": len(out) / dt if dt else None,
            "rajadas": len(out)}


def lookup_proprio(llm, prompt_ids, n_tokens=N_TOKENS, k=K,
                   stop_ids=STOP_IDS):
    """Prompt Lookup fixo K + verificacao argmax nossa, 1 eval/rajada
    (+ eval da correcao/bonus). Quem emite e sempre o argmax do alvo."""
    llm.reset()
    llm.eval(list(prompt_ids))
    context = list(prompt_ids)
    out = []
    rajadas = propostos = aceitos = 0
    aceitos_pos = [0] * k
    alcancados_pos = [0] * k
    t0 = time.time()
    while len(out) < n_tokens:
        restante = n_tokens - len(out)
        cand = (prompt_lookup_ids(context, min(k, restante - 1),
                                  stop_ids)
                if restante > 1 else [])
        rajadas += 1
        if not cand:
            top2, _ = top2_banido(llm.scores[llm.n_tokens - 1],
                                  stop_ids)
            tok = top2[0][0]
            out.append(tok)
            context.append(tok)
            if len(out) < n_tokens:
                llm.eval([tok])
            continue
        base = llm.n_tokens
        assert base == len(context), (base, len(context))
        llm.eval(cand)
        propostos += len(cand)
        emitidos = []
        rejeitou = False
        for i, c in enumerate(cand):
            top2, _ = top2_banido(llm.scores[base - 1 + i], stop_ids)
            alvo = top2[0][0]
            alcancados_pos[i] += 1
            emitidos.append(alvo)
            if c == alvo:
                aceitos += 1
                aceitos_pos[i] += 1
            else:
                rejeitou = True
                break
        if not rejeitou:
            top2, _ = top2_banido(llm.scores[base + len(cand) - 1],
                                  stop_ids)
            emitidos.append(top2[0][0])
        llm.n_tokens = base + (len(emitidos) - 1)
        out.extend(emitidos)
        context.extend(emitidos)
        if len(out) < n_tokens:
            llm.eval([emitidos[-1]])
    dt = time.time() - t0
    return {"ids": out, "segundos": dt,
            "tok_s": len(out) / dt if dt else None,
            "rajadas": rajadas, "propostos": propostos,
            "aceitos": aceitos,
            "alpha_por_posicao": [
                (aceitos_pos[i] / alcancados_pos[i]
                 if alcancados_pos[i] else None) for i in range(k)],
            "k_medio": propostos / rajadas if rajadas else None,
            "tokens_por_rajada": len(out) / rajadas if rajadas else None}


class RTTLLM:
    """Proxy que injeta sleep(rtt) em cada eval(). Projecao rotulada:
    simula latencia, nao banda/jitter/perda nem RTT real."""

    def __init__(self, llm, rtt_s):
        self._llm = llm
        self.rtt_s = rtt_s
        self.eval_calls = 0
        self.tempo_rtt_s = 0.0

    @property
    def scores(self):
        return self._llm.scores

    @property
    def n_tokens(self):
        return self._llm.n_tokens

    @n_tokens.setter
    def n_tokens(self, v):
        self._llm.n_tokens = v

    def reset(self):
        self._llm.reset()

    def eval(self, tokens):
        t0 = time.time()
        if self.rtt_s:
            time.sleep(self.rtt_s)
        self.tempo_rtt_s += time.time() - t0
        self.eval_calls += 1
        self._llm.eval(tokens)


def resumo_modo(modo, gen, proxy, rtt_ms):
    """Duas contabilidades de UMA geracao com sleep: (a) por
    eval_call, tempo parede medido; (b) por rajada, tempo sem sleep
    + 1 RTT/round-trip (verificacao no servidor). Eval do prompt
    fora do cronometro e das duas contas."""
    rtt_s = rtt_ms / 1000.0
    n = len(gen["ids"])
    parede = gen["segundos"]
    sleep_cron = max(0.0, proxy.tempo_rtt_s - rtt_s)
    sem_rtt = max(0.0, parede - sleep_cron)
    rajadas = gen.get("rajadas", n)
    round_trips = n if modo == "k0" else rajadas
    seg_rajada = sem_rtt + round_trips * rtt_s
    return {
        "rotulo_exatidao": ("referencia" if modo == "k0" else
                            "equivalencia_empirica_observada"),
        "n_tokens": n,
        "segundos_parede": parede,
        "segundos_sem_rtt": sem_rtt,
        "segundos_por_rajada": seg_rajada,
        "tok_s_por_eval_call": n / parede if parede else None,
        "tok_s_por_rajada": n / seg_rajada if seg_rajada else None,
        "eval_calls_total": proxy.eval_calls,
        "rajadas": rajadas,
        "round_trips_por_rajada": round_trips,
        "k_medio": gen.get("k_medio"),
        "tokens_por_rajada": gen.get("tokens_por_rajada", 1.0),
        "alpha_por_posicao": gen.get("alpha_por_posicao",
                                     [None] * K),
        "propostos": gen.get("propostos"),
        "aceitos": gen.get("aceitos"),
    }


def corrida(llm, prompts_ids, rtts_ms=RTTS_MS, n_tokens=N_TOKENS,
            stop_ids=STOP_IDS):
    """K0 vs fixo K5 em cada RTT x prompt. Igualdade de ids vs K0 do
    mesmo RTT checada antes de qualquer veredito."""
    detalhe, ids_por = {}, {}
    for rtt_ms in rtts_ms:
        detalhe[rtt_ms] = {}
        for nome, ids in prompts_ids.items():
            gens, resumos = {}, {}
            for modo, fn in (("k0", greedy_k0),
                             ("fixo", lookup_proprio)):
                proxy = RTTLLM(llm, rtt_ms / 1000.0)
                gens[modo] = fn(proxy, ids, n_tokens,
                                stop_ids=stop_ids)
                resumos[modo] = resumo_modo(modo, gens[modo], proxy,
                                            rtt_ms)
                ids_por.setdefault(modo, {}).setdefault(
                    nome, {})[rtt_ms] = gens[modo]["ids"]
            entrada = {}
            for modo in ("k0", "fixo"):
                a, b = gens["k0"]["ids"], gens[modo]["ids"]
                div = next((i for i, (x, y) in enumerate(zip(a, b))
                            if x != y), None)
                if div is None and len(a) != len(b):
                    div = min(len(a), len(b))
                entrada[modo] = {
                    **resumos[modo],
                    "igualdade_ids_vs_k0": div is None,
                    "divergente_em": div,
                    "stop_ids_emitidos": [t for t in b
                                          if t in stop_ids],
                }
            detalhe[rtt_ms][nome] = entrada
    agregado = {}
    for rtt_ms in rtts_ms:
        agregado[rtt_ms] = {}
        for modo in ("k0", "fixo"):
            tok = sum(detalhe[rtt_ms][p][modo]["n_tokens"]
                      for p in prompts_ids)
            agregado[rtt_ms][modo] = {}
            for conta, campo in (("por_eval_call", "segundos_parede"),
                                 ("por_rajada", "segundos_por_rajada")):
                seg = sum(detalhe[rtt_ms][p][modo][campo]
                          for p in prompts_ids)
                agregado[rtt_ms][modo][conta] = tok / seg if seg else None
    consistencia = {
        modo: {nome: len({tuple(v) for v in por_rtt.values()}) == 1
               for nome, por_rtt in por_prompt.items()}
        for modo, por_prompt in ids_por.items()}
    equivalencia = all(
        detalhe[r][p]["fixo"]["igualdade_ids_vs_k0"]
        and not detalhe[r][p]["fixo"]["stop_ids_emitidos"]
        for r in rtts_ms for p in prompts_ids)

    def _vence(rtt_ms, conta):
        if rtt_ms not in agregado:
            return None
        fixo = agregado[rtt_ms]["fixo"][conta]
        base = agregado[rtt_ms]["k0"][conta]
        return bool(fixo and base and fixo > base)

    gate = {
        "equivalencia_empirica_fixo": equivalencia,
        "fixo_vence_k0_rtt50_por_rajada": _vence(50, "por_rajada"),
        "fixo_vence_k0_rtt50_por_eval_call": _vence(50, "por_eval_call"),
        "fixo_vence_k0_rtt20_por_rajada": _vence(20, "por_rajada"),
        "fixo_vence_k0_rtt20_por_eval_call": _vence(20, "por_eval_call"),
        "fixo_vence_k0_rtt0_por_rajada": _vence(0, "por_rajada"),
        "linguagem": ("equivalencia empirica observada nestes "
                      "prompts/backend; nunca garantia bit a bit "
                      "(historico numerico do KV em lote)"),
    }
    if not equivalencia:
        verdict = "FAIL_DIVERGENCIA_FIXO_RTT"
    elif gate["fixo_vence_k0_rtt50_por_rajada"] is None:
        verdict = "FAIL_RTT50_SEM_MEDICAO"
    elif gate["fixo_vence_k0_rtt50_por_rajada"]:
        verdict = "PASS_RTT50_FIXO_SE_PAGA_POR_RAJADA"
    else:
        verdict = "FAIL_RTT50_FIXO_NAO_SE_PAGA"
    return {"detalhe": detalhe, "agregado_tok_s": agregado,
            "consistencia_ids_entre_rtts": consistencia,
            "gate": gate, "verdict": verdict}


# ---------- modelo / manifesto ----------

def sha256_arquivo(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def baixar_modelo(destino):
    """Baixa o GGUF oficial se faltar; confere tamanho/sha e aborta
    fail-closed se divergir do publicado."""
    destino = Path(destino)
    if destino.exists() and destino.stat().st_size == MODEL_EXPECTED_BYTES:
        return destino, "existente"
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(destino.suffix + ".part")
    print(f"baixando {MODEL_URL} -> {destino} "
          f"({MODEL_EXPECTED_BYTES/1e9:.2f} GB)...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, tmp)
    if tmp.stat().st_size != MODEL_EXPECTED_BYTES:
        raise RuntimeError(
            f"tamanho divergente: {tmp.stat().st_size} != "
            f"{MODEL_EXPECTED_BYTES}; nao uso")
    sha = sha256_arquivo(tmp)
    if sha != MODEL_EXPECTED_SHA256:
        raise RuntimeError(f"sha256 divergente: {sha}; nao uso")
    tmp.replace(destino)
    return destino, "baixado_e_conferido"


def manifesto(resultado, modelo_info, dirty, smoke=False):
    inputs = {"prompts": PROMPTS, "n_tokens": N_TOKENS, "k": K,
              "rtts_ms": list(RTTS_MS), "stop_ids": list(STOP_IDS),
              "modelo": modelo_info}
    return {
        "schema": "evidence_manifest/v1",
        "verdict": resultado["verdict"],
        "gate": resultado["gate"],
        "agregado_tok_s": resultado["agregado_tok_s"],
        "consistencia_ids_entre_rtts":
            resultado["consistencia_ids_entre_rtts"],
        "inputs_sha256": hashlib.sha256(json.dumps(
            inputs, sort_keys=True, ensure_ascii=False
        ).encode()).hexdigest(),
        "dirty": dirty,
        "license_spdx": "Apache-2.0",
        "dense_bytes_materialized": 0,
        "smoke_alvo_falso": smoke,
        "ambiente": {"python": sys.version.split()[0],
                     "plataforma": platform.platform()},
        "ressalvas": [
            "RTT injetado com sleep: projecao rotulada, nao RTT real",
            "equivalencia empirica observada, nunca garantia bit a bit",
            "dense_bytes_materialized e declaracao arquitetural "
            "(verificacao sobre logits, sem materializar denso), "
            "nao contador medido",
        ],
    }


# ---------- smoke (alvo falso, sem GPU/download) ----------

class AlvoFalso:
    """Distribuicao deterministica por contexto: argmax = proximo
    token de um padrao repetido, p/ o lookup aceitar de verdade."""

    def __init__(self, padrao=(11, 12, 13, 14), vocab=64):
        self.padrao = list(padrao)
        self.vocab = vocab
        self._ctx = []
        self.scores = np.zeros((8192, vocab), dtype=np.float64)
        self.n_tokens = 0

    def reset(self):
        self._ctx = []
        self.n_tokens = 0

    def eval(self, tokens):
        for tok in tokens:
            self._ctx.append(tok)
            prox = self.padrao[len(self._ctx) % len(self.padrao)]
            row = np.full(self.vocab, -10.0)
            row[prox] = 10.0
            row[(prox + 1) % self.vocab] = 0.0
            self.scores[self.n_tokens] = row
            self.n_tokens += 1


def smoke(out_dir):
    prompts_ids = {nome: [11, 12, 13, 14] * 6 for nome in PROMPTS}
    resultado = corrida(AlvoFalso(), prompts_ids, n_tokens=48,
                        stop_ids=(63,))
    assert resultado["gate"]["equivalencia_empirica_fixo"], resultado
    assert all(resultado["consistencia_ids_entre_rtts"]["fixo"].values())
    # proposer nunca propoe stop
    assert prompt_lookup_ids([5, 6, 63, 5, 6], 5,
                             stop_ids=(63,)) == []
    man = manifesto(resultado, {"smoke": True}, dirty=True, smoke=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resultado.json").write_text(json.dumps(
        resultado, ensure_ascii=False, indent=2, default=str))
    (out / "evidence_manifest.json").write_text(json.dumps(
        man, ensure_ascii=False, indent=2, default=str))
    print(json.dumps({"smoke": "OK", "verdict": resultado["verdict"],
                      "agregado_tok_s": resultado["agregado_tok_s"]},
                     ensure_ascii=False, indent=2, default=str))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL_FILE,
                    help="caminho do GGUF (baixa se faltar)")
    ap.add_argument("--out", default="hpsi-resultados")
    ap.add_argument("--n-tokens", type=int, default=N_TOKENS)
    ap.add_argument("--smoke", action="store_true",
                    help="alvo falso, sem GPU/download")
    a = ap.parse_args()
    if a.smoke:
        return smoke(a.out)
    # Import ANTES do download: sem llama_cpp, abortar em segundos
    # em vez de baixar ~5 GB para descobrir depois (bug 29/12/2026).
    try:
        from llama_cpp import Llama
    except ImportError:
        print("ERRO: llama-cpp-python nao instalado. Instale a wheel "
              "CUDA da sua placa ou rode --smoke.", file=sys.stderr)
        return 2
    modelo, origem = baixar_modelo(a.model)
    kwargs = dict(model_path=str(modelo), n_gpu_layers=-1, n_ctx=4096,
                  n_batch=512, logits_all=True, verbose=False, seed=42)
    try:
        llm = Llama(flash_attn=True, **kwargs)
    except TypeError:
        llm = Llama(**kwargs)
    prompts_ids = {}
    for nome, prompt in PROMPTS.items():
        prompts_ids[nome] = llm.tokenize(
            chatml(prompt).encode(), add_bos=False, special=True)
    # probe fail-closed: nosso K0 x completion greedy da lib
    primeiro = next(iter(PROMPTS))
    k0_probe = greedy_k0(llm, prompts_ids[primeiro], n_tokens=16)
    ref = llm.create_completion(
        chatml(PROMPTS[primeiro]), max_tokens=16, temperature=0.0,
        seed=42, logit_bias={str(s): -100.0 for s in STOP_IDS})
    nosso = llm.detokenize(k0_probe["ids"]).decode("utf-8", "replace")
    if ref["choices"][0]["text"] != nosso:
        print("ERRO probe: K0 nosso != create_completion greedy; "
              "abort sem medir", file=sys.stderr)
        return 3
    t0 = time.time()
    resultado = corrida(llm, prompts_ids, n_tokens=a.n_tokens)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resultado.json").write_text(json.dumps(
        resultado, ensure_ascii=False, indent=2, default=str))
    man = manifesto(resultado, {
        "repo": MODEL_REPO, "arquivo": MODEL_FILE, "origem": origem,
        "bytes": modelo.stat().st_size,
        "sha256_esperado": MODEL_EXPECTED_SHA256,
        "elapsed_s": round(time.time() - t0, 1)}, dirty=False)
    (out / "evidence_manifest.json").write_text(json.dumps(
        man, ensure_ascii=False, indent=2, default=str))
    print(json.dumps({"verdict": resultado["verdict"],
                      "gate": resultado["gate"],
                      "agregado_tok_s": resultado["agregado_tok_s"],
                      "out": str(out)},
                     ensure_ascii=False, indent=2, default=str))
    return 0 if resultado["verdict"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
