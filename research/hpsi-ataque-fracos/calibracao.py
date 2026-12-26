#!/usr/bin/env python3
"""Desenho da calibracao ampliada (Gemini multi-dominio + GPT 256-512).

O v5 usou 4 sequencias x 2048 = 8.192 tokens de um unico dominio:
Hessiano do down_proj (in=13.824) necessariamente rank-deficiente.
Desenho pre-registrado desta rodada:

  - Primario: 256 sequencias x 2048 = 524.288 tokens (64x o v5),
    224 para o Hessiano + 32 held-out estratificadas para selecionar
    damp/clip/act-order SEM tocar nas janelas de avaliacao.
  - Escalacao: 512 sequencias so se o gatilho de instabilidade do
    Hessiano (split-half) disparar na fatia; senao 256 e o teto
    (preserva a cota Kaggle de 30 h).
  - Multi-dominio com cotas fixas (abaixo), fontes congeladas por
    manifesto com sha256 ANTES da GPU; fonte indisponivel nao e
    substituida em silencio — o braco nao roda.
  - Descontaminacao: qualquer sequencia com 13-grama exata em comum
    com as 4 janelas de avaliacao e rejeitada; duplicatas exatas
    dentro da calibracao tambem. Sequencia = trecho unico de documento
    (sem empacotar documentos distintos na mesma sequencia).
"""
import hashlib
import numpy as np

SEQ = 2048
# Cotas primarias (256) e held-out dentro delas (32 = 1/8 de cada).
COTAS_256 = {
    "wikitext_train": 64,      # mesmo dominio do eval, split disjunto
    "en_geral": 64,            # livros/web EN (conhecimento geral)
    "pt_geral": 32,            # portugues (uso real do o mantenedor/produtos)
    "codigo": 32,
    "matematica_ciencia": 32,
    "dialogo_instrucao": 32,
}
assert sum(COTAS_256.values()) == 256
assert all(v % 8 == 0 for v in COTAS_256.values())
COTAS_512 = {k: 2 * v for k, v in COTAS_256.items()}
NGRAM_DESCONTAM = 13
SEED = 20261225


def sha_tokens(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def _ngramas(ids, n):
    ids = [int(x) for x in ids]
    return {tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)}


def validar_manifesto(sequencias, ids_eval, n_total=256, seq_len=SEQ,
                      ngram=NGRAM_DESCONTAM):
    """sequencias: lista de dicts {dominio, ids, fonte, licenca}.
    Retorna (ok, erros). Fail-closed: qualquer erro reprova o manifesto
    inteiro antes de gastar GPU."""
    cotas = COTAS_256 if n_total == 256 else COTAS_512
    erros = []
    if len(sequencias) != n_total:
        erros.append(f"n_sequencias {len(sequencias)} != {n_total}")
    contagem = {}
    hashes = set()
    proibidos = set()
    for janela in ids_eval:
        proibidos |= _ngramas(janela, ngram)
    for i, s in enumerate(sequencias):
        dom = s.get("dominio")
        contagem[dom] = contagem.get(dom, 0) + 1
        ids = s.get("ids", [])
        if len(ids) != seq_len:
            erros.append(f"seq {i}: len {len(ids)} != {seq_len}")
            continue
        if not s.get("fonte") or not s.get("licenca"):
            erros.append(f"seq {i}: fonte/licenca ausente")
        h = sha_tokens(ids)
        if h in hashes:
            erros.append(f"seq {i}: duplicata exata")
        hashes.add(h)
        if _ngramas(ids, ngram) & proibidos:
            erros.append(f"seq {i}: contaminada (13-grama do eval)")
    for dom, cota in cotas.items():
        if contagem.get(dom, 0) != cota:
            erros.append(f"dominio {dom}: {contagem.get(dom, 0)} != cota {cota}")
    extras = set(contagem) - set(cotas)
    if extras:
        erros.append(f"dominios fora da cota: {sorted(extras)}")
    return (len(erros) == 0), erros


def dividir_hessiano_heldout(sequencias, seed=SEED):
    """Split estratificado deterministico: 1/8 de cada dominio vai para
    held-out (selecao de hiperparametros), resto para o Hessiano."""
    rng = np.random.default_rng(seed)
    por_dominio = {}
    for i, s in enumerate(sequencias):
        por_dominio.setdefault(s["dominio"], []).append(i)
    idx_h, idx_v = [], []
    for dom in sorted(por_dominio):
        idx = np.array(por_dominio[dom])
        rng.shuffle(idx)
        n_v = len(idx) // 8
        idx_v.extend(idx[:n_v].tolist())
        idx_h.extend(idx[n_v:].tolist())
    return sorted(idx_h), sorted(idx_v)


def acumular_hessiano(X, chunk=8192):
    """H = X^T X / n em chunks (equivalente ao direto; e o que a celula
    GPU faz por projecao sem materializar X inteiro)."""
    X = np.asarray(X, dtype=np.float32)
    H = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    for i in range(0, X.shape[0], chunk):
        c = X[i:i + chunk].astype(np.float64)
        H += c.T @ c
    return (H / X.shape[0]).astype(np.float32)


def gatilho_escalacao_512(proxy_metade_a_em_b, proxy_metade_b_em_a,
                          limiar=0.20):
    """Instabilidade split-half: quantizar com H de uma metade e medir
    o proxy na outra (e vice-versa). Se a razao entre os dois proxies
    cruzados desviar mais que `limiar` de 1, o Hessiano de 256 ainda
    nao estabilizou e a escalacao para 512 esta autorizada (uma vez,
    dentro do teto de orcamento)."""
    if proxy_metade_a_em_b <= 0 or proxy_metade_b_em_a <= 0:
        raise ValueError("proxy split-half invalido")
    razao = proxy_metade_a_em_b / proxy_metade_b_em_a
    return bool(abs(razao - 1.0) > limiar), razao


def selecionar_hiper(candidatos):
    """candidatos: lista de dicts {nome, proxy_heldout}. Escolhe o menor
    proxy held-out; desempate deterministico pelo nome. NUNCA usa PPL
    das janelas de avaliacao para selecionar."""
    assert candidatos
    return min(candidatos, key=lambda c: (c["proxy_heldout"], c["nome"]))
