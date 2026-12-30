"""Deterministic difficulty router: trivial -> small local, complex -> heavy.

Same input always yields the same route (no randomness, no model call).
Every decision carries its score and human-readable reasons so it can be
audited and thresholds tuned from data. Generic/public heuristics only.

Risk terms (security/deploy/production/...) only force the heavy model
when they appear in a clause that is actually a command: an imperative
action verb, a polite request ("pode fazer...?"), or a need/intent
statement ("preciso fazer...") in the same clause as the risk term.
Merely asking about a risky topic ("como funciona o deploy?", "qual
documento fala de deploy?", "resuma o documento de deploy") is an
informative mention worth +1, never an override on its own. Matching is
accent-insensitive, so "faca deploy em producao" works too.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

SMALL_LOCAL = "small_local"
HEAVY = "heavy"

HEAVY_THRESHOLD = 6  # score >= threshold routes to the heavy model
HUGE_CONTEXT_TOKENS = 8000  # approx tokens (chars/4)


def _normalize(text: str) -> str:
    """Lowercase + strip accents, for matching PT with/without accents."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


_COMPLEX_VERBS = (
    # PT (accent-free; matched against normalized text)
    "implemente", "implementar", "refatore", "refatorar", "projete",
    "projetar", "arquitetura", "otimize", "otimizar", "diagnostique",
    "investigue", "analise profundamente", "prove", "demonstre",
    "migracao", "migrar", "concorrencia", "race condition",
    # EN
    "implement", "refactor", "design", "architect", "optimize",
    "diagnose", "investigate", "prove", "migrate", "debug",
)
_RISK_TERMS = (
    "seguranca", "security", "criptografia", "cryptograph", "senha",
    "password", "producao", "production", "deploy", "juridic", "legal",
    "medic", "medical", "diagnostico clinico", "financeir", "financial",
    "pagamento", "payment", "vulnerabilidade", "vulnerability",
)
_TRIVIAL_OPENERS = (
    "o que e", "o que significa", "qual e", "quais sao", "traduza",
    "traducao", "resuma em uma frase", "what is", "translate",
    "defina", "liste", "list ",
)

# Distinctive PT imperative forms (formal -e/-a subjunctive-imperative).
# Informal forms that double as 3rd-person present ("executa", "roda")
# are deliberately excluded: "qual comando executa o deploy?" is a
# question, not a command.
_PT_IMPERATIVES = (
    "faca", "execute", "rode", "revise", "corrija", "altere", "mude",
    "apague", "delete", "remova", "crie", "configure", "instale",
    "atualize", "publique", "envie", "aplique", "implemente", "refatore",
    "otimize", "diagnostique", "investigue", "migre", "audite",
    "rotacione", "troque", "reinicie", "desligue", "ligue", "bloqueie",
    "libere", "aprove", "autorize", "assine", "pague", "transfira",
    "prescreva", "processe", "cobre", "reembolse", "cancele", "suspenda",
    "restaure", "reverta", "desative", "ative", "resete", "promova",
)
# EN base verbs double as nouns/present tense ("how does deploy work?"),
# so they only count as commands at the start of a clause (after an
# optional please/then/now/and) or after "and"/"then".
_EN_IMPERATIVES = (
    "deploy", "review", "fix", "delete", "remove", "run", "execute",
    "push", "merge", "rotate", "change", "update", "configure", "send",
    "publish", "apply", "create", "install", "restart", "block",
    "approve", "authorize", "sign", "pay", "transfer", "prescribe",
    "process", "charge", "refund", "cancel", "restore", "audit",
    "migrate", "implement", "refactor", "optimize", "diagnose",
    "investigate", "release", "ship", "rollback", "revert", "disable",
    "enable", "reset", "promote",
)
# PT infinitives of action verbs: commands when clause-initial (task
# list style) or after a request/need modal ("pode fazer", "preciso
# fazer"). Not after "como"/"para" ("como fazer deploy?" is informative).
_PT_ACTION_INFINITIVES = (
    "fazer", "executar", "rodar", "revisar", "corrigir", "alterar",
    "mudar", "apagar", "deletar", "remover", "criar", "configurar",
    "instalar", "atualizar", "publicar", "enviar", "aplicar",
    "implementar", "refatorar", "otimizar", "diagnosticar", "investigar",
    "migrar", "auditar", "rotacionar", "trocar", "reiniciar", "desligar",
    "ligar", "bloquear", "liberar", "aprovar", "autorizar", "assinar",
    "pagar", "transferir", "prescrever", "processar", "cobrar",
    "reembolsar", "cancelar", "suspender", "restaurar", "reverter",
    "desativar", "ativar", "resetar", "promover",
)
# Audit verbs count as commands only directly governing a risk term
# ("verifique a seguranca"), not when governing a question ("verifique
# qual documento fala de deploy").
_AUDIT_VERBS = ("verifique", "confira", "check", "verify")
# Informational imperatives never make a risk term a command by
# themselves ("resuma/explique/liste ... deploy").
_INFO_VERBS = (
    "resuma", "explique", "liste", "traduza", "descreva", "defina",
    "compare", "mostre", "diga", "conte", "apresente", "summarize",
    "explain", "list", "translate", "describe", "define", "compare",
    "show", "tell",
)
_INTERROGATIVE_STARTERS = (
    "como", "qual", "quais", "o que", "quando", "onde", "por que",
    "porque", "quem", "quanto", "quantos", "quantas", "em que",
    "de que forma", "devo", "how", "what", "when", "where", "why",
    "which", "who", "is it", "does", "do you know", "should i",
)

_CODE_FENCE = re.compile(r"```")
_STACK_TRACE = re.compile(r"(Traceback \(most recent call last\)|"
                          r"\bat [\w.$]+\([\w.]+:\d+\)|"
                          r'File "[^"]+", line \d+)')
_MATH = re.compile(r"[=<>≤≥∫∑√π]|\b\d+\s*[\+\-\*/\^]\s*\d+")
_FILE_REF = re.compile(r"[\w./-]+\.(py|js|ts|tsx|md|json|ya?ml|toml|sql|rs|go)\b")
_CONSTRAINT = re.compile(r"\b(sem|nao|nunca|apenas|somente|obrigatoriamente|"
                         r"without|never|only|must)\b")
_RISK_RE = re.compile(r"\b(" + "|".join(map(re.escape, _RISK_TERMS)) + r")")
_PT_IMP_RE = re.compile(r"\b(" + "|".join(_PT_IMPERATIVES) + r")\b")
_EN_IMP_RE = re.compile(
    r"(?:^\s*(?:please\s+|then\s+|now\s+|also\s+|first\s+)?"
    r"|,\s*(?:then\s+|please\s+|now\s+)"
    r"|\bthen\s+|\bplease\s+)"
    r"(" + "|".join(_EN_IMPERATIVES) + r")\b")
_INF = "(?:" + "|".join(_PT_ACTION_INFINITIVES) + ")"
_REQUEST_RE = re.compile(
    r"\b(?:voce\s+)?(?:pode|poderia|consegue|conseguiria)\s+"
    r"(?:me\s+|nos\s+)?(" + _INF + r")\b")
_NEED_RE = re.compile(
    r"\b(?:preciso|precisamos|precisa|quero|queremos|necessito|vou|"
    r"vamos|tem que|e necessario|necessario|need to|want to|"
    r"going to|must)\s+(?:que\s+(?:voce\s+)?)?(" + _INF + r"|"
    + "|".join(_EN_IMPERATIVES) + r")\b")
_INF_START_RE = re.compile(
    r"^\s*(?:por favor,?\s*)?(" + _INF + r")\b")
_AUDIT_RE = re.compile(
    r"\b(" + "|".join(_AUDIT_VERBS) + r")\s+"
    r"(?:o|a|os|as|the|isso|isto)?\s*(?:\w+\s+){0,2}?("
    + "|".join(map(re.escape, _RISK_TERMS)) + r")")
# "faca/crie/gere um resumo|lista|relatorio ... de deploy" asks for a
# document about the topic, not for the risky action itself.
_INFO_OBJECT_RE = re.compile(
    r"\b(?:faca|faz|crie|cria|gere|gera|escreva|make|create|write|"
    r"generate)\s+(?:um|uma|o|a|the|an)?\s*"
    r"(?:resumo|lista|traducao|explicacao|descricao|relatorio|texto|"
    r"summary|list|translation|explanation|description|report)\b")


def _clause_command(clause: str) -> str | None:
    """Command verb governing this clause, or None if not a command.

    `clause` is normalized (lowercase, accent-free). Informative
    questions ("como fazer deploy?") and informational imperatives
    ("resuma o documento de deploy") return None.
    """
    clause = _INFO_OBJECT_RE.sub("resuma", clause)
    stripped = clause.strip(" ,:")
    interrogative = any(stripped.startswith(s + " ")
                        or stripped == s
                        for s in _INTERROGATIVE_STARTERS)

    # Distinctive PT imperative anywhere in the clause is a command,
    # unless the clause is an interrogative ("qual comando...?" never
    # contains one grammatically, but stay conservative).
    if not interrogative:
        m = _PT_IMP_RE.search(clause)
        if m:
            return m.group(1)
        m = _EN_IMP_RE.search(clause)
        if m:
            return m.group(1)
        m = _AUDIT_RE.search(clause)
        if m:
            return m.group(1)
        m = _INF_START_RE.search(clause)
        if m:
            return m.group(1)

    # Polite request / need+infinitive, unless framed as how-to
    # ("pode me explicar como fazer deploy?", "preciso saber como...").
    for pattern in (_REQUEST_RE, _NEED_RE):
        m = pattern.search(clause)
        if m:
            before = clause[:m.start(1)]
            if interrogative or " como " in f" {before} " \
                    or " how " in f" {before} " \
                    or any(re.search(rf"\b{v}\b", before)
                           for v in _INFO_VERBS):
                continue
            return m.group(1)
    return None


def _risk_assessment(low: str) -> tuple[list[str], str | None]:
    """(risk terms found, command verb if a risk term is commanded).

    A risk term is commanded only if it shares a clause with a command;
    a command in another clause ("faca um resumo. o deploy...") or a
    bare mention does not trigger the override.
    """
    risks: list[str] = []
    command_verb: str | None = None
    for clause in re.split(r"[.!?;\n]+", low):
        clause_risks = _RISK_RE.findall(clause)
        if not clause_risks:
            continue
        for term in clause_risks:
            if term not in risks:
                risks.append(term)
        if command_verb is None:
            command_verb = _clause_command(clause)
    return risks, command_verb


@dataclass(frozen=True)
class Route:
    target: str          # SMALL_LOCAL or HEAVY
    score: int
    reasons: tuple[str, ...]
    approx_tokens: float


def route(prompt: str) -> Route:
    text = prompt.strip()
    low = _normalize(text)
    tokens = len(text) / 4.0  # labelled approximation: chars/4
    score = 0
    reasons: list[str] = []

    def add(points: int, why: str) -> None:
        nonlocal score
        score += points
        reasons.append(f"+{points} {why}")

    # Size
    if tokens > HUGE_CONTEXT_TOKENS:
        add(HEAVY_THRESHOLD, f"contexto enorme (~{tokens:.0f} tok aprox.)")
    elif tokens > 2000:
        add(3, f"contexto grande (~{tokens:.0f} tok aprox.)")
    elif tokens > 500:
        add(1, f"contexto médio (~{tokens:.0f} tok aprox.)")

    # Structure / content signals
    fences = len(_CODE_FENCE.findall(text)) // 2
    if fences:
        add(min(2 * fences, 4), f"{fences} bloco(s) de código")
    stack = bool(_STACK_TRACE.search(text))
    if stack:
        add(4, "stack trace presente")
    math_hits = len(_MATH.findall(text))
    if math_hits >= 5:
        add(2, f"notação matemática densa ({math_hits} símbolos)")
    file_refs = {m.group(0) for m in _FILE_REF.finditer(text)}
    if len(file_refs) >= 3:
        add(2, f"{len(file_refs)} arquivos citados")
    elif file_refs:
        add(1, f"{len(file_refs)} arquivo(s) citado(s)")

    verbs = [v for v in _COMPLEX_VERBS if v in low]
    if verbs:
        add(min(2 * len(verbs), 6), f"verbos complexos: {', '.join(verbs[:4])}")

    questions = text.count("?")
    if questions >= 3:
        add(2, f"{questions} perguntas no mesmo pedido")
    constraints = len(_CONSTRAINT.findall(low))
    if constraints >= 4:
        add(2, f"{constraints} restrições explícitas")
    elif constraints >= 2:
        add(1, f"{constraints} restrições explícitas")

    # Risk override: heavy only when the risk term is commanded
    # (imperative/request/need in the same clause). A merely
    # informative question or mention about a risky topic is +1.
    risks, command_verb = _risk_assessment(low)
    if risks and command_verb:
        add(HEAVY_THRESHOLD,
            f"risco com comando ({command_verb}): {', '.join(risks[:3])}")
    elif risks:
        add(1, "termo de risco sem comando (pergunta informativa/menção): "
               f"{', '.join(risks[:3])}")

    # Trivial shape: short definitional/list/translate ask, no code.
    # Never caps a commanded risk or a stack trace back to small.
    if (tokens <= 60 and not fences and not stack and not command_verb
            and any(low.startswith(o) for o in _TRIVIAL_OPENERS)):
        score = min(score, 1)
        reasons.append("formato trivial (curto, definicional) -> teto 1")

    target = HEAVY if score >= HEAVY_THRESHOLD else SMALL_LOCAL
    if not reasons:
        reasons.append("sem sinais de complexidade")
    return Route(target=target, score=score, reasons=tuple(reasons),
                 approx_tokens=tokens)
