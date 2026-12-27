"""Painel de metricas HPSI: qualidade+memoria+tokens+latencia, sempre juntos.
Regra: ganho sintetico nao e ganho real; toda metrica carrega hardware e protocolo."""
from dataclasses import dataclass, asdict
import time, resource

@dataclass
class Painel:
    modelo: str; hardware: str; protocolo: str
    ppl_delta_pct: float|None=None; ttft_ms: float|None=None
    prefill_tok_s: float|None=None; decode_tok_s: float|None=None
    tokens_uteis_tarefa: float|None=None; latencia_total_ms: float|None=None
    memoria_max_mb: float|None=None; energia_por_token_j: float|None=None
    compressao_x: float|None=None
    def gate(self):
        ok_ppl = self.ppl_delta_pct is not None and self.ppl_delta_pct<=5.0
        ok_comp = self.compressao_x is not None and self.compressao_x>=3.50
        return {"ppl_ok":ok_ppl,"compressao_ok":ok_comp,"gate":ok_ppl and ok_comp,
                "velocidade_medida": self.decode_tok_s is not None}
    def dict(self): return {**asdict(self),"gate":self.gate()}

def rss_mb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
def cronometra(fn, reps=5):
    melhor=1e18; r=None
    for _ in range(reps):
        t=time.perf_counter(); r=fn(); melhor=min(melhor,time.perf_counter()-t)
    return r, melhor
