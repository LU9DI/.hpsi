#!/usr/bin/env python3
"""Kernel direto OWQ 0,5% + RVQ hier4: matvec sem materializar denso.

decode_owq() reconstrói W denso (rows x cols FP32) — serve p/ medir
proxy/PPL, não p/ inferência. Aqui y = W_rec @ x é calculado direto do
artefato, dense=0:

  W_rec = base RVQ com colunas salientes sobrescritas exatas (BF16),
  base  = RHT_inv(Wr_q),  RHT ortogonal bloco-256 + sinais.
  => y  = Wr_q @ RHT(x com salientes zeradas) + sal_vals @ x[sal_ids]
     (zerar as salientes antes da RHT: a base contribui só com as
     colunas não-salientes; as salientes entram exatas no 2º termo.
     Vale p/ override, residual e hier4 — mesmo decode_owq.)

Wr_q @ x_rot via LUT por token: LUT[s][v][e] = <codebook[s][e],
x_rot[8v:8v+8]>; y[r] = sum_bloco32 escala_hier4[r][bloco] *
sum_{v no bloco} sum_s LUT[s][v][idx[r][v][s]]. Escalas lidas dos
nibbles empacotados (sem expandir p/ FP32 rows x blocos), salientes
lidas em BF16. Runtime além do artefato: índices reempacotados
(rows, vetores, 4) com os MESMOS bytes (o chamador pode soltar o
artefato original), codebooks FP32 (32 KB/matriz), row_rms FP32
(4 B/linha), LUT transitória 4*(cols/8)*256 FP32 (2,6 MB p/ cols
5120; 7,1 MB p/ 13824). Nenhum array rows x cols.

Dois caminhos, mesmo resultado (tolerância FP32):
- matvec_numpy: referência vetorizada, gather por chunk de linhas.
- matvec_c: kernel_direto.c via ctypes/OpenMP, LUT construída em C
  vetorizado (matmul skinny do BLAS mediu ~5 ms/matriz nesta VM) +
  gather escalar na LUT. matvec_c_cb: variante sem LUT (soma vetores
  de codebook + dot); bench mede as duas e reporta. build_c compila
  com gcc -O3 -march=native p/ libkernel_direto.so. Batch>1 = loop
  de tokens (decode); prefill não é o alvo desta medição.
"""
import ctypes, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smoke_codebook as sc
import gate_owq as g

FACTORS = (2.0 ** ((np.arange(15) - 7) * 0.2)).astype(np.float32)
_HERE = os.path.dirname(os.path.abspath(__file__))
_C_LIB = None


def prepare(art, signs):
    """Artefato gate_owq -> estrutura runtime do kernel (dense=0)."""
    rows, cols = (int(v) for v in art["shape"])
    if cols % 256 or cols % 64:
        raise ValueError(f"cols {cols}: exige múltiplo de 256 (RHT) e 64")
    vpr, blocks = cols // 8, cols // 32
    idx = np.asarray(art["indices"])
    if idx.shape != (4, rows * vpr) or idx.dtype != np.uint8:
        raise ValueError(f"indices {idx.shape} {idx.dtype} != (4,{rows*vpr}) uint8")
    nib = np.asarray(art["razao_hier4_nibbles"])
    if nib.shape != (rows, blocks // 2):
        raise ValueError(f"nibbles {nib.shape} != {(rows, blocks // 2)}")
    sal_ids = np.asarray(art["sal_ids"]).astype(np.int64)
    sal_vals = np.asarray(art["sal_vals_bf16"])
    if sal_vals.shape != (rows, len(sal_ids)):
        raise ValueError(f"sal_vals {sal_vals.shape} != {(rows, len(sal_ids))}")
    if len(sal_ids) and (sal_ids.min() < 0 or sal_ids.max() >= cols
                         or len(np.unique(sal_ids)) != len(sal_ids)):
        raise ValueError("sal_ids fora da faixa ou duplicados")
    signs = np.asarray(signs, dtype=np.float32)
    if signs.shape != (cols,):
        raise ValueError(f"signs {signs.shape} != {(cols,)}")
    prep = {
        "shape": (rows, cols), "mode": art.get("mode", "?"),
        # reempacota (4, rows*vpr) -> (rows, vpr, 4): mesmos bytes,
        # 4 índices do vetor contíguos p/ o gather em C.
        "indices_packed": np.ascontiguousarray(
            idx.reshape(4, rows, vpr).transpose(1, 2, 0)),
        "nibbles": np.ascontiguousarray(nib),
        "row_rms": np.ascontiguousarray(
            art["row_rms_fp16"].astype(np.float32)),
        "codebooks": np.ascontiguousarray(
            art["codebooks_fp16"].astype(np.float32)),  # (4,256,8)
        "codebooks_t": np.ascontiguousarray(
            art["codebooks_fp16"].astype(np.float32)
            .transpose(0, 2, 1)),                       # (4,8,256) LUT em C
        "sal_ids": sal_ids,
        "sal_vals_bf16": np.ascontiguousarray(sal_vals),
        "signs": signs,
        "artifact_bytes": g.artifact_bytes(art),
        "dense_weight_bytes": 0,
    }
    prep["runtime_bytes"] = int(sum(
        v.nbytes for v in prep.values() if isinstance(v, np.ndarray)))
    prep["lut_bytes"] = int(4 * vpr * 256 * 4)
    return prep


def _x_rot(prep, x):
    """x (cols,) -> (x_rot RHT com salientes zeradas, x_sal (k,))."""
    rows, cols = prep["shape"]
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (cols,):
        raise ValueError(f"x {x.shape} != {(cols,)}")
    x_sal = x[prep["sal_ids"]].copy()
    xz = x.copy()
    xz[prep["sal_ids"]] = 0.0
    return sc.rht(xz, prep["signs"]), x_sal


def _lut(prep, x):
    """x (cols,) -> (lut (4,vpr,256) FP32, x_sal (k,)). Inclui RHT."""
    rows, cols = prep["shape"]
    x_rot, x_sal = _x_rot(prep, x)
    seg = x_rot.reshape(cols // 8, 8)                    # (vpr,8)
    books = prep["codebooks"].reshape(4 * 256, 8)
    lut = (books @ seg.T).reshape(4, 256, cols // 8)     # (s,e,v)
    return np.ascontiguousarray(lut.transpose(0, 2, 1)), x_sal


def matvec_numpy(prep, x, row_chunk=256, stats=None):
    rows, cols = prep["shape"]
    vpr, blocks = cols // 8, cols // 32
    lut, x_sal = _lut(prep, x)
    col_idx = np.arange(vpr)
    y = np.empty(rows, np.float32)
    max_temp = lut.size
    for r0 in range(0, rows, row_chunk):
        r1 = min(r0 + row_chunk, rows)
        acc = np.zeros((r1 - r0, vpr), np.float32)
        packed = prep["indices_packed"][r0:r1]           # (chunk,vpr,4)
        for s in range(4):
            acc += lut[s][col_idx[None, :], packed[:, :, s]]
        nib = prep["nibbles"][r0:r1]
        q = np.empty((r1 - r0, blocks), np.uint8)
        q[:, 0::2] = nib & 0x0F
        q[:, 1::2] = nib >> 4
        scales = prep["row_rms"][r0:r1, None] * FACTORS[q]
        y[r0:r1] = (acc.reshape(r1 - r0, blocks, 4).sum(2)
                    * scales).sum(1)
        if len(x_sal):
            y[r0:r1] += g._from_bf16(
                prep["sal_vals_bf16"][r0:r1]) @ x_sal
        max_temp = max(max_temp, acc.size, scales.size)
    if stats is not None:
        stats.update(dense_weight_elements=0, dense_weight_bytes=0,
                     max_temp_elements=int(max_temp),
                     lut_elements=int(lut.size))
    return y


def build_c(out_path=None):
    """Compila kernel_direto.c -> .so (gcc/clang, OpenMP se houver)."""
    # lib*.so: "kernel_direto.so" sombrearia o módulo Python homônimo
    out_path = out_path or os.path.join(_HERE, "libkernel_direto.so")
    src = os.path.join(_HERE, "kernel_direto.c")
    for cc in ("gcc", "cc", "clang"):
        cmd = [cc, "-O3", "-march=native", "-fopenmp", "-shared",
               "-fPIC", src, "-o", out_path]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            return out_path
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    raise RuntimeError("sem compilador C funcional (gcc/cc/clang + OpenMP)")


def _load_c(path=None):
    global _C_LIB
    if _C_LIB is None:
        lib = ctypes.CDLL(path or build_c())
        lib.owq_rvq_matvec.restype = None
        # contagem exata de ponteiros das chamadas abaixo (8 e 9):
        # argtypes menor que a chamada desalinhava os argumentos via
        # ctypes e segfaultava no CI (exit -11), passando local por sorte.
        lib.owq_rvq_matvec.argtypes = [ctypes.c_void_p] * 8 + \
            [ctypes.c_int] * 4
        lib.owq_rvq_matvec_cb.restype = None
        lib.owq_rvq_matvec_cb.argtypes = [ctypes.c_void_p] * 9 + \
            [ctypes.c_int] * 4
        lib.owq_build_lut.restype = None
        lib.owq_build_lut.argtypes = [ctypes.c_void_p] * 3 + \
            [ctypes.c_int] * 2
        _C_LIB = lib
    return _C_LIB


def matvec_c(prep, x, threads=0, lib_path=None, stats=None):
    rows, cols = prep["shape"]
    x_rot, x_sal = _x_rot(prep, x)
    lut = np.empty((4, cols // 8, 256), np.float32)
    y = np.empty(rows, np.float32)
    lib = _load_c(lib_path)
    lib.owq_build_lut(prep["codebooks_t"].ctypes.data,
                      np.ascontiguousarray(x_rot).ctypes.data,
                      lut.ctypes.data, cols // 8, int(threads))
    lib.owq_rvq_matvec(
        prep["indices_packed"].ctypes.data, prep["nibbles"].ctypes.data,
        prep["row_rms"].ctypes.data, FACTORS.ctypes.data, lut.ctypes.data,
        prep["sal_vals_bf16"].ctypes.data,
        np.ascontiguousarray(x_sal).ctypes.data, y.ctypes.data,
        rows, cols, len(x_sal), int(threads))
    if stats is not None:
        stats.update(dense_weight_elements=0, dense_weight_bytes=0,
                     max_temp_elements=int(lut.size),
                     lut_elements=int(lut.size))
    return y


def matvec_c_cb(prep, x, threads=0, lib_path=None, stats=None):
    """Variante C codebook-dot (sem LUT): soma vetores de codebook e
    faz dot com x_rot. Mesmo resultado; bench decide qual é mais
    rápida nesta CPU."""
    rows, cols = prep["shape"]
    x_rot, x_sal = _x_rot(prep, x)
    y = np.empty(rows, np.float32)
    lib = _load_c(lib_path)
    lib.owq_rvq_matvec_cb(
        prep["indices_packed"].ctypes.data, prep["nibbles"].ctypes.data,
        prep["row_rms"].ctypes.data, FACTORS.ctypes.data,
        prep["codebooks"].ctypes.data,
        np.ascontiguousarray(x_rot).ctypes.data,
        prep["sal_vals_bf16"].ctypes.data,
        np.ascontiguousarray(x_sal).ctypes.data, y.ctypes.data,
        rows, cols, len(x_sal), int(threads))
    if stats is not None:
        stats.update(dense_weight_elements=0, dense_weight_bytes=0,
                     max_temp_elements=int(cols), lut_elements=0)
    return y


def matmul_direct(prep, X, backend="numpy", threads=0):
    """Y = X @ W_rec.T p/ X (tokens, cols). Loop de tokens (decode);
    não é kernel de prefill."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != prep["shape"][1]:
        raise ValueError(f"X {X.shape} incompatível com {prep['shape']}")
    fn = (lambda x: matvec_c(prep, x, threads)) if backend == "c" \
        else (lambda x: matvec_numpy(prep, x))
    if len(X) == 0:
        return np.empty((0, prep["shape"][0]), np.float32)
    return np.stack([fn(x) for x in X])
