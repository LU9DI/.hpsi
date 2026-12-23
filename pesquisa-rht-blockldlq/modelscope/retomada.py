# HPSI nova familia -- infraestrutura de retomada (21/12/2026).
# So infraestrutura: nao altera metodo (RHT+BlockLDLQ INT4), gate,
# janelas nem calibracao. O runtime T4 gratuito do Colab morreu 3x
# sem traceback (325-829s); esta camada faz cada fase sobreviver a
# desconexao:
# - JSON atomico (tmp + fsync + os.replace) p/ manifest/parcial;
# - artefato segmentado: cada segmento (magic/embed/camada/lm_head)
#   entra no manifest com offset, tamanho e SHA-256 apos flush+fsync;
#   na retomada os segmentos sao revalidados por hash em ordem e o
#   arquivo e truncado no fim do ultimo segmento valido (cauda
#   parcial de uma desconexao no meio da escrita e descartada);
# - sincronizacao generica de arquivos com retomada por arquivo
#   (tamanho conferido; copia via .part + rename atomico). O
#   snapshot de 29,6 GB NAO e sincronizado p/ o Drive (gratuito
#   de 15 GB): baixa local a cada sessao; Drive so guarda
#   artefato segmentado (~7,6 GB)+manifest+resultados.
# Puro stdlib: testavel localmente sem GPU/torch.
import hashlib
import json
import os
import shutil
from pathlib import Path

_CHUNK = 1 << 20


def _fsync_dir(path):
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass  # Drive FUSE pode nao suportar fsync de diretorio


def atomic_write_json(path, obj):
    """Escreve JSON de forma atomica: tmp no mesmo diretorio,
    fsync, os.replace. Nunca deixa JSON pela metade visivel."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    data = json.dumps(obj, indent=1, default=str).encode()
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)
    return path


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return default


def sha256_range(path, offset, length):
    h = hashlib.sha256()
    remaining = length
    with open(path, "rb") as f:
        f.seek(offset)
        while remaining > 0:
            chunk = f.read(min(_CHUNK, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    if remaining != 0:
        return None  # arquivo curto: segmento invalido
    return h.hexdigest()


class SegmentWriter:
    """File-like que hasheia tudo que escreve num segmento.

    Uso: w = SegmentWriter(f, offset); w.begin('layer3');
    write_quant_record(w, ...); seg = w.end()  # apos flush+fsync
    O manifest so registra o segmento depois de end(): se a sessao
    morrer no meio, o segmento nao existe no manifest e a cauda e
    truncada na retomada."""

    def __init__(self, f, offset):
        self._f = f
        self.offset = offset
        self._name = None
        self._hash = None
        self._length = 0

    def begin(self, name):
        assert self._name is None, "segmento anterior nao fechado"
        self._name = name
        self._hash = hashlib.sha256()
        self._length = 0
        self._start = self.offset
        return self

    def write(self, data):
        assert self._name is not None, "write fora de segmento"
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        self._f.write(data)
        self._hash.update(data)
        self._length += len(data)
        self.offset += len(data)
        return len(data)

    def flush(self):
        self._f.flush()

    def end(self):
        assert self._name is not None
        self._f.flush()
        os.fsync(self._f.fileno())
        seg = {"name": self._name, "offset": self._start,
               "length": self._length,
               "sha256": self._hash.hexdigest()}
        self._name = None
        self._hash = None
        return seg


def validate_segments(path, segments):
    """Revalida segmentos em ordem (offset contiguo, tamanho e
    SHA-256). Retorna (segmentos_validos, fim_do_ultimo_valido).
    Para no primeiro invalido: nada depois dele e confiavel."""
    path = Path(path)
    if not path.exists():
        return [], 0
    size = path.stat().st_size
    valid, expect = [], 0
    for seg in segments:
        if seg.get("offset") != expect:
            break
        end = expect + int(seg.get("length", -1))
        if end > size or end <= expect:
            break
        digest = sha256_range(path, expect, end - expect)
        if digest != seg.get("sha256"):
            break
        valid.append(seg)
        expect = end
    return valid, expect


def truncate_file(path, length):
    path = Path(path)
    if path.exists() and path.stat().st_size != length:
        with open(path, "r+b") as f:
            f.truncate(length)
            f.flush()
            os.fsync(f.fileno())


def file_ok(path, expected_size=None, expected_sha256=None):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if expected_sha256 is not None:
        if sha256_range(path, 0, path.stat().st_size) != expected_sha256:
            return False
    return True


def sync_files(src_dir, dst_dir, expected):
    """Copia src->dst so o que falta ou diverge, retomavel por
    arquivo: copia p/ '<nome>.part', confere tamanho (e SHA-256 se
    fornecido) e renomeia atomicamente. Arquivo ja valido no destino
    e pulado. expected: {nome: tamanho} ou {nome: (tamanho, sha)}.
    Retorna (copiados, pulados)."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied, skipped = [], []
    for name, spec in sorted(expected.items()):
        if isinstance(spec, (tuple, list)):
            size, sha = spec[0], (spec[1] if len(spec) > 1 else None)
        else:
            size, sha = spec, None
        dst = dst_dir / name
        if file_ok(dst, size, sha):
            skipped.append(name)
            continue
        src = src_dir / name
        assert file_ok(src, size, sha), \
            f"origem invalida/ausente: {src} (esperado {size} B)"
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")
        with open(src, "rb") as fin, open(part, "wb") as fout:
            shutil.copyfileobj(fin, fout, _CHUNK)
            fout.flush()
            os.fsync(fout.fileno())
        assert file_ok(part, size, sha), f"copia divergiu: {name}"
        os.replace(part, dst)
        _fsync_dir(dst.parent)
        copied.append(name)
    return copied, skipped


def iter_records(path, bits_per_code=4, group=128):
    """Registros do artefato HPSINF01 em ordem, sem carregar
    codigos: (nome, rows, cols, bits, kind, offset_dos_dados).
    kind 1 = quantizado (codigos+escalas fp16+sinais), 2 = cru BF16."""
    import math
    import struct
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"HPSINF01", magic
        while True:
            head = f.read(2)
            if not head:
                return
            (nlen,) = struct.unpack("<H", head)
            name = f.read(nlen).decode()
            rows, cols, bits, kind = struct.unpack("<IIBB", f.read(10))
            data_off = f.tell()
            if kind == 1:
                data_len = (math.ceil(rows * cols * bits_per_code / 8)
                            + rows * math.ceil(cols / group) * 2
                            + math.ceil(cols / 8))
            else:
                data_len = rows * 2
            yield name, rows, cols, bits, kind, data_off
            f.seek(data_off + data_len)
