"""Подготовка текстовых представлений статического каталога."""
from __future__ import annotations

import hashlib
import html
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from html.parser import HTMLParser
from typing import Any, Iterator

import numpy as np
import pandas as pd

VARIANTS = ("tfidf", "e5_title", "e5_128", "e5_256", "e5_512")
LIMITS = dict(e5_title=64, e5_128=128, e5_256=256, e5_512=512)
MODEL = "intfloat/multilingual-e5-small"
BLOCK = 1024
VERSION = 1


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _key(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def _json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _versions(*names: str) -> dict:
    result = {"python": sys.version.split()[0]}
    for name in names:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def _root(cache_dir: Path) -> Path:
    root = Path(cache_dir).resolve() / "content"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _worker(module: str, action: str, work_dir: Path, cache_dir: Path, params: dict) -> Any:
    """Выполнить тяжёлую операцию в отдельном интерпретаторе."""
    work_dir, cache_dir = Path(work_dir).resolve(), Path(cache_dir).resolve()
    root = _root(cache_dir)
    with tempfile.TemporaryDirectory(prefix="worker-", dir=root) as tmp:
        job = Path(tmp) / "job.json"
        out = Path(tmp) / "result.json"
        log = root / f"{action}-{time.time_ns()}.log"
        _json(job, dict(action=action, work_dir=str(work_dir), cache_dir=str(cache_dir),
                        params=params, out=str(out)))
        # Файлы модулей находятся в hw2/models; не зависим от cwd ноутбука.
        cwd = Path(__file__).resolve().parent.parent
        cmd = [sys.executable, "-u", "-X", "faulthandler", "-m", module, str(job)]
        tail: list[str] = []
        with log.open("w", encoding="utf-8") as f:
            env = os.environ.copy()
            env.update(TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    encoding="utf-8", errors="replace")
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    f.write(line)
                    f.flush()
                    tail = (tail + [line])[-30:]
                code = proc.wait()
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
            finally:
                if proc.stdout:
                    proc.stdout.close()
        if code or not out.exists():
            raise RuntimeError(f"Этап {action}: код завершения {code}; журнал {log}\n" + "".join(tail))
        return _read(out)


class _HTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in ("script", "style"):
            self.hidden += 1
        elif not self.hidden and tag in ("p", "br", "div", "li", "tr", "section", "h1", "h2", "h3"):
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self.hidden = max(0, self.hidden - 1)
        elif not self.hidden and tag in ("p", "div", "li", "tr", "section", "h1", "h2", "h3"):
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def _clean(value: str | None) -> str:
    parser = _HTML()
    parser.feed(html.unescape(value or ""))
    parser.close()
    return re.sub(r"\s+", " ", "".join(parser.parts)).strip()


def _catalog(path: Path, db: sqlite3.Connection) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    source = pq.ParquetFile(path)
    schema = source.schema_arrow
    if schema.field("item_id").type != pa.int64():
        raise TypeError("items.item_id должен иметь тип int64")
    for col in ("title", "content"):
        t = schema.field(col).type
        if not (pa.types.is_string(t) or pa.types.is_large_string(t)):
            raise TypeError(f"items.{col} должен иметь строковый тип")
    db.execute("CREATE TABLE catalog(id INTEGER PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL)")
    stats = dict(n_catalog=0, n_empty_title=0, n_empty_content=0, n_empty_both=0,
                 n_title_body=0, clean_examples=[])
    for batch in source.iter_batches(batch_size=BLOCK, columns=["item_id", "title", "content"]):
        rows = []
        ids, titles, bodies = (batch.column(i).to_pylist() for i in range(3))
        for i, t, b in zip(ids, titles, bodies):
            if i is None:
                raise ValueError("Пустой item_id")
            t, b = _clean(t), _clean(b)
            rows.append((i, t, b))
            stats["n_catalog"] += 1
            stats["n_empty_title"] += int(not t)
            stats["n_empty_content"] += int(not b)
            stats["n_empty_both"] += int(not t and not b)
            stats["n_title_body"] += int(bool(t and b))
            if (t or b) and len(stats["clean_examples"]) < 5:
                stats["clean_examples"].append(dict(item_id=i, title=t[:160], content=b[:240]))
        try:
            db.executemany("INSERT INTO catalog VALUES (?,?,?)", rows)
        except sqlite3.IntegrityError as e:
            raise ValueError("items содержит повторяющиеся item_id") from e
        db.commit()
    print("Каталог:", {k: v for k, v in stats.items() if k != "clean_examples"}, flush=True)
    return stats


def _eligible(db: sqlite3.Connection, variant: str) -> np.ndarray:
    where = "title != ''" if variant == "e5_title" else "title != '' OR body != ''"
    return np.fromiter((r[0] for r in db.execute(f"SELECT id FROM catalog WHERE {where} ORDER BY id")),
                       dtype=np.int64)


def _text(title: str, body: str, variant: str) -> str:
    if variant == "tfidf":
        return (title + "\n" + " ".join(body.split(None, 2000)[:2000])).strip()
    return "query: " + (title if variant == "e5_title" else (title + "\n" + body).strip())


def _texts(db: sqlite3.Connection, ids: np.ndarray, variant: str) -> Iterator[str]:
    for i in ids:
        t, b = db.execute("SELECT title,body FROM catalog WHERE id=?", (int(i),)).fetchone()
        yield _text(t, b, variant)


def _snapshot(model_path: str, revision: str | None) -> tuple[str, dict]:
    path = Path(model_path).expanduser()
    if path.is_dir():
        path = path.resolve()
        files = {str(p.relative_to(path)): _hash(p) for p in sorted(path.rglob("*")) if p.is_file()}
        fingerprint = _key(files)
        return str(path), dict(model=str(path), model_revision=fingerprint, tokenizer_revision=fingerprint)
    from huggingface_hub import snapshot_download
    kwargs = dict(repo_id=model_path, revision=revision, allow_patterns=[
        "*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"])
    try:
        local = snapshot_download(**kwargs, local_files_only=True)
        if not (Path(local) / "tokenizer.json").exists() or not (Path(local) / "config.json").exists() or not (Path(local) / "tokenizer_config.json").exists() or not (
                list(Path(local).glob("*.safetensors"))):
            raise FileNotFoundError("Неполный локальный snapshot")
    except Exception:
        local = snapshot_download(**kwargs)
    commit = Path(local).name
    return local, dict(model=model_path, model_revision=commit, tokenizer_revision=commit)


def _device(requested: str) -> str:
    import torch
    if requested not in ("auto", "cpu", "mps"):
        raise ValueError("device: auto, cpu или mps")
    available = torch.backends.mps.is_available()
    if requested == "mps" and not available:
        raise RuntimeError("MPS недоступен в данной среде")
    return "mps" if available and requested != "cpu" else "cpu"


def _sync(device: str) -> None:
    if device == "mps":
        import torch
        torch.mps.synchronize()


def _oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("out of memory" in message or "mps backend out of memory" in message
                                              or "can't allocate memory" in message)


def _mps_failure(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return _oom(exc) or isinstance(exc, (RuntimeError, NotImplementedError)) and (
        "mps" in msg and any(s in msg for s in ("not implemented", "not supported", "not available", "unsupported")))


def _encoder(path: str, device: str) -> tuple[Any, Any, float]:
    from transformers import AutoModel, AutoTokenizer
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)
    tokenizer.truncation_side = "right"
    model = AutoModel.from_pretrained(path, trust_remote_code=False, local_files_only=True, use_safetensors=True)
    model = model.to(device).eval()
    _sync(device)
    return tokenizer, model, time.perf_counter() - start


def _encode(texts: list[str], tokenizer: Any, model: Any, device: str,
            limit: int, batch_size: int) -> tuple[np.ndarray, int]:
    import torch
    import torch.nn.functional as F
    out = np.empty((len(texts), 384), dtype=np.float32)
    pos = 0
    while pos < len(texts):
        size = min(batch_size, len(texts) - pos)
        try:
            inputs = tokenizer(texts[pos:pos + size], padding=True, truncation=True,
                               max_length=limit, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                hidden = model(**inputs).last_hidden_state.float()
                mask = inputs["attention_mask"].unsqueeze(-1).bool()
                pooled = hidden.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                norms = torch.linalg.vector_norm(pooled, dim=1)
                if not torch.isfinite(pooled).all() or not torch.isfinite(norms).all() or (norms <= 0).any():
                    raise ValueError("E5: неконечный или нулевой вектор")
                values = F.normalize(pooled, p=2, dim=1).cpu().numpy()
            if values.shape != (size, 384):
                raise ValueError(f"E5: неверная размерность {values.shape}")
            out[pos:pos + size] = values
            pos += size
        except RuntimeError as exc:
            if not _oom(exc) or size <= 1:
                raise
            batch_size = max(1, size // 2)
            print(f"OOM: повтор блока, batch_size={batch_size}", flush=True)
            # Ссылки на тензоры предыдущей попытки освобождаются перед повтором.
            inputs = hidden = mask = pooled = norms = values = None
            if device == "mps":
                torch.mps.empty_cache()
    return out, batch_size


def _save_array(path: Path, data: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, data, allow_pickle=False)
    os.replace(tmp, path)


def _block_paths(folder: Path, i: int, sparse: bool) -> tuple[Path, Path, Path]:
    stem = folder / f"block-{i:07d}"
    return stem.with_suffix(".ids.npy"), stem.with_suffix(".npz" if sparse else ".npy"), stem.with_suffix(".json")


def _block_ok(paths: tuple[Path, Path, Path], ids: np.ndarray) -> bool:
    a, b, meta = paths
    try:
        rec = _read(meta)
        return (rec["ids"] == _hash(a) and rec["vectors"] == _hash(b)
                and np.array_equal(np.load(a, allow_pickle=False), ids))
    except (OSError, ValueError, KeyError):
        return False


def _commit(paths: tuple[Path, Path, Path], ids: np.ndarray, vectors: Any,
            sparse: bool, batch_size: int, encode_seconds: float = 0.0) -> None:
    a, b, meta = paths
    _save_array(a, ids)
    if sparse:
        from scipy.sparse import save_npz
        tmp = b.with_suffix(".tmp.npz")
        save_npz(tmp, vectors)
        os.replace(tmp, b)
    else:
        _save_array(b, vectors)
    _json(meta, dict(ids=_hash(a), vectors=_hash(b), batch_size=batch_size, encode_seconds=encode_seconds))


def _ready(folder: Path) -> dict | None:
    try:
        info = _read(folder / "info.json")
        required = {"item_ids.npy", "vectors.npz" if info["variant"] == "tfidf" else "vectors.npy"}
        if (info["key"] == folder.name and required.issubset(info["checksums"])
                and all(_hash(folder / f) == checksum for f, checksum in info["checksums"].items())):
            return info
    except (OSError, ValueError, KeyError):
        pass
    return None


def _prepare_impl(work_dir: Path, cache_dir: Path, *, variant: str, device: str,
                  batch_size: int, revision: str | None, force: bool,
                  model_path: str, min_df: int | float, max_df: int | float) -> dict:
    if variant not in VARIANTS or batch_size < 1 or device not in ("auto", "cpu", "mps"):
        raise ValueError("Неверный variant или batch_size")
    sparse = variant == "tfidf"
    model_info: dict = {}
    snapshot = None
    actual = "cpu"
    params = dict(lowercase=True, ngram_range=[1, 1], sublinear_tf=True, min_df=min_df,
                  max_df=max_df, max_features=100000, norm="l2", dtype="float32",
                  content_words=2000) if sparse else dict(max_length=LIMITS[variant], prefix="query: ",
                                                          pooling="masked_mean_l2", batch_size=batch_size)
    if not sparse:
        actual = _device(device)
        snapshot, model_info = _snapshot(model_path, revision)
    base = dict(items_sha256=_hash(work_dir / "items.parquet"), variant=variant,
                preprocessing_version=VERSION, implementation_sha256=_hash(Path(__file__)), parameters=params, **model_info,
                versions=_versions("numpy", "pandas", "pyarrow", "scipy",
                    *("scikit-learn",) if sparse else ("torch", "transformers", "huggingface-hub")))
    root = _root(cache_dir)
    while True:
        config = dict(base, device=actual)
        key = _key(config)
        folder = root / "representations" / key
        if force and folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        ready = _ready(folder)
        if ready is not None:
            return dict(ready, cache_hit=True)
        try:
            return _build(work_dir, folder, config, key, snapshot, batch_size)
        except (RuntimeError, NotImplementedError) as exc:
            if sparse or device != "auto" or actual != "mps" or not _mps_failure(exc):
                raise
            print(f"MPS недоступен для кодирования: {exc}; весь вариант пересчитывается на CPU", flush=True)
            actual = "cpu"
        # Не удерживаем traceback и модель MPS при CPU restart.
        import gc
        gc.collect()


def _build(work_dir: Path, folder: Path, config: dict, key: str,
           snapshot: str | None, batch_size: int) -> dict:
    variant = config["variant"]
    sparse = variant == "tfidf"
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="catalog-", dir=folder) as tmp:
        with sqlite3.connect(Path(tmp) / "catalog.sqlite") as db:
            stats = _catalog(work_dir / "items.parquet", db)
            ids = _eligible(db, variant)
            if not len(ids):
                raise ValueError("Нет статей с пригодным текстом")
            if sparse:
                from sklearn.feature_extraction.text import TfidfVectorizer
                from scipy import sparse as sp
                params = config["parameters"].copy()
                params.pop("content_words")
                params["ngram_range"] = tuple(params["ngram_range"])
                params["dtype"] = np.float32
                vectorizer = TfidfVectorizer(**params)
                fit_start = time.perf_counter()
                try:
                    vectorizer.fit(_texts(db, ids, variant))
                except ValueError as exc:
                    raise ValueError(f"TF-IDF: пустой словарь или несовместимые пороги: {exc}") from exc
                fit_seconds = time.perf_counter() - fit_start
                dim = len(vectorizer.vocabulary_)
                # Сохраняем безопасное описание представления без pickle.
                _json(folder / "vocabulary.json", {k: int(v) for k, v in vectorizer.vocabulary_.items()})
                _save_array(folder / "idf.npy", vectorizer.idf_)
                model_load = 0.0
            else:
                tokenizer, model, model_load = _encoder(str(snapshot), config["device"])
                dim = 384
                fit_seconds = 0.0
            paths_list = []
            encode_seconds = fit_seconds
            for offset in range(0, len(ids), BLOCK):
                block_ids = ids[offset:offset + BLOCK]
                paths = _block_paths(folder, offset // BLOCK, sparse)
                if _block_ok(paths, block_ids):
                    batch_size = min(batch_size, _read(paths[2])["batch_size"])
                else:
                    encode_start = time.perf_counter()
                    texts = list(_texts(db, block_ids, variant))
                    if sparse:
                        vectors = vectorizer.transform(texts).tocsr().astype(np.float32)
                    else:
                        vectors, batch_size = _encode(texts, tokenizer, model, config["device"],
                                                      LIMITS[variant], batch_size)
                    _commit(paths, block_ids, vectors, sparse, batch_size, time.perf_counter()-encode_start)
                encode_seconds += _read(paths[2]).get("encode_seconds", 0.0)
                paths_list.append(paths)
                done = min(offset + BLOCK, len(ids))
                elapsed = max(time.perf_counter() - start, 1e-9)
                print(f"{variant}: {done}/{len(ids)}, {done/elapsed:.1f} ст/с, ETA {(len(ids)-done)*elapsed/done/60:.1f} мин",
                      flush=True)
            vector_name = "vectors.npz" if sparse else "vectors.npy"
            final = folder / vector_name
            if sparse:
                mat = sp.vstack([sp.load_npz(p[1]) for p in paths_list], format="csr")
                mat.eliminate_zeros()
                valid = np.diff(mat.indptr) > 0
                ids = ids[valid]
                if not valid.all():
                    mat = mat[valid].tocsr()
                if not len(ids):
                    raise ValueError("TF-IDF: все строки нулевые")
                if not np.isfinite(mat.data).all():
                    raise ValueError("TF-IDF: неконечные значения")
                tmp_final = folder / "vectors.tmp.npz"
                sp.save_npz(tmp_final, mat)
                os.replace(tmp_final, final)
                zeros = int((~valid).sum())
            else:
                temp = folder / "vectors.tmp.npy"
                mm = np.lib.format.open_memmap(temp, mode="w+", dtype=np.float32, shape=(len(ids), dim))
                offset = 0
                for p in paths_list:
                    arr = np.load(p[1], allow_pickle=False)
                    if arr.ndim != 2 or arr.shape[1] != dim or not np.isfinite(arr).all() or not np.allclose(
                            np.linalg.norm(arr, axis=1), 1, atol=1e-4):
                        raise ValueError(f"Некорректный блок {p[1]}")
                    mm[offset:offset + len(arr)] = arr
                    offset += len(arr)
                if offset != len(ids):
                    raise ValueError("Несовпадение количества ID и векторов")
                mm.flush()
                del mm
                os.replace(temp, final)
                zeros = 0
            _save_array(folder / "item_ids.npy", ids)
            files = ["item_ids.npy", vector_name] + (["vocabulary.json", "idf.npy"] if sparse else [])
            info = dict(config, **stats, key=key, n_valid=len(ids), n_excluded=stats["n_catalog"]-len(ids),
                        n_zero_norm=zeros, dim=dim, revision=config.get("model_revision"),
                        encode_seconds=encode_seconds, prepare_seconds=time.perf_counter()-start,
                        model_load_seconds=model_load,
                        effective_batch_size=batch_size, cache_hit=False,
                        checksums={name: _hash(folder / name) for name in files})
            _json(folder / "info.json", info)
            return info


def prepare_content(work_dir: Path, cache_dir: Path, *, variant: str, device: str = "auto",
                    batch_size: int = 32, revision: str | None = None, force: bool = False,
                    model_path: str = MODEL, min_df: int | float = 2,
                    max_df: int | float = 0.8) -> dict:
    """Подготовить или восстановить кеш представления в отдельном процессе."""
    return _worker("models.content", "prepare", work_dir, cache_dir,
                   dict(variant=variant, device=device, batch_size=batch_size, revision=revision,
                        force=force, model_path=str(model_path), min_df=min_df, max_df=max_df))


def load_content(cache_dir: Path, *, key: str) -> tuple:
    """Загрузить отсортированные ID, CSR или memmap и метаданные."""
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("Некорректный ключ")
    folder = _root(cache_dir) / "representations" / key
    info = _ready(folder)
    if info is None:
        raise ValueError(f"Кеш {key} не готов или повреждён")
    ids = np.load(folder / "item_ids.npy", allow_pickle=False)
    if info["variant"] == "tfidf":
        from scipy.sparse import load_npz
        vectors = load_npz(folder / "vectors.npz").tocsr()
    else:
        vectors = np.load(folder / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if (ids.dtype != np.int64 or ids.shape != (info["n_valid"],)
            or vectors.dtype != np.float32 or vectors.shape != (len(ids), info["dim"])
            or np.any(ids[1:] <= ids[:-1])):
        raise ValueError("Нарушено соответствие ID и векторов")
    return ids, vectors, info


def pair_similarity(cache_dir: Path, pairs: pd.DataFrame, *, key: str) -> np.ndarray:
    """Вычислить косинусы запрошенных пар, сохраняя порядок и пропуски."""
    from scipy.sparse import issparse
    ids, vectors, _ = load_content(cache_dir, key=key)
    out = np.full(len(pairs), np.nan, dtype=np.float32)
    for off in range(0, len(pairs), 1024):
        part = pairs.iloc[off:off+1024]
        a, b = (ids.searchsorted(part[c].to_numpy()) for c in ("anchor_id", "item_id"))
        av, bv = (part[c].to_numpy() for c in ("anchor_id", "item_id"))
        valid = (a < len(ids)) & (b < len(ids))
        ix = np.flatnonzero(valid)
        ix = ix[(ids[a[ix]] == av[ix]) & (ids[b[ix]] == bv[ix])]
        x, y = vectors[a[ix]], vectors[b[ix]]
        if issparse(vectors):
            vals = np.asarray(x.multiply(y).sum(axis=1)).ravel()
        else:
            vals = np.einsum("ij,ij->i", x, y)
        out[off+ix] = np.clip(vals, -1, 1)
    return out


def _bench_impl(work_dir: Path, cache_dir: Path, *, n: int, seed: int, device: str,
                batch_size: int, revision: str | None, model_path: str) -> list[dict]:
    if n < 1 or batch_size < 1:
        raise ValueError("n и batch_size должны быть положительными")
    path, rev = _snapshot(model_path, revision)
    actual = _device(device)
    with tempfile.TemporaryDirectory(dir=_root(cache_dir)) as tmp:
        with sqlite3.connect(Path(tmp) / "catalog.db") as db:
            stats = _catalog(work_dir / "items.parquet", db)
            both = np.fromiter((x[0] for x in db.execute(
                "SELECT id FROM catalog WHERE title != '' AND body != '' ORDER BY id")), dtype=np.int64)
            if not len(both):
                raise ValueError("Нет статей с обоими непустыми полями")
            ids = np.sort(np.random.default_rng(seed).choice(both, min(n, 1000, len(both)), replace=False))
            while True:
                rows = []
                try:
                    tokenizer, model, load_time = _encoder(path, actual)
                    print(f"Загрузка E5: {load_time:.2f} с", flush=True)
                    for variant, limit in LIMITS.items():
                        texts = list(_texts(db, ids, variant))
                        # Измеряем длины отдельно от времени кодирования.
                        lengths = [len(tokenizer(t, truncation=False, add_special_tokens=True,
                                                 verbose=False)["input_ids"]) for t in texts]
                        _, effective = _encode(texts[:min(batch_size, len(texts))], tokenizer, model,
                                               actual, limit, batch_size)
                        _sync(actual)
                        start = time.perf_counter()
                        _, effective = _encode(texts, tokenizer, model, actual, limit, effective)
                        _sync(actual)
                        sec = max(time.perf_counter()-start, 1e-9)
                        count = len(_eligible(db, variant))
                        row = dict(variant=variant, device=actual, batch_size=effective, n=len(ids),
                                   seconds=sec, items_per_second=len(ids)/sec,
                                   estimated_minutes=count*sec/len(ids)/60,
                                   truncation_rate=float(np.mean(np.asarray(lengths)>limit)),
                                   model_load_seconds=load_time, n_valid=count, **rev)
                        rows.append(row)
                        print(row, flush=True)
                    return rows
                except (RuntimeError, NotImplementedError) as exc:
                    if device != "auto" or actual != "mps" or not _mps_failure(exc):
                        raise
                    print(f"MPS: {exc}; повтор всего пилота на CPU", flush=True)
                    actual = "cpu"
                tokenizer = model = None


def benchmark_e5(work_dir: Path, cache_dir: Path, *, n: int = 1000, seed: int = 42,
                 device: str = "auto", batch_size: int = 32, revision: str | None = None,
                 model_path: str = MODEL) -> pd.DataFrame:
    """Сравнить скорости четырёх длин на общей воспроизводимой выборке."""
    return pd.DataFrame(_worker("models.content", "benchmark", work_dir, cache_dir,
                              dict(n=n, seed=seed, device=device, batch_size=batch_size,
                                   revision=revision, model_path=str(model_path))))


if __name__ == "__main__":
    job = _read(Path(sys.argv[1]))
    fn = {"prepare": _prepare_impl, "benchmark": _bench_impl}[job["action"]]
    _json(Path(job["out"]), fn(Path(job["work_dir"]), Path(job["cache_dir"]), **job["params"]))
