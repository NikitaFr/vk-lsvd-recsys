"""Обучение iALS на положительной истории. Валидация здесь недоступна."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def _integer(name, value, minimum=1):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not minimum <= value <= np.iinfo(np.int32).max
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, 2**31-1]")
    return int(value)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _key(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _save(path, info, write):
    # Publish the checksummed manifest last. Partial writes are cache misses.
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        payload = Path(tmp) / path.name
        manifest = payload.with_suffix(".json")
        write(payload)
        record = {"info": info, "sha256": _digest(payload)}
        manifest.write_text(json.dumps([record, _key(record)]), encoding="utf8")
        payload.replace(path)
        manifest.replace(path.with_suffix(".json"))


def _metadata(path):
    record, checksum = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if (
        _key(record) != checksum
        or record["info"]["cache_key"] != path.stem
        or record["sha256"] != _digest(path)
    ):
        raise ValueError("Invalid cache checksum or key")
    return record["info"]


def _schema(frame, schema, name):
    for col, dtype in schema.items():
        if (
            col not in frame
            or frame[col].dtype != np.dtype(dtype)
            or frame[col].isna().any()
        ):
            raise ValueError(f"{name}.{col} must be non-null {dtype}")


def _user_count(users):
    _schema(users, {"user_idx": "int32", "user_id": "int64"}, "users")
    if not users.user_id.is_unique or not np.array_equal(
        np.sort(users.user_idx.to_numpy()), np.arange(len(users))
    ):
        raise ValueError("Expected unique user_id and user_idx covering 0..N-1")
    return len(users)


def _history(frame, n=None, name="history"):
    _schema(frame, {"user_idx": "int32", "item_id": "int64", "rating": "int8"}, name)
    if (frame.user_idx < 0).any() or (n is not None and (frame.user_idx >= n).any()):
        raise ValueError(f"{name}: user_idx out of range")
    if not frame.rating.isin([0, 1]).all():
        raise ValueError(f"{name}: expected binary ratings")
    if frame.duplicated(["user_idx", "item_id"]).any():
        raise ValueError(f"{name}: duplicate user-item pair")


def _matrix(work_dir, confidence):
    from scipy.sparse import csr_matrix
    n = _user_count(pd.read_parquet(work_dir / "users.parquet", engine="pyarrow"))
    history = pd.read_parquet(work_dir / "history.parquet", engine="pyarrow")
    _history(history, n)
    pos = history.loc[history.rating == 1]
    ids, columns = np.unique(pos.item_id.to_numpy(), return_inverse=True)
    values = np.full(len(pos), confidence, dtype=np.float32)
    matrix = csr_matrix(
        (values, (pos.user_idx.to_numpy(), columns)), shape=(n, len(ids))
    )
    return ids, matrix


def _check(ids, vectors, n, factors):
    if (
        ids.dtype != np.int64
        or ids.shape != (n,)
        or np.any(ids[1:] <= ids[:-1])
        or vectors.shape != (n, factors)
        or vectors.dtype != np.float32
    ):
        raise ValueError("Invalid ALS item IDs or factor matrix dimensions/dtype")
    if not np.isfinite(vectors).all():
        raise ValueError("NaN or Inf in ALS item factors")


def _fit_als(
    work_dir: Path,
    cache_dir: Path,
    *,
    factors: int,
    regularization: float,
    iterations: int = 15,
    positive_confidence: float = 20.0,
    seed: int = 42,
    num_threads: int = 4,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Минимизирует sum c_ui (p_ui - x_u @ y_i)^2 + reg (||X||² + ||Y||²).

    implicit CPU начинает с Y.T @ Y (вес 1 для всех пар) и добавляет
    (c_ui - 1) y_i y_i.T для записей CSR. Храним полный c_ui для p=1
    и задаём alpha=1. Для нулей и неизвестных пар p=0, c=1.
    Используем прямое решение нормальных уравнений на каждом полушаге.
    """
    import implicit
    from implicit.cpu.als import AlternatingLeastSquares
    start = perf_counter()
    factors = _integer("factors", factors)
    iterations = _integer("iterations", iterations)
    seed = _integer("seed", seed, 0)
    num_threads = _integer("num_threads", num_threads)
    for name, value in (
        ("regularization", regularization),
        ("positive_confidence", positive_confidence),
    ):
        if (
            not 0 < float(value) <= float(np.finfo(np.float32).max)
            or np.float32(value) == 0
        ):
            raise ValueError(f"{name} must be finite and positive in float32")
    params = {
        "factors": factors,
        "regularization": float(regularization),
        "positive_confidence": float(positive_confidence),
        "iterations": iterations,
        "seed": seed,
        "num_threads": num_threads,
        "alpha": 1.0,
        "use_cg": False,
        "backend": "implicit.cpu",
        "backend_version": implicit.__version__,
        "code_version": 1,
    }
    key = _key(
        dict(
            params,
            history=_digest(work_dir / "history.parquet"),
            users=_digest(work_dir / "users.parquet"),
        )
    )
    path = cache_dir / "als" / f"{key}.npz"
    if not force:
        try:
            info = _metadata(path)
            with np.load(path, allow_pickle=False) as data:
                ids, vectors = data["item_ids"], data["item_vectors"]
            _check(ids, vectors, info["n_items"], factors)
            return (
                ids,
                vectors,
                dict(info, cache_hit=True, call_seconds=perf_counter() - start),
            )
        except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError):
            pass

    ids, matrix = _matrix(work_dir, params["positive_confidence"])
    before_fit = perf_counter()
    if matrix.nnz:
        with threadpool_limits(limits=1, user_api="blas"):
            model = AlternatingLeastSquares(
                factors=factors,
                regularization=params["regularization"],
                iterations=iterations,
                random_state=seed,
                num_threads=num_threads,
                dtype=np.float32,
                alpha=1.0,
                use_cg=False,
            )
            model.fit(matrix, show_progress=False)
            if not np.isfinite(model.user_factors).all():
                raise ValueError("NaN or Inf in ALS user factors")
            vectors = np.ascontiguousarray(model.item_factors)
    else:
        vectors = np.empty((0, factors), dtype=np.float32)
    elapsed = perf_counter() - before_fit
    _check(ids, vectors, matrix.shape[1], factors)
    info = dict(
        params,
        cache_key=key,
        fit_seconds=elapsed,
        shape=list(matrix.shape),
        n_users=matrix.shape[0],
        n_items=matrix.shape[1],
        nnz=int(matrix.nnz),
        n_users_without_positives=int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
        n_zero_vectors=int(np.count_nonzero(~vectors.any(axis=1))),
    )
    _save(path, info, lambda p: np.savez(p, item_ids=ids, item_vectors=vectors))
    return (
        ids,
        vectors,
        dict(info, cache_hit=False, call_seconds=perf_counter() - start),
    )


def fit_als(work_dir: Path, cache_dir: Path, *, factors: int, regularization: float,
            iterations: int = 15, positive_confidence: float = 20.0, seed: int = 42,
            num_threads: int = 4, force: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """Выполнить iALS в отдельном интерпретаторе. На macOS используем один поток."""
    import sys
    from .als_runtime import isolated
    threads = _integer("num_threads", num_threads)
    args = dict(work_dir=str(Path(work_dir).resolve()), cache_dir=str(Path(cache_dir).resolve()),
                factors=_integer("factors", factors), regularization=float(regularization),
                iterations=_integer("iterations", iterations),
                positive_confidence=float(positive_confidence), seed=_integer("seed", seed, 0),
                num_threads=1 if sys.platform == "darwin" else threads, force=bool(force))
    return isolated("fit", args)
