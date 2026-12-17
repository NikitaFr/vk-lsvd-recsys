"""Cosine HNSW, reciprocal rank fusion и макроусреднённый Recall@m."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

_NEIGHBORS = {
    "anchor_id": "int64",
    "item_id": "int64",
    "rank": "int32",
    "similarity": "float32",
}
_CANDIDATES = {
    "user_idx": "int32",
    "item_id": "int64",
    "rank": "int32",
    "score": "float64",
    "n_anchors": "int32",
}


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


def _array_hash(a):
    digest = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    if a.size:
        digest.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return digest.hexdigest()


def _normalize(ids, vectors):
    # Scale before taking norms to handle very large and subnormal values.
    order = np.argsort(ids)
    if np.any(ids[order[1:]] == ids[order[:-1]]):
        raise ValueError("Duplicate item IDs")
    order = order[vectors.any(axis=1)[order]]
    unit = np.empty((len(order), vectors.shape[1]), dtype=np.float32)
    for start in range(0, len(order), 4096):
        x = vectors[order[start : start + 4096]].astype(np.float64, copy=False)
        x /= np.max(np.abs(x), axis=1, keepdims=True)
        unit[start : start + len(x)] = x / np.linalg.norm(x, axis=1, keepdims=True)
    return ids[order], unit


def _exact_checks(ids, x, sampled, retrieved, limit):
    """One query at a time, in catalog blocks. IDs already break ties in ascending order."""
    if not limit:
        return None, None
    overlap = threshold_hits = 0
    scores = np.empty(len(ids), dtype=np.float32)
    with threadpool_limits(limits=1, user_api="blas"):
        for i in sampled:
            for j in range(0, len(ids), 8192):
                scores[j : j + 8192] = x[j : j + 8192] @ x[i]
            scores[i] = -np.inf
            threshold = np.partition(scores, len(ids) - limit)[-limit]
            above = np.flatnonzero(scores > threshold)
            ties = np.flatnonzero(scores == threshold)
            exact = np.concatenate((above, ties[: limit - len(above)]))
            found = retrieved[i]
            overlap += np.intersect1d(found, exact, assume_unique=True).size
            threshold_hits += int(np.count_nonzero(scores[found] >= threshold - 1e-5))
    total = len(sampled) * limit
    return overlap / total, threshold_hits / total


def _exact_row(x, i, limit):
    """Дополняем редкие короткие выдачи повторным поиском по всему каталогу."""
    scores = x @ x[i]
    scores[i] = -np.inf
    threshold = np.partition(scores, len(scores) - limit)[-limit]
    higher = np.flatnonzero(scores > threshold)
    ties = np.flatnonzero(scores == threshold)
    idx = np.concatenate((higher, ties[:limit - len(higher)]))
    # При равном сходстве строки с меньшим внешним ID идут раньше.
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return idx, scores[idx]


def _search(ids, x, k, graph_m, ef_construction, ef_search, seed):
    n = len(ids)
    limit = min(k, max(0, n - 1))
    if not limit:
        return pd.DataFrame(columns=list(_NEIGHBORS)).astype(_NEIGHBORS), None, None, 0
    sample = np.random.default_rng(seed).choice(n, min(200, n), replace=False)
    retrieved = dict.fromkeys(sample)
    columns = {col: np.empty(n * limit, dtype=t) for col, t in _NEIGHBORS.items()}
    ranks = np.arange(1, limit + 1, dtype=np.int32)
    fetch = min(n, limit + 1 + max(16, limit // 4))
    block = min(1024, max(1, 500_000 // fetch), max(1, n // 2))
    offset = 0
    n_fallback = 0
    import faiss
    old_threads = faiss.omp_get_max_threads()
    try:
        faiss.omp_set_num_threads(1)
        index = faiss.IndexHNSWFlat(x.shape[1], graph_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
        index.hnsw.efSearch = ef_search
        index.hnsw.rng = faiss.RandomGenerator(seed)
        index.add(x)
        # Для построения индекса и поиска используем один поток.
        with threadpool_limits(limits=1, user_api="blas"):
            for start in range(0, n, block):
                sims, labels = index.search(x[start : start + block], fetch)
                for i, (values, positions) in enumerate(zip(sims, labels), start):
                    valid = (positions >= 0) & (positions < n) & (positions != i)
                    pos, sim = positions[valid], values[valid]
                    if not np.isfinite(sim).all():
                        raise ValueError("Non-finite HNSW similarity")
                    # Unique positions are sorted by external ID. Keep the best duplicate.
                    pos, first = np.unique(pos, return_index=True)
                    sim = sim[first]
                    best = np.argsort(-sim, kind="stable")[:limit]
                    pos, sim = pos[best], sim[best]
                    if len(pos) < limit:
                        pos, sim = _exact_row(x, i, limit)
                        n_fallback += 1
                    if i in retrieved:
                        retrieved[i] = pos
                    end = offset + len(pos)
                    columns["anchor_id"][offset:end] = ids[i]
                    columns["item_id"][offset:end] = ids[pos]
                    columns["rank"][offset:end] = ranks[: len(pos)]
                    columns["similarity"][offset:end] = sim
                    offset = end
    finally:
        faiss.omp_set_num_threads(old_threads)
    frame = pd.DataFrame({c: v[:offset] for c, v in columns.items()}, copy=False)
    return frame, *_exact_checks(ids, x, sample, retrieved, limit), n_fallback


def _build_i2i(
    item_ids: np.ndarray,
    item_vectors: np.ndarray,
    cache_dir: Path,
    *,
    source: str,
    k: int = 100,
    graph_m: int = 32,
    ef_construction: int = 160,
    ef_search: int = 200,
    seed: int = 42,
    force: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Поиск по ненулевым векторам. Равенства разрешаются внутри выдачи HNSW.

    Побитовая идентичность между платформами не гарантируется. При N < 2
    обе метрики ANN не определены (None). Средняя длина учитывает все N
    ненулевых векторов, в том числе опоры без соседей.
    """
    import faiss
    start = perf_counter()
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Expected nonempty source")
    if item_ids.ndim != 1 or item_ids.dtype != np.int64:
        raise ValueError("Expected one-dimensional int64 item_ids")
    if (
        item_vectors.ndim != 2
        or len(item_vectors) != len(item_ids)
        or not item_vectors.shape[1]
        or item_vectors.dtype.kind != "f"
        or item_vectors.dtype.itemsize > 8
    ):
        raise ValueError("Expected a floating (n_items, d) matrix with d > 0")
    if not np.isfinite(item_vectors).all():
        raise ValueError("NaN or Inf in item vectors")
    params = {
        "k": _integer("k", k),
        "graph_m": _integer("graph_m", graph_m, 2),
        "ef_construction": _integer("ef_construction", ef_construction),
        "ef_search": _integer("ef_search", ef_search),
        "seed": _integer("seed", seed, 0),
    }
    config = dict(
        params,
        source=source,
        code_version=2,
        faiss_version=faiss.__version__,
        ids_hash=_array_hash(item_ids),
        vectors_hash=_array_hash(item_vectors),
    )
    key = _key(config)
    path = cache_dir / "i2i" / f"{key}.parquet"
    if not force:
        try:
            info = _metadata(path)
            neighbors = pd.read_parquet(path, engine="pyarrow")
            _schema(neighbors, _NEIGHBORS, "neighbors")
            if len(neighbors) == info["n_pairs"]:
                return neighbors, dict(
                    info, cache_hit=True, call_seconds=perf_counter() - start
                )
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            pass
    ids, x = _normalize(item_ids, item_vectors)
    neighbors, overlap, threshold, n_fallback = _search(ids, x, **params)
    info = dict(
        config,
        cache_key=key,
        n_zero_vectors=len(item_ids) - len(ids),
        n_anchors=len(ids),
        n_pairs=len(neighbors),
        n_exact_fallback=n_fallback,
        mean_neighbors=len(neighbors) / len(ids) if len(ids) else 0.0,
        ann_sample_size=min(200, len(ids)) if len(ids) > 1 else 0,
        ann_overlap_at_k=overlap,
        ann_threshold_at_k=threshold,
        build_seconds=perf_counter() - start,
    )
    _save(path, info, lambda p: neighbors.to_parquet(p, engine="pyarrow", index=False))
    return neighbors, dict(info, cache_hit=False, call_seconds=perf_counter() - start)


def _ranked(frame, group, schema):
    """Accept shuffled rows but require unique items and consecutive ranks."""
    _schema(frame, schema, group)
    groups = frame[group].to_numpy()
    ranks = frame["rank"].to_numpy()
    same = groups[1:] == groups[:-1]
    if np.any(groups[1:] < groups[:-1]) or np.any(same & (ranks[1:] <= ranks[:-1])):
        frame = frame.sort_values([group, "rank"], ignore_index=True)
        groups = frame[group].to_numpy()
        ranks = frame["rank"].to_numpy()
        same = groups[1:] == groups[:-1]
    if len(ranks) and (
        ranks[0] != 1
        or np.any(ranks[1:][~same] != 1)
        or np.any(np.diff(ranks)[same] != 1)
        or ranks.min() < 1
    ):
        raise ValueError(f"Invalid ranks for {group}")
    if frame.duplicated([group, "item_id"]).any():
        raise ValueError(f"Duplicate items for {group}")
    return frame


def _make_candidates(
    history: pd.DataFrame,
    neighbors: pd.DataFrame,
    *,
    m: int = 100,
) -> pd.DataFrame:
    """Суммирует 1/(60+rank) по всем положительным опорам одного пользователя."""
    m = _integer("m", m)
    _history(history)
    neighbors = _ranked(neighbors, "anchor_id", _NEIGHBORS)
    anchors = neighbors.anchor_id.to_numpy()
    items = neighbors.item_id.to_numpy()
    ranks = neighbors["rank"].to_numpy()
    if (anchors == items).any() or not np.isfinite(neighbors.similarity).all():
        raise ValueError("Self-neighbor or non-finite similarity")

    chunks = {name: [] for name in _CANDIDATES}
    for user, rows in history.groupby("user_idx", sort=True):
        seen = rows.item_id.to_numpy()
        positive = seen[rows.rating.to_numpy() == 1]
        left = np.searchsorted(anchors, positive)
        right = np.searchsorted(anchors, positive, side="right")
        runs = [np.arange(a, b) for a, b in zip(left, right) if b > a]
        if not runs:
            continue
        idx = np.concatenate(runs)
        idx = idx[~np.isin(items[idx], seen, kind="sort")]
        if not len(idx):
            continue
        # Equal rank multisets must sum in the same order, regardless of anchor order.
        idx = idx[np.lexsort((ranks[idx], items[idx]))]
        ids = items[idx]
        first = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        unique = ids[first]
        scores = np.add.reduceat(1.0 / (60.0 + ranks[idx]), first)
        counts = np.diff(np.append(first, len(idx)))
        best = np.argsort(-scores, kind="stable")[:m]
        chunks["user_idx"].append(np.full(len(best), user, dtype=np.int32))
        chunks["item_id"].append(unique[best])
        chunks["rank"].append(np.arange(1, len(best) + 1, dtype=np.int32))
        chunks["score"].append(scores[best])
        chunks["n_anchors"].append(counts[best].astype(np.int32))
    return pd.DataFrame(
        {
            c: np.concatenate(parts) if parts else np.empty(0, _CANDIDATES[c])
            for c, parts in chunks.items()
        },
        copy=False,
    )


def _evaluate_candidates(
    work_dir: Path,
    candidates: pd.DataFrame,
    *,
    m: int = 100,
) -> tuple[dict, pd.DataFrame]:
    """Средний Recall@m по пользователям с целями. Без целей среднее равно NaN."""
    m = _integer("m", m)
    n = _user_count(pd.read_parquet(work_dir / "users.parquet", engine="pyarrow"))
    history = pd.read_parquet(work_dir / "history.parquet", engine="pyarrow")
    validation = pd.read_parquet(work_dir / "validation.parquet", engine="pyarrow")
    _history(history, n)
    _history(validation, n, "validation")
    candidates = _ranked(candidates, "user_idx", _CANDIDATES)
    if (
        (candidates.user_idx < 0).any()
        or (candidates.user_idx >= n).any()
        or (candidates.n_anchors < 1).any()
        or not np.isfinite(candidates.score).all()
    ):
        raise ValueError("Invalid candidate user_idx, n_anchors or score")
    pair_cols = ["user_idx", "item_id"]
    seen = history[pair_cols]
    for label, frame in (("validation", validation), ("candidates", candidates)):
        if not seen.merge(frame[pair_cols], how="inner", on=pair_cols).empty:
            raise ValueError(f"history and {label} overlap")

    targets = validation.loc[validation.rating == 1]
    top = candidates.loc[candidates["rank"] <= m]
    found = targets[pair_cols].merge(top[pair_cols], how="inner", on=pair_cols)
    target_users = targets.user_idx.to_numpy()
    totals = np.bincount(target_users, minlength=n)
    hits = np.bincount(found.user_idx.to_numpy(), minlength=n)
    sizes = np.bincount(top.user_idx.to_numpy(), minlength=n)
    mask = totals > 0
    recall = np.divide(hits, totals, out=np.full(n, np.nan), where=mask)
    per_user = pd.DataFrame(
        {
            "user_idx": np.arange(n, dtype=np.int32),
            "n_targets": totals,
            "n_hits": hits,
            "n_candidates": sizes,
            "recall": recall,
        }
    )
    summary = {
        "m": m,
        "recall_at_m": float(recall[mask].mean()) if mask.any() else np.nan,
        "n_users_eval": int(mask.sum()),
        "n_users_excluded": int((~mask).sum()),
        "n_targets": int(totals.sum()),
        "n_hits": int(hits.sum()),
        "mean_candidates": float(sizes[mask].mean()) if mask.any() else np.nan,
        "n_empty_lists": int(np.count_nonzero(mask & (sizes == 0))),
    }
    return summary, per_user


def build_i2i(item_ids: np.ndarray, item_vectors: np.ndarray, cache_dir: Path, *,
              source: str, k: int = 100, graph_m: int = 32, ef_construction: int = 160,
              ef_search: int = 200, seed: int = 42, force: bool = False) -> tuple[pd.DataFrame, dict]:
    """Поиск HNSW в процессе без загруженного implicit."""
    from .als_runtime import isolated
    args = dict(cache_dir=str(Path(cache_dir).resolve()), source=source, k=_integer("k", k),
                graph_m=_integer("graph_m", graph_m, 2),
                ef_construction=_integer("ef_construction", ef_construction),
                ef_search=_integer("ef_search", ef_search), seed=_integer("seed", seed, 0),
                force=bool(force))
    return isolated("search", args, ids=item_ids, vectors=item_vectors)


def make_candidates(history: pd.DataFrame, neighbors: pd.DataFrame, *,
                    m: int = 100) -> pd.DataFrame:
    """Агрегация RRF. Временные массивы освобождаются при завершении процесса."""
    from .als_runtime import isolated
    return isolated("collect", dict(m=_integer("m", m)), history=history, neighbors=neighbors)


def evaluate_candidates(work_dir: Path, candidates: pd.DataFrame, *,
                        m: int = 100) -> tuple[dict, pd.DataFrame]:
    """Макроусреднённая полнота и таблица метрик по пользователям."""
    from .als_runtime import isolated
    args = dict(work_dir=str(Path(work_dir).resolve()), m=_integer("m", m))
    return isolated("evaluate", args, candidates=candidates)
