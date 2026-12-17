"""Поиск текстовых соседей, оценка и объединение готовых источников."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .content import (_hash, _json, _key, _read, _root, _worker, _versions,
                      _clean, load_content, prepare_content, MODEL, VERSION)

NEIGHBORS = dict(anchor_id="int64", item_id="int64", rank="int32", similarity="float32")
CANDIDATES = dict(user_idx="int32", item_id="int64", rank="int32", score="float64", n_anchors="int32")


def _empty(schema: dict) -> pd.DataFrame:
    return pd.DataFrame({k: pd.Series(dtype=v) for k, v in schema.items()})


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _restore_nans(info: dict) -> dict:
    return {k: (np.nan if v is None and k in (
        "cold_hit_rate", "ann_overlap_at_k", "catalog_coverage", "recall_at_m") else v)
            for k, v in info.items()}


def _checked(frame: pd.DataFrame, schema: dict, group: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or list(frame.columns) != list(schema):
        raise ValueError(f"Ожидаются столбцы по порядку: {list(schema)}")
    if any(str(frame[c].dtype) != t for c, t in schema.items()):
        raise TypeError(f"Ожидаются типы {schema}")
    if frame.isna().any().any():
        raise ValueError("Пропуски в списках кандидатов/соседей")
    if frame.duplicated([group, "item_id"]).any():
        raise ValueError("Повторяющаяся пара")
    if group == "anchor_id" and frame[group].eq(frame.item_id).any():
        raise ValueError("Самоссылка в списке соседей")
    ordered = frame.sort_values([group, "rank"], kind="stable")
    if not np.array_equal(ordered["rank"].to_numpy(),
                          ordered.groupby(group, sort=False).cumcount().to_numpy()+1):
        raise ValueError("Ранги должны начинаться с 1 и идти без пропусков")
    for col in ("score", "similarity"):
        if col in frame and not np.isfinite(frame[col]).all():
            raise ValueError(f"Неконечное значение {col}")
    if "n_anchors" in frame and (frame.n_anchors < 1).any():
        raise ValueError("Требуется n_anchors >= 1")
    return ordered.reset_index(drop=True)


def _sparse_neighbors(ids: np.ndarray, vectors: Any, anchors: np.ndarray,
                      k: int = 100, block_size: int = 32) -> pd.DataFrame:
    if k < 1 or block_size < 1:
        raise ValueError("k и block_size должны быть положительными")
    anchors = np.intersect1d(ids, anchors)
    positions = ids.searchsorted(anchors)
    # Для CSR @ CSR готовим транспонированную матрицу один раз на каталог.
    transpose = vectors.T.tocsr()
    chunks = []
    for offset in range(0, len(positions), block_size):
        pos = positions[offset:offset+block_size]
        sims = (vectors[pos] @ transpose).tocsr()
        sims.sum_duplicates()
        rows = []
        for j, p in enumerate(pos):
            lo, hi = sims.indptr[j:j+2]
            idx, val = sims.indices[lo:hi], sims.data[lo:hi]
            mask = (idx != p) & (val > 0)
            idx, val = idx[mask], val[mask]
            # На границе top-k учитываем все совпадения с равной близостью.
            if len(val) > k:
                cutoff = np.partition(val, len(val)-k)[-k]
                above = np.flatnonzero(val > cutoff)
                ties = np.flatnonzero(val == cutoff)
                need = k - len(above)
                if len(ties) > need:
                    ties = ties[np.argpartition(ids[idx[ties]], need-1)[:need]]
                keep = np.concatenate([above, ties])
                idx, val = idx[keep], val[keep]
            order = np.lexsort((ids[idx], -val))
            if len(order):
                rows.append((np.full(len(order), ids[p], dtype=np.int64), ids[idx[order]],
                             np.arange(1, len(order)+1, dtype=np.int32), val[order].astype(np.float32)))
        if rows:
            chunks.append(pd.DataFrame({col: np.concatenate(values)
                                        for col, values in zip(NEIGHBORS, zip(*rows))}))
        if offset % (block_size*100) == 0 or offset+block_size >= len(positions):
            print(f"TF-IDF поиск: {min(offset+block_size, len(positions))}/{len(positions)}", flush=True)
    return pd.concat(chunks, ignore_index=True) if chunks else _empty(NEIGHBORS)


def _sparse_worker(work_dir: Path, cache_dir: Path, *, key: str, output: str,
                   k: int, block_size: int) -> dict:
    ids, vectors, _ = load_content(cache_dir, key=key)
    history = pd.read_parquet(work_dir / "history.parquet", columns=["item_id", "rating"])
    anchors = history.loc[history.rating.eq(1), "item_id"].unique()
    start = time.perf_counter()
    neighbors = _sparse_neighbors(ids, vectors, anchors, k, block_size)
    _atomic_parquet(neighbors, Path(output))
    return dict(search_seconds=time.perf_counter()-start, ann_overlap_at_k=None)


def _metrics(work_dir: Path, candidates: pd.DataFrame, summary: dict,
             per_user: pd.DataFrame, m: int, *, context: tuple | None = None) -> tuple[dict, pd.MultiIndex]:
    if context is None:
        context = _metric_context(work_dir)
    targets, cold, catalog = context
    limited = candidates.loc[candidates["rank"].le(m)]
    pairs = pd.MultiIndex.from_frame(limited[["user_idx", "item_id"]])
    hits = targets.intersection(pairs)
    cold_hits = cold.intersection(hits)
    recommended = pd.Index(limited.item_id.unique())
    inside = recommended.intersection(catalog)
    extra = dict(n_users_hit=int(per_user.n_hits.gt(0).sum()), n_cold_targets=len(cold),
                 n_cold_hits=len(cold_hits), cold_hit_rate=len(cold_hits)/len(cold) if len(cold) else np.nan,
                 n_recommended_items=len(recommended), n_recommended_in_catalog=len(inside),
                 n_recommended_outside_catalog=len(recommended.difference(catalog)),
                 catalog_coverage=len(inside)/len(catalog) if len(catalog) else np.nan,
                 n_catalog=len(catalog))
    if int(summary["n_hits"]) != len(hits):
        raise ValueError("n_hits штатной оценки не совпадает с множеством целевых пар")
    return dict(summary, **extra), hits


def _metric_context(work_dir: Path) -> tuple:
    history = pd.read_parquet(work_dir / "history.parquet", columns=["item_id", "rating"])
    val = pd.read_parquet(work_dir / "validation.parquet", columns=["user_idx", "item_id", "rating"])
    positives = pd.Index(history.loc[history.rating.eq(1), "item_id"].unique())
    val = val.loc[val.rating.eq(1), ["user_idx", "item_id"]].drop_duplicates()
    targets = pd.MultiIndex.from_frame(val)
    cold = pd.MultiIndex.from_frame(val.loc[~val.item_id.isin(positives)])
    catalog = pd.Index(pd.read_parquet(work_dir / "items.parquet", columns=["item_id"]).item_id.unique())
    return targets, cold, catalog


def _evaluate(work_dir: Path, candidates: pd.DataFrame, m: int,
              context: tuple | None = None) -> tuple[dict, pd.DataFrame, pd.MultiIndex]:
    from .i2i import evaluate_candidates
    summary, per_user = evaluate_candidates(work_dir, candidates, m=m)
    summary, hits = _metrics(work_dir, candidates, dict(summary), per_user, m, context=context)
    return summary, per_user, hits


def _cached_meta(path: Path, files: Sequence[Path]) -> dict | None:
    try:
        meta = _read(path)
        if all(meta["checksums"][p.name] == _hash(p) for p in files):
            return meta
    except (OSError, ValueError, KeyError):
        pass
    return None


def _source_hash() -> str:
    return _hash(Path(__file__).with_name("i2i.py"))


def evaluate_variant(work_dir: Path, cache_dir: Path, *, variant: str, seed: int = 42,
                     device: str = "auto", batch_size: int = 32, revision: str | None = None,
                     force: bool = False, model_path: str = MODEL, min_df: int | float = 2,
                     max_df: int | float = 0.8) -> tuple:
    """Оценить вариант по validation через штатные make_candidates и evaluate_candidates."""
    from .i2i import make_candidates
    work_dir, cache_dir = Path(work_dir).resolve(), Path(cache_dir).resolve()
    start = time.perf_counter()
    rep = prepare_content(work_dir, cache_dir, variant=variant, device=device,
                          batch_size=batch_size, revision=revision, force=force,
                          model_path=model_path, min_df=min_df, max_df=max_df)
    root = _root(cache_dir)
    history = pd.read_parquet(work_dir / "history.parquet")
    anchors = np.sort(history.loc[history.rating.eq(1), "item_id"].unique())
    history_hash = _hash(work_dir / "history.parquet")
    settings = dict(k=100, graph_m=32, ef_construction=160, ef_search=200, seed=seed)
    neighbor_key = _key(dict(representation=rep["key"], history=history_hash, settings=settings,
                             sparse_block_size=32, version=VERSION, implementation=_hash(Path(__file__)), i2i=_source_hash(),
                             versions=_versions("faiss-cpu", "scipy", "numpy")))
    folder = root / "neighbors" / neighbor_key
    folder.mkdir(parents=True, exist_ok=True)
    nfile, nmeta = folder / "neighbors.parquet", folder / "info.json"
    cached = None if force else _cached_meta(nmeta, [nfile])
    neighbor_cache_hit = cached is not None
    ids = np.load(root / "representations" / rep["key"] / "item_ids.npy", allow_pickle=False)
    n_available = len(np.intersect1d(ids, anchors))
    if cached:
        neighbors = _checked(pd.read_parquet(nfile), NEIGHBORS, "anchor_id")
        search_info = cached["search"]
    else:
        print(f"Поиск {variant}: доступно {n_available}/{len(anchors)} опор", flush=True)
        if variant == "tfidf":
            search_info = _worker("models.content_experiment", "sparse", work_dir, cache_dir,
                                  dict(key=rep["key"], output=str(nfile), k=100, block_size=32))
            neighbors = pd.read_parquet(nfile)
        else:
            from .i2i import build_i2i
            ids, vectors, _ = load_content(cache_dir, key=rep["key"])
            t = time.perf_counter()
            # Внутренний кеш HNSW также привязан к ключу представления.
            ann_dir = root / "ann" / rep["key"]
            ann_dir.mkdir(parents=True, exist_ok=True)
            all_neighbors, ann_info = build_i2i(ids, vectors, ann_dir, source="content_"+variant,
                                                **settings, force=force)
            neighbors = all_neighbors.loc[all_neighbors.anchor_id.isin(anchors)].reset_index(drop=True)
            del all_neighbors, vectors
            search_info = dict(ann_info, search_seconds=time.perf_counter()-t)
        neighbors = _checked(neighbors, NEIGHBORS, "anchor_id")
        if variant != "tfidf":
            _atomic_parquet(neighbors, nfile)
        _json(nmeta, dict(search=_json_safe(search_info), checksums={nfile.name: _hash(nfile)}))
    search_info = _restore_nans(search_info)
    result_key = _key(dict(neighbors=neighbor_key, neighbor_sha256=_hash(nfile), history=history_hash,
                           validation=_hash(work_dir / "validation.parquet"),
                           users=_hash(work_dir / "users.parquet"), m=100, i2i=_source_hash(),
                           version=VERSION, implementation=_hash(Path(__file__))))
    result_dir = root / "results" / result_key
    result_dir.mkdir(parents=True, exist_ok=True)
    cfile, pfile, rmeta = (result_dir / x for x in ("candidates.parquet", "per_user.parquet", "info.json"))
    result = None if force else _cached_meta(rmeta, [cfile, pfile])
    result_cache_hit = result is not None
    if result:
        candidates = _checked(pd.read_parquet(cfile), CANDIDATES, "user_idx")
        per_user = pd.read_parquet(pfile)
        summary = _restore_nans(result["summary"])
    else:
        candidates = _checked(make_candidates(history, neighbors, m=100), CANDIDATES, "user_idx")
        summary, per_user, _ = _evaluate(work_dir, candidates, 100)
        _atomic_parquet(candidates, cfile)
        _atomic_parquet(per_user, pfile)
        _json(rmeta, dict(summary=_json_safe(summary),
                          checksums={p.name: _hash(p) for p in (cfile, pfile)}))
    catalog = pd.Index(pd.read_parquet(work_dir / "items.parquet", columns=["item_id"]).item_id)
    unseen = catalog.difference(pd.Index(history.item_id.unique()))
    info = dict(rep, **{f"ann_{k}": v for k, v in search_info.items()
                        if k in ("n_anchors", "n_pairs", "mean_neighbors")})
    info.update({k: v for k, v in search_info.items() if k not in ("n_anchors", "n_pairs", "mean_neighbors")})
    info.update(cache_hit=rep["cache_hit"], representation_key=rep["key"], neighbor_key=neighbor_key, result_key=result_key,
                n_anchors=len(anchors), n_available_anchors=n_available,
                n_excluded_anchors=len(anchors)-n_available,
                n_pairs=len(neighbors), n_anchors_with_neighbors=int(neighbors.anchor_id.nunique()),
                mean_neighbors=len(neighbors)/len(anchors) if len(anchors) else 0.0,
                n_catalog_absent_history=len(unseen),
                n_valid_absent_history=len(np.intersect1d(ids, unseen.to_numpy())),
                neighbor_cache_hit=neighbor_cache_hit, result_cache_hit=result_cache_hit,
                call_seconds=time.perf_counter()-start)
    return neighbors, candidates, summary, per_user, info


def run_content_grid(work_dir: Path, cache_dir: Path, *, variants: Sequence[str],
                     seed: int = 42, device: str = "auto", batch_size: int = 32,
                     revision: str | None = None, force: bool = False,
                     model_path: str = MODEL, min_df: int | float = 2,
                     max_df: int | float = 0.8) -> pd.DataFrame:
    """Последовательно оценить заданные варианты, сохраняя каждый результат."""
    rows = []
    for variant in variants:
        neighbors, candidates, summary, per_user, info = evaluate_variant(
            work_dir, cache_dir, variant=variant, seed=seed, device=device, batch_size=batch_size,
            revision=revision, force=force, model_path=model_path, min_df=min_df, max_df=max_df)
        row = dict(info, **summary)
        row["called_at"] = pd.Timestamp.now(tz="UTC").isoformat()
        rows.append(row)
        folder = _root(cache_dir) / "grid"
        folder.mkdir(exist_ok=True)
        _json(folder / (info["result_key"]+".json"), _json_safe(row))
        del neighbors, candidates, per_user
    return pd.DataFrame(rows)


def fuse_sources(sources: Mapping[str, pd.DataFrame], *, m: int = 100) -> pd.DataFrame:
    """Объединить все источники одновременно посредством равновесного RRF."""
    if m < 1:
        raise ValueError("m должен быть положительным")
    parts = []
    for frame in sources.values():
        checked = _checked(frame, CANDIDATES, "user_idx")
        if not checked.empty:
            part = checked[["user_idx", "item_id", "n_anchors"]].copy()
            part["score"] = 1.0/(60.0+checked["rank"].to_numpy())
            parts.append(part)
    if not parts:
        return _empty(CANDIDATES)
    # Стабильный порядок слагаемых и векторизованная сумма по парам.

    combined = pd.concat(parts, ignore_index=True).sort_values("score", kind="stable").groupby(
        ["user_idx", "item_id"], sort=False, as_index=False).agg(
            score=("score", "sum"), n_anchors=("n_anchors", "max"))
    combined = combined.sort_values(["user_idx", "score", "item_id"], ascending=[True, False, True])
    combined["rank"] = combined.groupby("user_idx", sort=False).cumcount()+1
    return combined.loc[combined["rank"].le(m), list(CANDIDATES)].astype(CANDIDATES).reset_index(drop=True)


def compare_sources(work_dir: Path, *, als: pd.DataFrame, lightgcn: pd.DataFrame,
                    tfidf: pd.DataFrame, e5: pd.DataFrame, m: int = 100) -> pd.DataFrame:
    """Сравнить четыре готовые выдачи и три их смеси с единым знаменателем."""
    if m < 1:
        raise ValueError("m должен быть положительным")
    work_dir = Path(work_dir).resolve()
    als, lightgcn, tfidf, e5 = (_checked(x, CANDIDATES, "user_idx") for x in (als, lightgcn, tfidf, e5))
    context = _metric_context(work_dir)
    gcn_summary, _, baseline = _evaluate(work_dir, lightgcn.loc[lightgcn["rank"].le(m)], m, context)
    rows = []
    names = ("ALS", "LightGCN", "ALS+LightGCN", "TF-IDF", "E5", "LightGCN+E5", "ALS+LightGCN+E5")
    for name in names:
        if name == "LightGCN":
            summary, hits = gcn_summary, baseline
        else:
            selected = dict(ALS=als, LightGCN=lightgcn, **{"TF-IDF": tfidf, "E5": e5})
            if "+" in name:
                source = fuse_sources({x: selected[x] for x in name.split("+")}, m=m)
            else:
                source = selected[name].loc[selected[name]["rank"].le(m)]
            summary, _, hits = _evaluate(work_dir, source, m, context)
            del source
        gained, lost = len(hits.difference(baseline)), len(baseline.difference(hits))
        if gained-lost != int(summary["n_hits"])-int(gcn_summary["n_hits"]):
            raise ValueError("Нарушен баланс gained/lost")
        rows.append(dict(source=name, **summary, gained_vs_gcn=gained, lost_vs_gcn=lost,
                         delta_pp_vs_gcn=100*(summary["recall_at_m"]-gcn_summary["recall_at_m"])))
    return pd.DataFrame(rows)


def examples(work_dir: Path, neighbors: pd.DataFrame, *, anchor_ids: Sequence[int],
             top_n: int = 5) -> pd.DataFrame:
    """Показать очищенные заголовки и холодность соседей для заданных опор."""
    if top_n < 1:
        raise ValueError("top_n должен быть положительным")
    work_dir = Path(work_dir)
    neighbors = _checked(neighbors.loc[neighbors.anchor_id.isin(anchor_ids)], NEIGHBORS, "anchor_id")
    items = pd.read_parquet(work_dir / "items.parquet", columns=["item_id", "title"])
    wanted = set(anchor_ids) | set(neighbors.loc[neighbors["rank"].le(top_n), "item_id"])
    items = items.loc[items.item_id.isin(wanted)]
    titles = {int(i): _clean(None if pd.isna(t) else t) for i, t in items.itertuples(index=False, name=None)}
    history = pd.read_parquet(work_dir / "history.parquet", columns=["item_id", "rating"])
    positive = set(history.loc[history.rating.eq(1), "item_id"])
    groups = {int(i): g for i, g in neighbors.loc[
        neighbors.anchor_id.isin(anchor_ids) & neighbors["rank"].le(top_n)].groupby("anchor_id")}
    rows = []
    for anchor in anchor_ids:
        anchor = int(anchor)
        if anchor not in groups:
            rows.append(dict(anchor_id=anchor, anchor_title=titles.get(anchor, ""), item_id=None,
                             item_title="", rank=None, similarity=np.nan, is_cold=None, empty_list=True))
            continue
        for row in groups[anchor].itertuples(index=False):
            rows.append(dict(anchor_id=anchor, anchor_title=titles.get(anchor, ""), item_id=row.item_id,
                             item_title=titles.get(row.item_id, ""), rank=row.rank, similarity=row.similarity,
                             is_cold=row.item_id not in positive, empty_list=False))
    frame = pd.DataFrame(rows, columns=["anchor_id", "anchor_title", "item_id", "item_title",
                                         "rank", "similarity", "is_cold", "empty_list"])
    # Не переводим ID в float64 даже при пустых строках.
    for col, dtype in (("anchor_id", "int64"), ("item_id", "Int64"), ("rank", "Int32"),
                       ("similarity", "float32"), ("is_cold", "boolean"), ("empty_list", "bool")):
        frame[col] = pd.array([r[col] for r in rows], dtype=dtype)
    return frame


if __name__ == "__main__":
    job = _read(Path(sys.argv[1]))
    if job["action"] != "sparse":
        raise ValueError("Неизвестная операция")
    _json(Path(job["out"]), _sparse_worker(Path(job["work_dir"]), Path(job["cache_dir"]), **job["params"]))
