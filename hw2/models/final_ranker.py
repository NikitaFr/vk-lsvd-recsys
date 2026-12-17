"""Этап 8: диагностика, OOF-аттрактивность и персональный ранжировщик."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .attractiveness import (
    _manifest, _group_ref, _resolve_ref, _inside, _sha, _pool_identity,
    _history_statistics, _PoolCursor, _features, _FEATURES,
)
from .i2i import make_candidates

_VERSION = "final-ranker-1.1"
_SOURCES = ("als", "lightgcn", "tfidf", "e5")
_KEYS = ["user_idx", "item_id"]
_PAIR_KEYS = ["anchor_id", "item_id"]
_CAND = {"user_idx": "int32", "item_id": "int64", "rank": "int32",
         "score": "float64", "n_anchors": "int32"}
_PAIRS = {"anchor_id": "int64", "item_id": "int64", "base_rank": "int32",
          "base_rrf": "float64", "relevance_score": "float32"}
_RATING = {"user_idx": "int32", "item_id": "int64", "rating": "int8"}
_ROWS = {"user_idx": "int32", "anchor_id": "int64", "item_id": "int64",
         "y": "int8", "group_id": "int64"}
FINAL_FEATURES = (
    "rrf_score", "candidate_rank", "n_anchors", "anchor_share",
    "relevance_mean", "relevance_max", "attractiveness_mean", "attractiveness_max",
    "filtered_rank_best", "filtered_rank_mean", "pair_rrf_mean", "pair_rrf_max",
    "n_sources_mean", "n_sources_max",
    *(name for s in _SOURCES for name in (
        f"{s}_anchor_share", f"{s}_inv_rank_max", f"{s}_similarity_mean",
        f"{s}_similarity_max")),
    "user_log_ratings", "user_log_positive", "user_positive_share",
    "item_log_ratings", "item_log_positive", "item_positive_share", "item_no_positive",
)
_DYN = [FINAL_FEATURES.index("attractiveness_mean"), FINAL_FEATURES.index("attractiveness_max")]
_BATCH = 50_000


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _schema(df: pd.DataFrame, spec: dict, label: str) -> None:
    for name, dtype in spec.items():
        _check(name in df and str(df[name].dtype) == dtype and not df[name].isna().any(),
               f"{label}: требуется {name} ({dtype}, без пропусков)")


def _unique(df: pd.DataFrame, keys: list[str], label: str) -> None:
    _check(not df.duplicated(keys).any(), f"{label}: повторяются ключи {keys}")


def _disjoint(a: pd.DataFrame, b: pd.DataFrame, label: str) -> None:
    _check(a[_KEYS].merge(b[_KEYS], on=_KEYS, how="inner").empty,
           f"{label}: пересечение пар")


def _files(work: Path, names: tuple[str, ...]) -> dict:
    result = {}
    for name in names:
        path = work / f"{name}.parquet"
        _check(path.is_file(), f"Нет {path}: подготовьте рабочие разбиения ДЗ")
        result[name] = _sha(path)
    return result


def _catalog(work: Path) -> tuple[np.ndarray, np.ndarray]:
    users = pd.read_parquet(work / "users.parquet")
    items = pd.read_parquet(work / "items.parquet", columns=["item_id"])
    _schema(users, {"user_idx": "int32", "user_id": "int64"}, "users")
    _schema(items, {"item_id": "int64"}, "items")
    _unique(users, ["user_idx"], "users")
    _unique(users, ["user_id"], "users")
    _unique(items, ["item_id"], "items")
    u = np.sort(users.user_idx.to_numpy())
    _check(np.array_equal(u, np.arange(len(u))), "users: user_idx не 0..N-1")
    return u, np.sort(items.item_id.to_numpy())


def _ratings(work: Path, name: str, users: np.ndarray, items: np.ndarray) -> pd.DataFrame:
    df = pd.read_parquet(work / f"{name}.parquet")
    _schema(df, _RATING, name)
    _unique(df, _KEYS, name)
    _check(df.rating.isin([0, 1]).all() and df.user_idx.isin(users).all()
           and df.item_id.isin(items).all(), f"{name}: неизвестные ID или неверные оценки")
    return df[list(_RATING)]


def _validate_candidates(df: pd.DataFrame, users: np.ndarray, items: np.ndarray,
                         history: pd.DataFrame, anchors: bool = False) -> pd.DataFrame:
    spec = _CAND if anchors else {k: v for k, v in _CAND.items() if k != "n_anchors"}
    _schema(df, spec, "кандидаты")
    _unique(df, _KEYS, "кандидаты")
    _check(df.user_idx.isin(users).all() and df.item_id.isin(items).all()
           and np.isfinite(df.score).all(), "Кандидаты: неизвестные ID или баллы")
    df = df.sort_values(["user_idx", "rank"], kind="stable").reset_index(drop=True)
    _check(np.array_equal(df["rank"].to_numpy(), df.groupby("user_idx").cumcount()+1)
           and (df["rank"] <= 100).all(), "Кандидаты: неверные ранги")
    if anchors:
        _check((df.n_anchors > 0).all(), "Кандидаты без опор")
    _disjoint(df, history, "Кандидаты/history")
    return df


def _key(identity: dict) -> str:
    raw = json.dumps([_VERSION, identity], sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _frame_hash(df: pd.DataFrame) -> str:
    # Хешируем значения каждого столбца вместе с его типом; int64 не преобразуем в float.
    h = hashlib.sha256()
    for col in df:
        h.update(str((col, str(df[col].dtype), len(df))).encode())
        h.update(pd.util.hash_pandas_object(df[col], index=False).to_numpy().tobytes())
    return h.hexdigest()


def _atomic(path: Path, write: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{uuid.uuid4().hex}.{path.name}")
    try:
        write(temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _json(path: Path, data: dict) -> None:
    _atomic(path, lambda p: p.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                                    allow_nan=False), encoding="utf-8"))


def _parquet(path: Path, df: pd.DataFrame) -> None:
    _atomic(path, lambda p: df.to_parquet(p, index=False))


def _npz(path: Path, **arrays: np.ndarray) -> None:
    _atomic(path, lambda p: np.savez(p, **arrays))


def _relative(cache: Path, path: Path) -> str:
    return str(path.resolve().relative_to(cache.resolve()))


def _final_inside(cache: Path, rel: str) -> Path:
    path = (cache / rel).resolve()
    _relative(cache / "final_ranker", path)
    return path


def _pool_ids(pool: Path, pairs: dict) -> tuple[str, str]:
    value = _pool_identity(pool, pairs)
    if isinstance(value, dict):
        return value["pool_key"], value["pool_manifest_sha"]
    return tuple(value)


def _read_stage(cache: Path, directory: Path, stage: str, *, verify_files: bool = True) -> dict:
    _relative(cache / "final_ranker", directory)
    path = directory / "manifest.json"
    _check(path.is_file(), f"Нет завершённой стадии {stage}: {directory}")
    m = json.loads(path.read_text(encoding="utf-8"))
    _check(m["stage"] == stage and m["key"] == directory.name == _key(m["identity"]),
           f"Несовместимый манифест {path}")
    for name, digest in (m["files"].items() if verify_files else ()):
        p = directory / name
        _check(p.is_file() and _sha(p) == digest, f"Повреждён артефакт {p}; повторите стадию с force=True")
    return m


def _stage(cache: Path, stage: str, identity: dict, force: bool,
           build: Callable[[Path], tuple[list[str], dict]]) -> tuple[Path, dict, bool]:
    key = _key(identity)
    d = cache / "final_ranker" / stage / key
    if (d / "manifest.json").exists() and not force:
        try:
            return d, _read_stage(cache, d, stage), True
        except (ValueError, OSError, KeyError, TypeError) as exc:
            print(f"Восстановление {stage} после ошибки {exc}", flush=True)
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").unlink(missing_ok=True)
    started = time.monotonic()
    if stage != "pair_block" or identity.get("block", 0) % 20 == 0:
        print(f"{stage}: {key[:12]}", flush=True)
    files, info = build(d)
    m = {"stage": stage, "key": key, "identity": identity, "info": info,
         "files": {name: _sha(d / name) for name in files}}
    m["info"]["build_seconds"] = time.monotonic() - started
    _json(d / "manifest.json", m)
    return d, m, False


def _info(m: dict, hit: bool, start: float) -> dict:
    result = dict(m["info"], key=m["key"], cache_hit=hit, elapsed_seconds=time.monotonic()-start)
    try:
        import resource
        result["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024)
    except (ImportError, AttributeError):
        result["peak_rss_mib"] = None
    return result


def _sources(work: Path, cache: Path, groups: Path, model_dir: Path) -> tuple[dict, dict, Path, dict]:
    try:
        _, pairs = _group_ref(cache, groups, "pairs")
        _, train = _group_ref(cache, groups, "train")
        model = _manifest(model_dir, "model")
        matrix_dir, matrix = _resolve_ref(cache, model["train_matrix_ref"], "train_matrix")
    except (FileNotFoundError, KeyError) as e:
        raise ValueError("Нужны завершённые разделы 9–10: пары, train и модель аттрактивности") from e
    i = pairs["identity"]
    _check(i["threshold"] == 0.05 and i["history_sha"] == _sha(work/"history.parquet")
           and i["items_sha"] == _sha(work/"items.parquet"), "Пары не соответствуют history/items/порогу 0.05")
    _check(train["identity"]["ratings_sha"] == _sha(work/"train.parquet")
           and train["identity"]["users_sha"] == _sha(work/"users.parquet")
           and matrix["identity"]["train_key"] == train["key"]
           and matrix["key"] == model["identity"]["train_matrix_key"]
           and train["key"] == model["identity"]["train_key"], "Модель раздела 10 не соответствует train")
    # Некоторые версии манифеста явно содержат pairs_key.
    for obj in (train["identity"], model["identity"]):
        if "pairs_key" in obj:
            _check(obj["pairs_key"] == pairs["key"], "Несовместимый кеш пар")
    _check(list(model["features"]) == list(_FEATURES) and len(_FEATURES) == 24,
           "Раздел 10: изменился порядок признаков")
    return pairs, train, matrix_dir, model


def _pair_blocks(cache: Path, pairs: dict):
    last = None
    total = 0
    for entry in pairs["blocks"]:
        b = pd.read_parquet(_inside(cache, entry["path"]), columns=list(_PAIRS))
        _schema(b, _PAIRS, "пары после фильтра")
        if not len(b):
            continue
        _unique(b, _PAIR_KEYS, "пары после фильтра")
        a = b.anchor_id.to_numpy()
        r = b.base_rank.to_numpy()
        _check((last is None or last < a[0]) and (a[1:] >= a[:-1]).all()
               and (r > 0).all() and (r <= 100).all()
               and ((a[1:] != a[:-1]) | (r[1:] > r[:-1])).all(),
               "Пары: опоры разделены, переставлены или неверный base_rank")
        _check(np.isfinite(b.base_rrf).all() and np.isfinite(b.relevance_score).all(),
               "Пары: нечисловые баллы")
        last = a[-1]
        total += len(b)
        # Режем только на границе опоры, чтобы cursor всегда видел целую опору.
        start = 0
        while start < len(b):
            end = min(start + _BATCH, len(b))
            if end < len(b) and a[end-1] == a[end]:
                end = int(np.searchsorted(a, a[end], side="left"))
            _check(end > start, "Опора превышает размер блока")
            yield b.iloc[start:end].reset_index(drop=True)
            start = end
    _check(total == int(pairs["stats"]["n_pairs_after"]), "Неполный пул после фильтра")


def _rows(matrix_dir: Path, users: np.ndarray, items: np.ndarray) -> pd.DataFrame:
    r = pd.read_parquet(matrix_dir / "rows.parquet")
    _schema(r, _ROWS, "rows раздела 10")
    _unique(r, ["user_idx", "anchor_id", "item_id"], "rows раздела 10")
    _check(r.user_idx.isin(users).all() and r.anchor_id.isin(items).all()
           and r.item_id.isin(items).all() and r.y.isin([0, 1]).all(), "rows: неверные ID/метки")
    _groups(r, ["user_idx", "anchor_id"], original=True)
    return r


def _groups(rows: pd.DataFrame, keys: list[str], original: bool = False) -> np.ndarray:
    if not len(rows):
        return np.empty(0, dtype=np.int64)
    k = rows[keys].to_numpy()
    starts = np.r_[True, (k[1:] != k[:-1]).any(axis=1)]
    g = np.cumsum(starts, dtype=np.int64)-1
    _unique(rows.loc[starts], keys, "группы: не непрерывны")
    if original:
        old = rows.group_id.to_numpy()
        _check(np.array_equal(starts, np.r_[True, old[1:] != old[:-1]])
               and len(np.unique(old)) == int(g[-1])+1, "group_id не соответствует ключу группы")
    y = rows.y.to_numpy()
    n = np.bincount(g)
    pos = np.bincount(g, weights=y)
    _check(((pos > 0) & (pos < n)).all(), "Обучающие группы должны содержать оба класса")
    return g


def _prepare(work_dir: Path, cache_dir: Path, groups_dir: Path, model_dir: Path,
             seed: int, threads: int, force: bool) -> tuple[Path, dict]:
    start = time.monotonic()
    work, cache = work_dir, cache_dir
    shas = _files(work, ("users", "items", "history", "train"))
    users, items = _catalog(work)
    h = _ratings(work, "history", users, items)
    t = _ratings(work, "train", users, items)
    _disjoint(h, t, "history/train")
    pairs, train, matrix_dir, model = _sources(work, cache, groups_dir, model_dir)
    cid = {"pairs_key": pairs["key"], "history": shas["history"],
           "items": shas["items"], "users": shas["users"], "m": 100}
    def build_candidates(d: Path):
        n = int(pairs["stats"]["n_pairs_after"])
        a, b = np.empty(n, np.int64), np.empty(n, np.int64)
        rank, sim = np.empty(n, np.int32), np.empty(n, np.float32)
        offset = 0
        for block in _pair_blocks(cache, pairs):
            end = offset + len(block)
            a[offset:end], b[offset:end] = block.anchor_id, block.item_id
            rank[offset:end] = block.groupby("anchor_id", sort=False).cumcount()+1
            sim[offset:end] = block.base_rrf.to_numpy(dtype=np.float32)
            offset = end
        _check(np.isin(a, items).all() and np.isin(b, items).all(), "Пары: неизвестная статья")
        neighbors = pd.DataFrame({"anchor_id": a, "item_id": b, "rank": rank, "similarity": sim}, copy=False)
        c = _validate_candidates(make_candidates(h, neighbors, m=100), users, items, h, True)
        _parquet(d/"candidates.parquet", c)
        return ["candidates.parquet"], {"n_pairs": len(c)}
    cd, cm, _ = _stage(cache, "candidates", cid, force, build_candidates)
    def build_folds(d: Path):
        fold = np.empty(len(users), dtype=np.int8)
        for f, idx in enumerate(np.array_split(np.random.default_rng(seed).permutation(users), 3)):
            fold[idx] = f
        _parquet(d/"folds.parquet", pd.DataFrame({"user_idx": users, "fold": fold}))
        return ["folds.parquet"], {"n_users": len(users)}
    fd, fm, _ = _stage(cache, "folds", {"users": shas["users"], "seed": seed, "n_folds": 3},
                       force, build_folds)
    identity = {"candidates_key": cm["key"], "folds_key": fm["key"], "shas": shas,
                "pairs_key": pairs["key"], "train_key": train["key"], "seed": seed,
                "rows_sha": _sha(matrix_dir/"rows.parquet")}
    def build(d: Path):
        c = pd.read_parquet(cd/"candidates.parquet")
        f = pd.read_parquet(fd/"folds.parquet").fold.to_numpy()
        observed = c[_KEYS].merge(t, on=_KEYS, how="inner", validate="one_to_one")
        u = observed.user_idx.to_numpy()
        n = np.bincount(u, minlength=len(users))
        pos = np.bincount(u, weights=observed.rating, minlength=len(users)).astype(np.int64)
        neg = n-pos
        mixed = (pos > 0) & (neg > 0)
        size = n[mixed]
        lists = np.bincount(c.user_idx, minlength=len(users))
        r = _rows(matrix_dir, users, items)
        rf = f[r.user_idx.to_numpy()]
        info = {
            "n_users": len(users), "n_pairs": len(c),
            "mean_candidates": float(lists.mean()) if len(users) else 0.0,
            "n_empty_lists": int((lists == 0).sum()), "n_short_lists": int((lists < 100).sum()),
            "n_train_ratings": len(t), "n_observed": len(observed), "n_positive": int(pos.sum()),
            "n_negative": int(neg.sum()), "n_empty": int((n==0).sum()),
            "n_singleton": int((n==1).sum()), "n_pos_only_multi": int(((n>=2)&(neg==0)).sum()),
            "n_neg_only_multi": int(((n>=2)&(pos==0)).sum()), "n_mixed_users": int(mixed.sum()),
            "n_mixed_rows": int(size.sum()), "n_mixed_pos": int(pos[mixed].sum()),
            "n_mixed_neg": int(neg[mixed].sum()),
            "median_mixed_size": float(np.median(size)) if len(size) else None,
            "p95_mixed_size": float(np.percentile(size, 95)) if len(size) else None,
            "share_mixed_ge10": float((size>=10).mean()) if len(size) else None,
            "folds": [], "warnings": [],
            "candidates_dir": _relative(cache, cd), "folds_dir": _relative(cache, fd),
            "pool_identity": pairs["identity"],
        }
        for fold in range(3):
            mask = f == fold
            rr = r.loc[rf != fold]
            info["folds"].append({"fold": fold, "n_users": int(mask.sum()),
                "n_mixed_users": int((mask & mixed).sum()), "n_mixed_rows": int(n[mask & mixed].sum()),
                "n_oof_train_groups": len(rr[["user_idx","anchor_id"]].drop_duplicates()),
                "n_oof_train_rows": len(rr)})
        if not info["n_mixed_users"]:
            info["warnings"].append("Нет смешанных групп финального обучения: fit невозможен.")
        if any(not f["n_oof_train_groups"] for f in info["folds"]):
            info["warnings"].append("Нет смешанных групп для одной из OOF-моделей.")
        obs = observed.loc[mixed[u]].sort_values(_KEYS).reset_index(drop=True)
        _parquet(d/"observed.parquet", obs)
        return ["observed.parquet"], info
    d, m, hit = _stage(cache, "prepare", identity, force, build)
    return d, _info(m, hit, start)


def _prepared(cache: Path, prepared: Path, work: Path, pairs: dict,
              seed: int | None = None) -> tuple[dict, pd.DataFrame, np.ndarray, pd.DataFrame]:
    m = _read_stage(cache, prepared, "prepare")
    _check(m["identity"]["shas"] == _files(work, ("users", "items", "history", "train"))
           and m["identity"]["pairs_key"] == pairs["key"]
           and (seed is None or m["identity"]["seed"] == seed), "prepare устарел: повторите диагностику")
    cd, fd = (_final_inside(cache, m["info"][k]) for k in ("candidates_dir", "folds_dir"))
    cm, fm = _read_stage(cache, cd, "candidates"), _read_stage(cache, fd, "folds")
    _check(cm["key"] == m["identity"]["candidates_key"] and fm["key"] == m["identity"]["folds_key"],
           "Несовместимые кандидаты/фолды")
    c = pd.read_parquet(cd/"candidates.parquet")
    f = pd.read_parquet(fd/"folds.parquet")
    _schema(f, {"user_idx":"int32","fold":"int8"}, "folds")
    _check(np.array_equal(f.user_idx, np.arange(len(f))) and f.fold.isin([0,1,2]).all(), "Неверная карта фолдов")
    return m, c, f.fold.to_numpy(), pd.read_parquet(prepared/"observed.parquet")


def _pair_features(work: Path, cache: Path, pool: Path, pairs: dict, force: bool):
    pool_key, pool_sha = _pool_ids(pool, pairs)
    identity = {"pairs_key": pairs["key"], "pool_key": pool_key, "pool_sha": pool_sha,
                "history_sha": pairs["identity"]["history_sha"], "features": list(_FEATURES)}
    def build(d: Path):
        stats = _history_statistics(work, pairs)
        cursor = _PoolCursor(pool)
        refs = []
        offset = 0
        for i, b in enumerate(_pair_blocks(cache, pairs)):
            ident = {"pair_features": _key(identity), "block": i, "keys": _frame_hash(b)}
            # При возобновлении cursor может пропустить уже завершённый блок.
            def block_build(bd: Path):
                joined = cursor.match(b)
                x, _ = _features(joined, stats)
                if isinstance(x, pd.DataFrame):
                    _check(list(x.columns) == list(_FEATURES), "Изменился порядок признаков pairs")
                x = np.asarray(x, dtype=np.float32)
                _check(x.shape == (len(b), len(_FEATURES)), "Неполные признаки пары")
                r = (b.groupby("anchor_id", sort=False).cumcount()+1).to_numpy(dtype=np.int32)
                _npz(bd/"block.npz", anchor=b.anchor_id.to_numpy(), item=b.item_id.to_numpy(),
                     base_rank=b.base_rank.to_numpy(), rank=r, x=x)
                return ["block.npz"], {"n_pairs": len(b)}
            bd, bm, _ = _stage(cache, "pair_block", ident, force, block_build)
            refs.append({"dir": _relative(cache, bd), "key": bm["key"], "offset": offset, "n": len(b)})
            offset += len(b)
        return [], {"blocks": refs, "n_pairs": offset}
    d, manifest, hit = _stage(cache, "pair_features", identity, force, build)
    if hit:
        try:
            for ref in manifest["info"]["blocks"]:
                block = _read_stage(cache, _final_inside(cache,ref["dir"]), "pair_block")
                _check(block["key"] == ref["key"], "Повреждён блок признаков")
        except (ValueError, OSError, KeyError, TypeError):
            return _stage(cache, "pair_features", identity, True, build)
    return d, manifest, hit


def _load_pairs(cache: Path, m: dict):
    n = m["info"]["n_pairs"]
    a, b = np.empty(n, np.int64), np.empty(n, np.int64)
    rank, base_rank = np.empty(n, np.int32), np.empty(n, np.int32)
    x = np.empty((n, len(_FEATURES)), dtype=np.float32)
    for ref in m["info"]["blocks"]:
        d = _final_inside(cache, ref["dir"])
        bm = _read_stage(cache, d, "pair_block")
        _check(bm["key"] == ref["key"], "Не совпадает блок признаков")
        s = slice(ref["offset"], ref["offset"]+ref["n"])
        with np.load(d/"block.npz") as z:
            a[s], b[s], rank[s], base_rank[s], x[s] = z["anchor"], z["item"], z["rank"], z["base_rank"], z["x"]
    return a, b, rank, base_rank, x


def _links(c: pd.DataFrame, history: pd.DataFrame, a: np.ndarray, b: np.ndarray):
    # Индекс диапазонов по опорам; поиск только по небольшому списку пользователя.
    anchors, starts = np.unique(a, return_index=True)
    ends = np.r_[starts[1:], len(a)]
    ranges = dict(zip(anchors, zip(starts, ends)))
    positive = history.loc[history.rating == 1].groupby("user_idx").item_id
    pos = {u: g.to_numpy() for u, g in positive}
    c_rows, p_rows = [], []
    for u, g in c.groupby("user_idx", sort=False):
        ids = g.item_id.to_numpy()
        order = np.argsort(ids)
        ids = ids[order]
        ix = g.index.to_numpy()[order]
        for anchor in pos.get(u, ()):
            bounds = ranges.get(anchor)
            if bounds is None:
                continue
            start, end = bounds
            v = b[start:end]
            j = np.searchsorted(ids, v)
            good = j < len(ids)
            j0 = np.flatnonzero(good)
            j0 = j0[ids[j[j0]] == v[j0]]
            if len(j0):
                c_rows.append(ix[j[j0]].astype(np.int32))
                p_rows.append((start+j0).astype(np.int32))
    ci = np.concatenate(c_rows) if c_rows else np.empty(0, np.int32)
    pi = np.concatenate(p_rows) if p_rows else np.empty(0, np.int32)
    _check(np.array_equal(np.bincount(ci, minlength=len(c)), c.n_anchors.to_numpy()),
           "Число опор не совпадает с n_anchors")
    return ci, pi


def _aggregate(c: pd.DataFrame, history: pd.DataFrame, ci: np.ndarray,
               pi: np.ndarray, x: np.ndarray, rank: np.ndarray,
               dynamic: np.ndarray) -> pd.DataFrame:
    n = len(c)
    counts = np.bincount(ci, minlength=n)
    _check(np.array_equal(counts, c.n_anchors.to_numpy()), "Неполное покрытие опор")
    _check(len(dynamic) == len(ci) and np.isfinite(dynamic).all(), "Неполные баллы аттрактивности")
    def agg(values: np.ndarray, how: str):
        v = np.asarray(values, dtype=np.float64)
        ok = ~np.isnan(v)
        ids = ci[ok]
        if how == "mean":
            count = np.bincount(ids, minlength=n)
            return np.divide(np.bincount(ids, weights=v[ok], minlength=n), count,
                             out=np.full(n, np.nan), where=count>0)
        out = np.full(n, -np.inf if how == "max" else np.inf)
        (np.maximum.at if how == "max" else np.minimum.at)(out, ids, v[ok])
        out[~np.isfinite(out)] = np.nan
        return out
    def col(name: str):
        return x[pi, list(_FEATURES).index(name)]
    def stat(key: str, ids: pd.Series):
        s = history.groupby(key).rating.agg(["size", "sum"]).reindex(ids.to_numpy(), fill_value=0)
        size, pos = s["size"].to_numpy(), s["sum"].to_numpy()
        share = np.divide(pos, size, out=np.zeros(n), where=size>0)
        return np.log1p(size), np.log1p(pos), share, pos
    ur, up, us, positive = stat("user_idx", c.user_idx)
    ir, ip, iss, ipos = stat("item_id", c.item_id)
    _check((positive >= counts).all(), "Число опор превышает положительную историю")
    result = {
        "rrf_score": c.score.to_numpy(), "candidate_rank": c["rank"].to_numpy(),
        "n_anchors": counts, "anchor_share": np.divide(counts, positive, out=np.zeros(n), where=positive>0),
        "relevance_mean": agg(col("relevance_score"), "mean"),
        "relevance_max": agg(col("relevance_score"), "max"),
        "attractiveness_mean": agg(dynamic, "mean"), "attractiveness_max": agg(dynamic, "max"),
        "filtered_rank_best": agg(rank[pi], "min"), "filtered_rank_mean": agg(rank[pi], "mean"),
        "pair_rrf_mean": agg(col("rrf"), "mean"), "pair_rrf_max": agg(col("rrf"), "max"),
        "n_sources_mean": agg(col("n_sources"), "mean"), "n_sources_max": agg(col("n_sources"), "max"),
    }
    for s in _SOURCES:
        present = col(f"has_{s}")
        similarity = col(f"sim_{s}").copy()
        similarity[present == 0] = np.nan
        result.update({f"{s}_anchor_share": agg(present, "mean"),
                       f"{s}_inv_rank_max": agg(col(f"inv_rank_{s}"), "max"),
                       f"{s}_similarity_mean": agg(similarity, "mean"),
                       f"{s}_similarity_max": agg(similarity, "max")})
    result.update(user_log_ratings=ur, user_log_positive=up, user_positive_share=us,
                  item_log_ratings=ir, item_log_positive=ip, item_positive_share=iss,
                  item_no_positive=(ipos==0).astype(np.float32))
    return pd.DataFrame(result, columns=FINAL_FEATURES, dtype=np.float64)


def _params(seed: int, threads: int) -> dict:
    return dict(loss_function="YetiRank", iterations=150, depth=5, learning_rate=0.1,
                random_seed=seed, thread_count=threads, task_type="CPU",
                allow_writing_files=False, verbose=False, use_best_model=False)


def _fit_model(d: Path, x: pd.DataFrame, rows: pd.DataFrame, g: np.ndarray,
               params: dict, threads: int) -> None:
    from catboost import CatBoostRanker, Pool
    _check(len(x) == len(rows) == len(g) and len(g)>0, "Нет пригодных строк обучения")
    model = CatBoostRanker(**params)
    model.fit(Pool(x, label=rows.y.to_numpy(), group_id=g, thread_count=threads))
    _atomic(d/"model.cbm", lambda p: model.save_model(str(p)))


def _predict(model_path: Path, x: pd.DataFrame, threads: int) -> np.ndarray:
    from catboost import CatBoostRanker, Pool
    model = CatBoostRanker()
    model.load_model(str(model_path))
    result = np.empty(len(x), np.float64)
    for start in range(0, len(x), _BATCH):
        end = min(start+_BATCH, len(x))
        result[start:end] = model.predict(Pool(x.iloc[start:end], thread_count=threads),
                                          thread_count=threads)
    _check(np.isfinite(result).all(), "Модель вернула нечисловые прогнозы")
    return result


def _link_stage(cache: Path, cm: dict, pm: dict, c: pd.DataFrame,
                h: pd.DataFrame, a: np.ndarray, b: np.ndarray, force: bool):
    identity = {"candidates_key": cm["identity"]["candidates_key"], "pair_features_key": pm["key"]}
    def build(d: Path):
        ci, pi = _links(c, h, a, b)
        _npz(d/"links.npz", ci=ci, pi=pi)
        return ["links.npz"], {"n_links": len(ci)}
    return _stage(cache, "links", identity, force, build)


def _fit(work_dir: Path, cache_dir: Path, pool_dir: Path, groups_dir: Path,
         model_dir: Path, prepared_dir: Path, seed: int, threads: int,
         force: bool) -> tuple[Path, dict]:
    from catboost import __version__ as cb_version
    start = time.monotonic()
    work, cache = work_dir, cache_dir
    pairs, train, matrix_dir, source_model = _sources(work, cache, groups_dir, model_dir)
    prepared, c, fold, observed = _prepared(cache, prepared_dir, work, pairs, seed)
    _check(prepared["identity"]["train_key"] == train["key"]
           and prepared["identity"]["rows_sha"] == _sha(matrix_dir/"rows.parquet"),
           "Изменилась train-матрица: повторите prepare")
    _check(prepared["info"]["n_mixed_users"] > 0 and
           all(f["n_oof_train_groups"] > 0 for f in prepared["info"]["folds"]),
           "Нет смешанных групп финального обучения или OOF; изучите prepare_final")
    params = _params(seed, threads)
    users, items = _catalog(work)
    h = _ratings(work, "history", users, items)
    _validate_candidates(c, users, items, h, True)
    # Внешний ключ описывает все входы, но ключ отдельной OOF-модели зависит
    # только от её собственного обучающего подмножества.
    identity = {"prepare_key": prepared["key"], "pairs_key": pairs["key"],
                "train_key": train["key"], "matrix_x_sha": _sha(matrix_dir/"X.parquet"),
                "matrix_rows_sha": _sha(matrix_dir/"rows.parquet"),
                "model_key": source_model["key"], "model_sha": source_model["artifacts"][0]["sha256"],
                "pool_key": pairs["identity"]["pool_key"],
                "pool_manifest_sha": pairs["identity"]["pool_manifest_sha"],
                "params": params, "catboost_version": cb_version,
                "pair_features": list(_FEATURES), "features": list(FINAL_FEATURES)}
    def build(d: Path):
        r = _rows(matrix_dir, users, items)
        train_ratings = _ratings(work, "train", users, items)
        checked = r[["user_idx","item_id","y"]].merge(train_ratings,on=_KEYS,how="left",validate="many_to_one")
        _check(checked.rating.notna().all() and (checked.y == checked.rating).all(),
               "Метки rows раздела 10 не соответствуют train")
        anchors_history = h.loc[h.rating==1,["user_idx","item_id"]].rename(columns={"item_id":"anchor_id"})
        checked_anchors = r[["user_idx","anchor_id"]].drop_duplicates().merge(
            anchors_history,on=["user_idx","anchor_id"],how="left",indicator=True,validate="one_to_one")
        _check(checked_anchors["_merge"].eq("both").all(), "В rows есть неположительная опора")
        raw_x = pd.read_parquet(matrix_dir/"X.parquet")
        _check(list(raw_x.columns) == list(_FEATURES) and len(raw_x)==len(r),
               "X и rows раздела 10 не согласованы")
        pd_, pm, pair_hit = _pair_features(work, cache, pool_dir, pairs, force)
        a, b, rank, _, px = _load_pairs(cache, pm)
        ld, lm, link_hit = _link_stage(cache, prepared, pm, c, h, a, b, force)
        with np.load(ld/"links.npz") as z:
            ci, pi = z["ci"], z["pi"]
        # Только реальные наблюдения смешанных пользователей.
        obs = observed.sort_values(_KEYS).reset_index(drop=True)
        obs["y"] = obs.rating.astype(np.int8)
        obs["group_id"] = _groups(obs, ["user_idx"])
        info0 = prepared["info"]
        _check(len(obs) == info0["n_mixed_rows"] and int(obs.y.sum()) == info0["n_mixed_pos"]
               and len(obs)-int(obs.y.sum()) == info0["n_mixed_neg"], "Диагностика и train не совпали")
        fixed = c.reset_index(names="candidate_index")
        oi = obs[_KEYS].merge(fixed, on=_KEYS, how="left", validate="one_to_one")
        _check(oi.candidate_index.notna().all(), "Обучающая строка не входит в фиксированный топ")
        remap = np.full(len(c), -1, dtype=np.int32)
        remap[oi.candidate_index.to_numpy(dtype=np.int64)] = np.arange(len(obs), dtype=np.int32)
        select = remap[ci] >= 0
        oc, op = remap[ci[select]], pi[select]
        ocand = oi[list(_CAND)].reset_index(drop=True)
        of = fold[obs.user_idx.to_numpy()]
        rf = fold[r.user_idx.to_numpy()]
        audits, predictions = [], []
        dynamic = np.full(len(oc), np.nan, np.float64)
        for f in range(3):
            mask = rf != f
            rr, xx = r.loc[mask].reset_index(drop=True), raw_x.loc[mask].reset_index(drop=True)
            _check(not np.intersect1d(rr.user_idx.unique(), users[fold==f]).size,
                   "Пересечение пользователей OOF")
            gg = _groups(rr, ["user_idx","anchor_id"], original=True)
            rr["group_id"] = gg
            mid = {"fold": f, "rows": _frame_hash(rr), "x": _frame_hash(xx),
                   "params": params, "catboost_version": cb_version, "features": list(_FEATURES)}
            def model_build(md: Path):
                _fit_model(md, xx, rr, gg, params, threads)
                return ["model.cbm"], {"n_train_rows": len(rr), "n_train_groups": int(gg[-1])+1}
            md, mm, mh = _stage(cache, "oof_model", mid, force, model_build)
            del rr, xx, gg
            take = of[oc] == f
            unique, inverse = np.unique(op[take], return_inverse=True)
            predicted = np.empty(len(unique), np.float64)
            pkeys = []
            # Отдельный чекпоинт каждого пакета прогнозов фолда.
            for j in range(0, len(unique), _BATCH):
                idx = unique[j:j+_BATCH]
                pid = {"fold": f, "model_key": mm["key"], "model_sha": mm["files"]["model.cbm"],
                       "pair_features_key": pm["key"],
                       "indices_sha": hashlib.sha256(idx.tobytes()).hexdigest()}
                def pred_build(dd: Path):
                    pred = _predict(md/"model.cbm", pd.DataFrame(px[idx], columns=_FEATURES), threads)
                    _npz(dd/"pred.npz", pair_index=idx, score=pred)
                    return ["pred.npz"], {"n_pairs": len(idx)}
                dd, dm, _ = _stage(cache, "oof_prediction", pid, force, pred_build)
                with np.load(dd/"pred.npz") as z:
                    _check(np.array_equal(z["pair_index"], idx), "Неверный индекс OOF-прогноза")
                    predicted[j:j+len(idx)] = z["score"]
                pkeys.append(dm["key"])
            dynamic[take] = predicted[inverse]
            predictions.append(pkeys)
            audits.append({"fold": f, "model_key": mm["key"], "model_sha": mm["files"]["model.cbm"], "model_cache_hit": mh,
                           "n_train_rows": mm["info"]["n_train_rows"],
                           "n_train_groups": mm["info"]["n_train_groups"],
                           "n_predict_users": int(obs.loc[of==f,"user_idx"].nunique()),
                           "n_predict_rows": int((of==f).sum()), "n_predict_pairs": len(unique)})
        _check(np.isfinite(dynamic).all(), "OOF: не все связи получили прогноз своего фолда")
        mat_id = {"prepare_key": prepared["key"], "links_key": lm["key"], "features": list(FINAL_FEATURES),
                  "oof_models": [au["model_key"] for au in audits], "predictions": predictions}
        def matrix_build(td: Path):
            xx = _aggregate(ocand, h, oc, op, px, rank, dynamic)
            rows = obs[_KEYS+["y","group_id"]].copy()
            rows["fold"] = of.astype(np.int8)
            _parquet(td/"X.parquet", xx)
            _parquet(td/"rows.parquet", rows)
            return ["X.parquet","rows.parquet"], {"n_rows": len(rows), "n_features": len(FINAL_FEATURES)}
        td, tm, th = _stage(cache, "final_matrix", mat_id, force, matrix_build)
        xx = pd.read_parquet(td/"X.parquet")
        rows = pd.read_parquet(td/"rows.parquet")
        gg = _groups(rows, ["user_idx"], original=True)
        _fit_model(d, xx, rows, gg, params, threads)
        return ["model.cbm"], {
            "n_users": int(obs.user_idx.nunique()), "n_rows": len(obs), "n_positive": int(obs.y.sum()),
            "n_negative": len(obs)-int(obs.y.sum()), "features": list(FINAL_FEATURES),
            "params": params, "catboost_version": cb_version, "folds": audits,
            "pair_features_dir": _relative(cache, pd_), "pair_features_key": pm["key"],
            "links_dir": _relative(cache, ld), "links_key": lm["key"],
            "matrix_dir": _relative(cache, td), "matrix_key": tm["key"],
            "pair_features_cache_hit": pair_hit, "links_cache_hit": link_hit, "matrix_cache_hit": th}
    d, m, hit = _stage(cache, "fit", identity, force, build)
    if hit:
        for dir_field, key_field, stage_name in (
            ("pair_features_dir","pair_features_key","pair_features"),
            ("links_dir","links_key","links"),
            ("matrix_dir","matrix_key","final_matrix"),
        ):
            child = _read_stage(cache,_final_inside(cache,m["info"][dir_field]),stage_name)
            _check(child["key"] == m["info"][key_field], "Несовместимый зависимый артефакт")
            if stage_name == "pair_features":
                _pair_features(work, cache, pool_dir, pairs, False)
    return d, _info(m, hit, start)


def _full_scores(cache: Path, scores: dict, a: np.ndarray, b: np.ndarray,
                 base_rank: np.ndarray, x: np.ndarray) -> np.ndarray:
    # Обычный случай — те же пары в том же порядке при произвольных границах блоков.
    offset = 0
    order = None
    result = np.full(len(a), np.nan, dtype=np.float64)
    rel = x[:, list(_FEATURES).index("relevance_score")]
    for entry in scores["blocks"]:
        from pyarrow.parquet import ParquetFile
        pf = ParquetFile(_inside(cache, entry["path"]))
        spec = {"anchor_id":"int64","item_id":"int64","base_rank":"int32",
                "relevance_score":"float32","popularity":"int64","attractiveness_score":"float64"}
        for batch in pf.iter_batches(batch_size=_BATCH, columns=list(spec)):
            block = batch.to_pandas()
            _schema(block, spec, "scores")
            _unique(block, _PAIR_KEYS, "scores")
            end = offset + len(block)
            ix = slice(offset, end)
            offset = end
            if not (np.array_equal(a[ix], block.anchor_id) and np.array_equal(b[ix], block.item_id)):
                if order is None:
                    dtype = np.dtype([("a", "<i8"), ("b", "<i8")])
                    keys = np.empty(len(a), dtype=dtype)
                    keys["a"], keys["b"] = a, b
                    order = np.argsort(keys, order=["a","b"])
                    sorted_keys = keys[order]
                    _check(not (sorted_keys[1:] == sorted_keys[:-1]).any(), "Повтор пары в индексе")
                q = np.empty(len(block), dtype=dtype)
                q["a"], q["b"] = block.anchor_id, block.item_id
                j = np.searchsorted(sorted_keys, q)
                _check((j<len(a)).all() and (sorted_keys[j]==q).all(), "scores: чужие пары")
                ix = order[j]
            _check(np.isnan(result[ix]).all() and np.array_equal(base_rank[ix], block.base_rank)
                   and np.array_equal(rel[ix], block.relevance_score.to_numpy())
                   and np.isfinite(block.attractiveness_score).all(), "scores: дубли или несовместимые баллы")
            result[ix] = block.attractiveness_score.to_numpy()
    _check(np.isfinite(result).all(), "scores: неполное покрытие пар")
    return result


def _check_scores(scores: dict, identity: dict) -> None:
    # В раннем варианте раздела 10 train_key не дублировался в scores.
    # Тогда его однозначно задают model_key/model_sha проверенной исходной модели.
    expected = {k: identity[k] for k in ("pairs_key","model_key","model_sha")}
    if "train_key" in scores["identity"]:
        expected["train_key"] = identity["train_key"]
    _check(all(scores["identity"].get(k)==v for k,v in expected.items()),
           "Полные прогнозы раздела 10 не соответствуют использованной модели/парам")


def _score(work_dir: Path, cache_dir: Path, groups_dir: Path, scores_dir: Path,
           prepared_dir: Path, final_dir: Path, threads: int, force: bool) -> tuple[Path, dict]:
    from catboost import __version__ as cb_version
    start = time.monotonic()
    work, cache = work_dir, cache_dir
    pairs = _group_ref(cache, groups_dir, "pairs")[1]
    train = _group_ref(cache, groups_dir, "train")[1]
    prepared, c, _, _ = _prepared(cache, prepared_dir, work, pairs)
    final = _read_stage(cache, final_dir, "fit")
    _check(final["identity"]["prepare_key"] == prepared["key"]
           and final["identity"]["train_key"] == train["key"]
           and final["identity"]["pairs_key"] == pairs["key"]
           and final["identity"]["features"] == list(FINAL_FEATURES)
           and final["identity"]["catboost_version"] == cb_version, "Несовместимая финальная модель")
    scores = _manifest(scores_dir, "scores")
    _check_scores(scores, final["identity"])
    identity = {"prepare_key": prepared["key"], "final_key": final["key"],
                "final_sha": final["files"]["model.cbm"], "scores_key": scores["key"],
                "score_blocks": scores["blocks"], "scores_identity": scores["identity"],
                "threads": threads, "catboost_version": cb_version, "features": list(FINAL_FEATURES)}
    def build(d: Path):
        users, items = _catalog(work)
        h = _ratings(work, "history", users, items)
        _validate_candidates(c, users, items, h, True)
        pm = _read_stage(cache, _final_inside(cache, final["info"]["pair_features_dir"]), "pair_features")
        lm = _read_stage(cache, _final_inside(cache, final["info"]["links_dir"]), "links")
        _check(pm["key"] == final["info"]["pair_features_key"] and lm["key"] == final["info"]["links_key"],
               "Несовместимые признаки/связи")
        a, b, rank, base_rank, px = _load_pairs(cache, pm)
        with np.load(_final_inside(cache, final["info"]["links_dir"])/"links.npz") as z:
            ci, pi = z["ci"], z["pi"]
        full = _full_scores(cache, scores, a, b, base_rank, px)
        xx = _aggregate(c, h, ci, pi, px, rank, full[pi])
        pred = _predict(final_dir/"model.cbm", xx, threads)
        out = c.rename(columns={"rank":"base_rank","score":"base_score"}).copy()
        out["score"] = pred
        out = out.sort_values(["user_idx","score","base_rank","item_id"],
                              ascending=[True,False,True,True], kind="stable").reset_index(drop=True)
        out["rank"] = (out.groupby("user_idx").cumcount()+1).astype(np.int32)
        out = _validate_candidates(out, users, items, h, True)
        _check(len(out)==len(c) and len(out[_KEYS].merge(c[_KEYS], on=_KEYS))==len(c),
               "Состав фиксированного пула изменился")
        _parquet(d/"ranked.parquet", out)
        return ["ranked.parquet"], {"n_users": len(users), "n_pairs": len(out),
            "n_empty_lists": len(users)-out.user_idx.nunique(), "mean_candidates": len(out)/max(len(users),1),
            "source_identity": {k: final["identity"][k] for k in ("train_key","pairs_key","model_key","model_sha")}}
    d, m, hit = _stage(cache, "score", identity, force, build)
    return d, _info(m, hit, start)


def _run(stage: str, args: dict, gcn: pd.DataFrame | None = None) -> tuple[Path, dict]:
    """Запуск отдельного процесса под эксклюзивной блокировкой кеша."""
    import fcntl
    cache = Path(args["cache_dir"]).resolve()
    root = cache/"final_ranker"
    root.mkdir(parents=True, exist_ok=True)
    args = {k: str(Path(v).resolve()) if k.endswith("_dir") else v for k,v in args.items()}
    threads = args["threads"]
    _check(isinstance(threads,int) and 1 <= threads <= 2, "threads должен быть 1 или 2")
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
                 "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS","ARROW_NUM_THREADS","ARROW_IO_THREADS"):
        env[name] = str(threads)
    with (root/"stage.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        run = root/"runs"/uuid.uuid4().hex
        run.mkdir(parents=True)
        log = run/"stage.log"
        if gcn is not None:
            import pyarrow as pa
            import pyarrow.parquet as pq
            _atomic(run/"gcn.parquet", lambda path: pq.write_table(
                pa.Table.from_pandas(gcn, preserve_index=False, nthreads=threads), path))
            args["gcn_path"] = str(run/"gcn.parquet")
        request = run/"request.json"
        _json(request, {"stage": stage, "args":args})
        print(f"Этап {stage}; лог: {log}", flush=True)
        p = None
        try:
            with log.open("w", encoding="utf-8") as stream:
                p = subprocess.Popen([sys.executable,"-u","-m","models.final_ranker",str(request)],
                    cwd=Path(__file__).resolve().parent.parent, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
                for line in p.stdout:
                    stream.write(line)
                    stream.flush()
                    print(line.rstrip(), flush=True)
                if p.wait():
                    raise RuntimeError(f"Этап {stage} завершился с ошибкой ({p.returncode}); лог: {log}")
            answer = json.loads((run/"result.json").read_text(encoding="utf-8"))
            return Path(answer["directory"]), dict(answer["info"], log_path=str(log))
        except BaseException:
            if p is not None and p.poll() is None:
                import signal
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
            raise
        finally:
            (run/"gcn.parquet").unlink(missing_ok=True)


def prepare_final(work_dir: Path, cache_dir: Path, groups_dir: Path, model_dir: Path, *,
                  seed: int = 42, threads: int = 2, force: bool = False) -> tuple[Path, dict]:
    """Зафиксировать топ-100, фолды и диагностику обучающих групп без обучения."""
    return _run("prepare", locals())


def fit_final(work_dir: Path, cache_dir: Path, pool_dir: Path, groups_dir: Path,
              model_dir: Path, prepared_dir: Path, *, seed: int = 42,
              threads: int = 2, force: bool = False) -> tuple[Path, dict]:
    """Обучить три OOF-модели аттрактивности и один персональный CatBoostRanker."""
    return _run("fit", locals())


def score_final(work_dir: Path, cache_dir: Path, groups_dir: Path, scores_dir: Path,
                prepared_dir: Path, final_dir: Path, *, threads: int = 2,
                force: bool = False) -> tuple[Path, dict]:
    """Переранжировать фиксированные списки полными прогнозами без чтения validation."""
    return _run("score", locals())


def _main() -> None:
    import pyarrow as pa
    from threadpoolctl import threadpool_limits
    request = Path(sys.argv[1])
    data = json.loads(request.read_text(encoding="utf-8"))
    args = {k: Path(v) if k.endswith("_dir") or k=="gcn_path" else v for k,v in data["args"].items()}
    threads = args["threads"]
    pa.set_cpu_count(threads)
    pa.set_io_thread_count(threads)
    with threadpool_limits(limits=threads):
        stage = data["stage"]
        if stage == "compare":
            from .final_experiment import _compare
            fn = _compare
        else:
            fn = {"prepare": _prepare, "fit": _fit, "score": _score}[stage]
        directory, info = fn(**args)
    _json(request.parent/"result.json", {"directory":str(directory), "info":info})


if __name__ == "__main__":
    _main()
