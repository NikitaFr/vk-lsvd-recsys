"""Этап 7: наблюдаемые группы и модель аттрактивности статей."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

_VERSION = "attractiveness-v2"
_THRESHOLD = 0.05
_MAX_BLOCK = 50_000
_SOURCES = ("als", "lightgcn", "tfidf", "e5")
_KEYS = ["anchor_id", "item_id"]
_GROUP = ["user_idx", "anchor_id"]
_SCORE_TYPES = {"anchor_id": "int64", "item_id": "int64", "base_rank": "int32",
                "base_rrf": "float64", "relevance_score": "float32"}
_OBS_TYPES = {"user_idx": "int32", "anchor_id": "int64", "item_id": "int64",
              "y": "int8", "base_rank": "int32", "relevance_score": "float32"}
_PRED_TYPES = {"anchor_id": "int64", "item_id": "int64", "base_rank": "int32",
               "relevance_score": "float32", "popularity": "int64",
               "attractiveness_score": "float64"}
_RATING_TYPES = {"user_idx": "int32", "item_id": "int64", "rating": "int8"}
_FEATURES = (
    [f"{name}_{s}" for s in _SOURCES for name in ("has", "inv_rank", "sim")]
    + ["n_sources", "rrf", "base_rank", "relevance_score"]
    + [f"{side}_{name}" for side in ("anchor", "item")
       for name in ("log_ratings", "log_positive", "positive_share", "no_positive")]
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def _digest(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _atomic(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix="." + path.stem + "-", suffix=path.suffix,
                                dir=path.parent)
    os.close(fd)
    tmp = Path(temp)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, data: dict) -> None:
    _atomic(path, lambda p: p.write_text(json.dumps(data, ensure_ascii=False,
                                                   indent=2, sort_keys=True), encoding="utf-8"))


def _parquet(path: Path, frame: pd.DataFrame) -> None:
    _atomic(path, lambda p: frame.to_parquet(p, index=False, engine="pyarrow"))


def _empty(types: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=dtype) for c, dtype in types.items()})


def _types(frame: pd.DataFrame, expected: dict[str, str], name: str) -> None:
    for col, dtype in expected.items():
        _require(col in frame and str(frame[col].dtype) == dtype,
                 f"{name}: ожидается {col} {dtype}, получено "
                 f"{frame[col].dtype if col in frame else 'нет столбца'}")


def _abs(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _relative(cache: Path, path: Path) -> str:
    return path.resolve().relative_to(cache.resolve()).as_posix()


def _inside(cache: Path, rel: str) -> Path:
    path = (cache / rel).resolve()
    _require(path.is_relative_to((cache / "attractiveness").resolve()),
             f"Недопустимая ссылка в кеше: {rel}")
    return path


def _cache_for(directory: Path) -> Path:
    directory = _abs(directory)
    _require(len(directory.parents) >= 3 and directory.parent.parent.name == "attractiveness",
             f"Ожидается каталог CACHE/attractiveness/<stage>/<key>: {directory}")
    return directory.parents[2]


def _location(cache: Path, stage: str, inputs: dict) -> tuple[Path, dict]:
    identity = {"algorithm": _VERSION, "stage": stage, **inputs}
    return cache / "attractiveness" / stage / _digest(identity), identity


def _artifact(cache: Path, path: Path, **extra: Any) -> dict:
    return {"path": _relative(cache, path), "sha256": _sha(path), **extra}


def _valid_artifact(cache: Path, entry: dict) -> bool:
    try:
        path = _inside(cache, entry["path"])
        return path.is_file() and _sha(path) == entry["sha256"]
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _manifest(directory: Path, stage: str, *, verify: bool = True) -> dict:
    directory = _abs(directory)
    cache = _cache_for(directory)
    m = _json(directory / "manifest.json")
    _require(m["stage"] == stage and m["key"] == directory.name
             and m["identity"]["algorithm"] == _VERSION
             and _digest(m["identity"]) == m["key"],
             f"Несовместимый манифест {stage}: {directory}")
    if verify:
        _require(all(_valid_artifact(cache, x) for x in m["artifacts"]),
                 f"Повреждён кеш {stage}: {directory}. Повторите соответствующий этап.")
    return m


def _hit(directory: Path, stage: str, force: bool) -> dict | None:
    if force:
        return None
    try:
        return _manifest(directory, stage)
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _commit(directory: Path, identity: dict, artifacts: list[dict], **extra: Any) -> dict:
    m = {"stage": identity["stage"], "key": directory.name, "identity": identity,
         "artifacts": artifacts, **extra}
    _write_json(directory / "manifest.json", m)
    return m


def _ref(cache: Path, directory: Path) -> dict:
    return {"directory": _relative(cache, directory), "key": directory.name,
            "manifest_sha": _sha(directory / "manifest.json")}


def _resolve_ref(cache: Path, ref: dict, stage: str) -> tuple[Path, dict]:
    p = _inside(cache, ref["directory"])
    _require(p.name == ref["key"] and _sha(p / "manifest.json") == ref["manifest_sha"],
             f"Изменились метаданные {stage}: {p}. Повторите зависимый этап.")
    return p, _manifest(p, stage)


def _info(m: dict, hit: bool, start: float, **extra: Any) -> dict:
    return {"key": m["key"], "cache_hit": hit,
            "elapsed_seconds": time.perf_counter() - start, **extra}


def _peak_rss() -> float | None:
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(rss / (1024 ** 2 if sys.platform == "darwin" else 1024))
    except (ImportError, OSError, AttributeError):
        return None


def _check_threads(threads: int) -> int:
    _require(isinstance(threads, int) and not isinstance(threads, bool) and 1 <= threads <= 2,
             "threads должен быть целым числом 1 или 2")
    return threads


def _run(stage: str, cache_dir: str | Path, threads: int, **params: Any) -> dict:
    """Запускает одну стадию в отдельном интерпретаторе; данные передаются файлами."""
    threads = _check_threads(threads)
    cache = _abs(cache_dir)
    logs = cache / "attractiveness" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=stage + "-", suffix=".json", dir=logs)
    os.close(fd)
    request = Path(filename)
    response = request.with_suffix(".result.json")
    log = request.with_suffix(".log")
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
                "ARROW_NUM_THREADS"):
        env[key] = str(threads)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    payload = {"stage": stage, "cache_dir": str(cache), "threads": threads,
               "response": str(response), **params}
    _write_json(request, payload)
    try:
        with log.open("w", encoding="utf-8") as out:
            with subprocess.Popen([sys.executable, "-u", "-m", "models.attractiveness", str(request)],
                                  cwd=Path(__file__).resolve().parent.parent,
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as result:
                try:
                    for line in result.stdout:
                        out.write(line)
                        out.flush()
                        if line.startswith(("Диагностика:", "Признаки train:", "CatBoost:", "Прогноз:")):
                            print(line.rstrip(), flush=True)
                    result.wait()
                except BaseException:
                    result.terminate()
                    try:
                        result.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        result.kill()
                    raise
        if result.returncode != 0 or not response.is_file():
            with log.open(encoding="utf-8", errors="replace") as f:
                lines = [s.strip() for s in f if s.strip()]
            cause = lines[-1][:600] if lines else f"код выхода {result.returncode}"
            raise RuntimeError(f"Стадия {stage}: {cause}. Лог: {log}")
        return _json(response)
    finally:
        request.unlink(missing_ok=True)
        response.unlink(missing_ok=True)


def prepare_groups(work_dir: str | Path, cache_dir: str | Path, score_dir: str | Path, *,
                   threshold: float = 0.05, threads: int = 2,
                   force: bool = False) -> tuple[Path, dict]:
    """Проверяет входы, строит только наблюдаемые группы и диагностирует разметку."""
    _require(threshold == _THRESHOLD, "Для этапа 7 зафиксирован threshold=0.05")
    result = _run("prepare", cache_dir, threads, work_dir=str(_abs(work_dir)),
                  score_dir=str(_abs(score_dir)), threshold=threshold, force=force)
    return Path(result["directory"]), result["info"]


def fit_attractiveness(work_dir: str | Path, cache_dir: str | Path, pool_dir: str | Path,
                       groups_dir: str | Path, *, seed: int = 42, threads: int = 2,
                       force: bool = False) -> tuple[Path, dict]:
    """Обучает фиксированный CPU CatBoostRanker на смешанных группах train."""
    result = _run("fit", cache_dir, threads, work_dir=str(_abs(work_dir)),
                  pool_dir=str(_abs(pool_dir)), groups_dir=str(_abs(groups_dir)),
                  seed=seed, force=force)
    return Path(result["directory"]), result["info"]


def score_attractiveness(work_dir: str | Path, cache_dir: str | Path, pool_dir: str | Path,
                         groups_dir: str | Path, model_dir: str | Path, *,
                         threads: int = 2, force: bool = False) -> tuple[Path, dict]:
    """Считает балл ранжирования для всех пар после фиксированного фильтра."""
    result = _run("score", cache_dir, threads, work_dir=str(_abs(work_dir)),
                  pool_dir=str(_abs(pool_dir)), groups_dir=str(_abs(groups_dir)),
                  model_dir=str(_abs(model_dir)), force=force)
    return Path(result["directory"]), result["info"]


def _source_hashes(work: Path) -> dict[str, str]:
    return {name: _sha(work / f"{name}.parquet")
            for name in ("history", "train", "validation", "users", "items")}


def _load_splits(work: Path) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame]:
    users = pd.read_parquet(work / "users.parquet", columns=["user_idx", "user_id"])
    _types(users, {"user_idx": "int32", "user_id": "int64"}, "users")
    _require(not users["user_idx"].duplicated().any() and not users["user_id"].duplicated().any(),
             "users: повторяющиеся индексы или ID")
    items = pd.read_parquet(work / "items.parquet", columns=["item_id"])
    _types(items, {"item_id": "int64"}, "items")
    _require(not items["item_id"].duplicated().any(), "items: повторяющиеся ID")
    splits = {}
    keys = []
    for name in ("history", "train", "validation"):
        df = pd.read_parquet(work / f"{name}.parquet", columns=list(_RATING_TYPES))
        _types(df, _RATING_TYPES, name)
        _require(df["rating"].isin([0, 1]).all(), f"{name}: рейтинг не 0/1")
        _require(df["user_idx"].isin(users["user_idx"]).all(), f"{name}: неизвестный user_idx")
        _require(df["item_id"].isin(items["item_id"]).all(), f"{name}: неизвестный item_id")
        _require(not df.duplicated(["user_idx", "item_id"]).any(), f"{name}: дубли оценок")
        df = df.sort_values(["user_idx", "item_id"], kind="stable", ignore_index=True)
        splits[name] = df
        keys.append(df[["user_idx", "item_id"]])
    _require(not pd.concat(keys, ignore_index=True).duplicated().any(),
             "history/train/validation пересекаются по (user_idx, item_id)")
    return users, splits, items


def _score_source(work: Path, score: Path, hashes: dict) -> tuple[dict, dict]:
    from .relevance_experiment import _score_manifest

    if not (score / "manifest.json").is_file():
        raise FileNotFoundError(f"Нет прогноза раздела 9.3: {score / 'manifest.json'}")
    manifest = _score_manifest(score)
    ident = manifest["identity"]
    _require(ident["history_sha"] == hashes["history"] and ident["items_sha"] == hashes["items"],
             "Прогноз раздела 9.3 не соответствует history/items")
    for field in ("pool_key", "pool_manifest_sha"):
        _require(bool(ident[field]), f"Нет {field} в прогнозе раздела 9.3")
    return manifest, {"score_key": manifest["key"],
                      "score_manifest_sha": _sha(score / "manifest.json"),
                      "history_sha": hashes["history"], "items_sha": hashes["items"],
                      "pool_key": ident["pool_key"], "pool_manifest_sha": ident["pool_manifest_sha"]}


def _whole_blocks(frame: pd.DataFrame) -> Iterator[pd.DataFrame]:
    """Делит отсортированный блок, не разрезая опоры."""
    anchors = frame["anchor_id"].to_numpy()
    start = 0
    while start < len(frame):
        stop = min(start + _MAX_BLOCK, len(frame))
        if stop < len(frame) and anchors[stop - 1] == anchors[stop]:
            stop = int(np.searchsorted(anchors, anchors[stop], side="left"))
        _require(stop > start, "Опора превышает максимальный размер блока")
        yield frame.iloc[start:stop]
        start = stop


def _check_anchor_order(frame: pd.DataFrame, last: int | None, name: str) -> int | None:
    if frame.empty:
        return last
    a = frame["anchor_id"].to_numpy()
    _require(np.all(a[1:] >= a[:-1]) and (last is None or int(a[0]) > last),
             f"{name}: нарушен порядок/целостность опор между блоками")
    _require(not frame.duplicated(_KEYS).any(), f"{name}: повтор пары статей")
    _require(np.all(a != frame["item_id"].to_numpy()), f"{name}: самоссылка")
    return int(a[-1])


def _prepare_pairs(cache: Path, score: Path, source: dict, inputs: dict, positive: pd.DataFrame,
                   items: pd.DataFrame, threshold: float, force: bool) -> tuple[Path, dict, bool]:
    from .relevance_experiment import _score_frames

    directory, identity = _location(cache, "pairs", {**inputs, "threshold": threshold})
    old = _hit(directory, "pairs", force)
    if old is not None:
        return directory, old, True
    n_before = n_after = n_anchors = 0
    last = None
    artifacts = []
    known_anchors = pd.Index(positive["item_id"].unique())
    known_items = pd.Index(items["item_id"])
    for i, frame in enumerate(_score_frames(score, source, list(_SCORE_TYPES))):
        _types(frame, _SCORE_TYPES, "прогноз раздела 9")
        if frame.empty:
            continue
        last = _check_anchor_order(frame, last, "прогноз раздела 9")
        _require(frame["anchor_id"].isin(known_anchors).all()
                 and frame["item_id"].isin(known_items).all(),
                 "Прогноз содержит неизвестные статьи или неположительные опоры")
        ranks = frame.groupby("anchor_id", sort=False).cumcount().to_numpy() + 1
        _require(np.array_equal(frame["base_rank"].to_numpy(), ranks) and ranks.max() <= 100,
                 "Исходные ранги прогноза должны идти от 1 до длины топ-100")
        _require(np.isfinite(frame[["base_rrf", "relevance_score"]].to_numpy()).all(),
                 "Неконечные баллы прогноза раздела 9")
        _require(frame["relevance_score"].between(0, 1).all(),
                 "Балл релевантности вне [0,1]")
        n_before += len(frame)
        n_anchors += frame["anchor_id"].nunique()
        kept = frame.loc[frame["relevance_score"].ge(threshold), list(_SCORE_TYPES)]
        for block in _whole_blocks(kept):
            path = directory / f"pairs-{len(artifacts):06d}.parquet"
            _parquet(path, block)
            artifacts.append(_artifact(cache, path, n_pairs=len(block),
                                       n_anchors=int(block["anchor_id"].nunique())))
            n_after += len(block)
        if i % 20 == 0:
            print(f"Диагностика: {n_before} исходных пар, {n_after} после фильтра", flush=True)
    # В разделе 9 n_anchors может включать положительные опоры без строк.
    declared = int(source["n_anchors"])
    _require(n_before == source["n_pairs"] and n_anchors <= declared <= len(known_anchors)
             and declared in (n_anchors, len(known_anchors)),
             "Число пар/опор не совпадает с манифестом прогноза 9.3")
    stats = {"n_anchors": declared, "n_history_anchors": len(known_anchors),
             "n_anchors_with_pairs_before": int(n_anchors),
             "n_pairs_before": n_before, "n_pairs_after": n_after,
             "mean_neighbors": n_after / declared if declared else float("nan")}
    m = _commit(directory, identity, artifacts, stats=stats, blocks=artifacts)
    return directory, m, False


def _pair_index(cache: Path, m: dict) -> tuple[np.ndarray, ...]:
    """Компактный CSR-подобный индекс без материализации троек пользователей."""
    n = m["stats"]["n_pairs_after"]
    items = np.empty(n, dtype=np.int64)
    ranks = np.empty(n, dtype=np.int32)
    rels = np.empty(n, dtype=np.float32)
    anchors_list, lengths = [], []
    offset = 0
    last = None
    for entry in m["blocks"]:
        f = pd.read_parquet(_inside(cache, entry["path"]),
                            columns=["anchor_id", "item_id", "base_rank", "relevance_score"])
        _types(f, {k: v for k, v in _SCORE_TYPES.items() if k != "base_rrf"}, "пары")
        last = _check_anchor_order(f, last, "пары")
        stop = offset + len(f)
        items[offset:stop] = f["item_id"].to_numpy()
        ranks[offset:stop] = f["base_rank"].to_numpy()
        rels[offset:stop] = f["relevance_score"].to_numpy()
        a, count = np.unique(f["anchor_id"].to_numpy(), return_counts=True)
        anchors_list.append(a)
        lengths.append(count)
        offset = stop
    _require(offset == n, "Размер индекса пар не совпадает с манифестом")
    anchors = np.concatenate(anchors_list) if anchors_list else np.empty(0, np.int64)
    counts = np.concatenate(lengths) if lengths else np.empty(0, np.int64)
    offsets = np.r_[np.int64(0), np.cumsum(counts, dtype=np.int64)]
    return anchors, offsets, items, ranks, rels


def _observation_rows(anchors: np.ndarray, ratings: pd.DataFrame,
                      index: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    a, offsets, items, ranks, rels = index
    # Индексы групп в наборе положительных опор пользователя.
    loc = np.searchsorted(a, anchors)
    valid = loc < len(a)
    valid[valid] &= a[loc[valid]] == anchors[valid]
    g = np.flatnonzero(valid)
    loc = loc[valid]
    lengths = offsets[loc + 1] - offsets[loc]
    group = np.repeat(g, lengths)
    if not len(group) or ratings.empty:
        zero = np.empty(0, dtype=np.int64)
        return zero, zero, zero
    origin = np.repeat(offsets[loc] - (np.cumsum(lengths) - lengths), lengths)
    pos = origin + np.arange(len(group), dtype=np.int64)
    r_items = ratings["item_id"].to_numpy()
    ridx = np.searchsorted(r_items, items[pos])
    hit = ridx < len(r_items)
    hit[hit] &= r_items[ridx[hit]] == items[pos[hit]]
    return group[hit], pos[hit], ridx[hit]


def _observation_stage(cache: Path, name: str, identity_inputs: dict, users: pd.DataFrame,
                       positive: pd.DataFrame, ratings: pd.DataFrame,
                       index: tuple[np.ndarray, ...], force: bool) -> tuple[Path, dict, bool]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory, identity = _location(cache, name, identity_inputs)
    old = _hit(directory, name, force)
    if old is not None:
        return directory, old, True
    _, _, items, ranks, rels = index
    ratings_by_user = ratings.groupby("user_idx", sort=False).indices
    sizes_all, pos_all, users_all = [], [], []
    n_matched = n_matched_pos = n_observed = n_pos = 0
    path = directory / "observations.parquet"
    schema = pa.Schema.from_pandas(_empty(_OBS_TYPES), preserve_index=False)

    def write(temp: Path) -> None:
        nonlocal n_matched, n_matched_pos, n_observed, n_pos
        pending: list[pd.DataFrame] = []
        pending_size = 0
        with pq.ParquetWriter(temp, schema, compression="snappy") as writer:
            for u, hist in positive.groupby("user_idx", sort=False):
                a = hist["item_id"].to_numpy()
                r = ratings.iloc[ratings_by_user.get(u, np.empty(0, np.int64))]
                g, pair_pos, ridx = _observation_rows(a, r, index)
                y = r["rating"].to_numpy()[ridx]
                sizes = np.bincount(g, minlength=len(a))
                pos = np.bincount(g[y == 1], minlength=len(a))
                sizes_all.append(sizes)
                pos_all.append(pos)
                users_all.append(np.full(len(a), u, np.int32))
                n_observed += len(y)
                n_pos += int(y.sum())
                n_matched += len(np.unique(ridx))
                n_matched_pos += len(np.unique(ridx[y == 1]))
                if len(y):
                    f = pd.DataFrame({"user_idx": np.full(len(y), u, np.int32),
                                      "anchor_id": a[g], "item_id": items[pair_pos],
                                      "y": y, "base_rank": ranks[pair_pos],
                                      "relevance_score": rels[pair_pos]})
                    pending.append(f)
                    pending_size += len(f)
                if pending_size >= _MAX_BLOCK:
                    writer.write_table(pa.Table.from_pandas(pd.concat(pending, ignore_index=True),
                                                            schema=schema, preserve_index=False))
                    pending.clear()
                    pending_size = 0
            if pending:
                writer.write_table(pa.Table.from_pandas(pd.concat(pending, ignore_index=True),
                                                        schema=schema, preserve_index=False))

    _atomic(path, write)
    sizes = np.concatenate(sizes_all) if sizes_all else np.empty(0, dtype=np.int64)
    pos = np.concatenate(pos_all) if pos_all else np.empty(0, dtype=np.int64)
    uids = np.concatenate(users_all) if users_all else np.empty(0, dtype=np.int32)
    neg = sizes - pos
    mixed = (pos > 0) & (neg > 0)
    ms = sizes[mixed]
    m = len(ms)
    stats = {
        "n_users_total": len(users), "n_users_with_anchors": int(positive["user_idx"].nunique()),
        "n_groups_total": len(positive), "n_ratings": len(ratings),
        "n_ratings_pos": int(ratings["rating"].sum()),
        "n_ratings_neg": int((ratings["rating"] == 0).sum()),
        "n_observed": n_observed, "n_positive": n_pos, "n_negative": n_observed - n_pos,
        "n_unique_ratings_matched": n_matched, "n_unique_positive_matched": n_matched_pos,
        "n_empty": int((sizes == 0).sum()), "n_singleton": int((sizes == 1).sum()),
        "n_pos_only_multi": int(((sizes >= 2) & (neg == 0)).sum()),
        "n_neg_only_multi": int(((sizes >= 2) & (pos == 0)).sum()),
        "n_mixed": m, "n_mixed_users": len(np.unique(uids[mixed])),
        "n_mixed_rows": int(ms.sum()), "n_mixed_pos": int(pos[mixed].sum()),
        "n_mixed_neg": int(neg[mixed].sum()),
        "mean_mixed_size": float(ms.mean()) if m else float("nan"),
        "median_mixed_size": float(np.median(ms)) if m else float("nan"),
        "p95_mixed_size": float(np.percentile(ms, 95)) if m else float("nan"),
        "max_mixed_size": int(ms.max()) if m else float("nan"),
        "share_mixed_ge10": float((ms >= 10).mean()) if m else float("nan"),
        "n_groups_with_positive": int((pos > 0).sum()),
        "n_users_with_positive_group": len(np.unique(uids[pos > 0]))
    }
    _require(sum(stats[k] for k in ("n_empty", "n_singleton", "n_pos_only_multi",
                                     "n_neg_only_multi", "n_mixed")) == len(positive)
             and int(sizes.sum()) == n_observed and int(pos.sum()) == n_pos
             and stats["n_mixed_pos"] + stats["n_mixed_neg"] == stats["n_mixed_rows"]
             and n_matched <= len(ratings) and n_matched_pos <= stats["n_ratings_pos"],
             f"{name}: нарушен баланс групп/классов")
    result = _commit(directory, identity, [_artifact(cache, path, n_rows=n_observed)],
                     stats=stats)
    return directory, result, False


def _prepare_worker(work: Path, cache: Path, score: Path, threshold: float, force: bool) -> tuple[Path, dict]:
    start = time.perf_counter()
    hashes = _source_hashes(work)
    source, source_inputs = _score_source(work, score, hashes)
    # Быстрый повторный запуск без чтения таблиц и повторной сортировки оценок.
    if not force:
        d, _ = _location(cache, "pairs", {**source_inputs, "threshold": threshold})
        pm = _hit(d, "pairs", False)
        if pm is not None:
            refs = {"pairs": _ref(cache, d)}
            for part in ("train", "validation"):
                dep = dict(pairs_key=pm["key"], pairs_manifest_sha=refs["pairs"]["manifest_sha"],
                           history_sha=hashes["history"], users_sha=hashes["users"],
                           ratings_sha=hashes[part])
                sub, _ = _location(cache, part, dep)
                if _hit(sub, part, False) is None:
                    break
                refs[part] = _ref(cache, sub)
            else:
                root, _ = _location(cache, "groups", refs)
                ready = _hit(root, "groups", False)
                if ready is not None and ready.get("refs") == refs:
                    return root, _info(ready, True, start, **ready["stats"],
                                       peak_rss_mib=_peak_rss(),
                                       component_cache_hit=dict.fromkeys(refs, True))
    users, splits, items = _load_splits(work)
    positive = splits["history"].loc[splits["history"]["rating"].eq(1),
                                      ["user_idx", "item_id"]].reset_index(drop=True)
    pairs_dir, pairs, pairs_hit = _prepare_pairs(cache, score, source, source_inputs,
                                                positive, items, threshold, force)
    inputs = {"pairs_key": pairs["key"], "pairs_manifest_sha": _sha(pairs_dir / "manifest.json"),
              "history_sha": hashes["history"], "users_sha": hashes["users"]}
    obs_dirs, obs, obs_hits = {}, {}, {}
    index = None
    for name in ("train", "validation"):
        dependencies = {**inputs, "ratings_sha": hashes[name]}
        directory, _ = _location(cache, name, dependencies)
        old = _hit(directory, name, force)
        if old is not None:
            d, m, hit = directory, old, True
        else:
            if index is None:
                index = _pair_index(cache, pairs)
            d, m, hit = _observation_stage(cache, name, dependencies, users, positive,
                                           splits[name], index, force)
        obs_dirs[name], obs[name], obs_hits[name] = d, m, hit
    del index
    warnings = []
    for name, m in obs.items():
        n = m["stats"]["n_mixed"]
        if n == 0:
            warnings.append(f"{name}: 0 смешанных групп; "
                            + ("ранкер обучить нельзя." if name == "train"
                               else "NDCG в смешанном срезе не определена."))
        elif n < 100:
            warnings.append(f"{name}: всего {n} смешанных групп; оценка качества "
                            "может быть нестабильна (диагностическое предупреждение, не фильтр).")
    refs = {"pairs": _ref(cache, pairs_dir),
            **{name: _ref(cache, d) for name, d in obs_dirs.items()}}
    directory, identity = _location(cache, "groups", refs)
    existing = _hit(directory, "groups", force)
    stats = {**pairs["stats"], "train": obs["train"]["stats"],
             "validation": obs["validation"]["stats"], "warnings": warnings}
    groups_hit = existing is not None
    if existing is None:
        existing = _commit(directory, identity, [], refs=refs, stats=stats)
    info = _info(existing, groups_hit and pairs_hit and all(obs_hits.values()), start,
                 **stats, peak_rss_mib=_peak_rss(), component_cache_hit={"pairs": pairs_hit, **obs_hits})
    return directory, info


def _group_ref(cache: Path, groups_dir: Path, stage: str) -> tuple[Path, dict]:
    _require(_cache_for(groups_dir) == cache, "groups_dir относится к другому CACHE")
    groups = _manifest(groups_dir, "groups")
    return _resolve_ref(cache, groups["refs"][stage], stage)


def _pool_identity(pool: Path, pairs: dict) -> dict:
    path = pool / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Нет пула раздела 8: {path}")
    m = _json(path)
    sha = _sha(path)
    source = pairs["identity"]
    _require(m["k"] == 100 and m["e5_variant"] == "e5_128",
             "Требуется пул k=100, e5_128 из раздела 8")
    _require(m["key"] == source["pool_key"] and sha == source["pool_manifest_sha"],
             "Пул не совпадает с исходным пулом прогноза раздела 9.3")
    # В реальном candidate_pool манифест содержит контрольные суммы частей.
    # Проверка не загружает таблицы и нужна даже при повторном использовании кеша.
    for part in m.get("parts", []):
        file = pool / part["name"]
        _require(file.is_file() and _sha(file) == part["sha256"],
                 f"Отсутствующий или повреждённый блок пула раздела 8: {file}")
    return {"pool_key": m["key"], "pool_manifest_sha": sha}


def _history_statistics(work: Path, pairs: dict) -> pd.DataFrame:
    identity = pairs["identity"]
    _require(_sha(work / "history.parquet") == identity["history_sha"]
             and _sha(work / "items.parquet") == identity["items_sha"],
             "history/items изменились; сначала повторите раздел 9 и prepare_groups")
    history = pd.read_parquet(work / "history.parquet", columns=list(_RATING_TYPES))
    _types(history, _RATING_TYPES, "history")
    return history.groupby("item_id", sort=True)["rating"].agg(count="size", positive="sum")


def _pool_frames(pool: Path) -> Iterator[pd.DataFrame]:
    from .candidate_pool import iter_pool

    expected = {"anchor_id": "int64", "item_id": "int64",
                "n_sources": "uint8", "rrf": "float64"}
    expected.update({f"rank_{s}": "int16" for s in _SOURCES})
    expected.update({f"sim_{s}": "float32" for s in _SOURCES})
    last = None
    for frame in iter_pool(pool, k=100):
        _types(frame, expected, "пул")
        if frame.empty:
            continue
        last = _check_anchor_order(frame, last, "пул")
        a, b, rrf = (frame[c].to_numpy() for c in ("anchor_id", "item_id", "rrf"))
        same = a[1:] == a[:-1]
        _require(np.isfinite(rrf).all() and
                 not np.any(same & ((rrf[1:] > rrf[:-1]) |
                                    ((rrf[1:] == rrf[:-1]) & (b[1:] < b[:-1])))),
                 "Пул: неверный порядок RRF/item_id")
        ranks = frame.groupby("anchor_id", sort=False).cumcount().to_numpy() + 1
        number = np.zeros(len(frame), dtype=np.uint8)
        for s in _SOURCES:
            rank, sim = frame[f"rank_{s}"].to_numpy(), frame[f"sim_{s}"].to_numpy()
            _require(np.all((rank >= 0) & (rank <= 100)) and
                     np.array_equal(rank == 0, np.isnan(sim)) and
                     np.isfinite(sim[rank > 0]).all(), f"Пул: некорректные rank/sim {s}")
            number += (rank > 0).astype(np.uint8)
        _require(np.array_equal(number, frame["n_sources"].to_numpy()) and (number > 0).all(),
                 "Пул: некорректное число источников")
        # k=100 ограничивает глубину КАЖДОГО источника, а не объединённого
        # пула (до 400 строк на опору). В разделе 9 взяты первые 100 по RRF.
        # Воспроизводим именно этот исходный топ, не меняя порядок и порог.
        keep = ranks <= 100
        yield frame.loc[keep].assign(pool_rank=ranks[keep].astype(np.int32))


class _PoolCursor:
    """Потоковое выравнивание целых опор при разных границах блоков."""
    def __init__(self, pool: Path):
        self.iterator = iter(_pool_frames(pool))
        self.current: pd.DataFrame | None = None
        self.finished = False

    def _advance(self) -> None:
        self.current = next(self.iterator, None)
        self.finished = self.current is None

    def match(self, pairs: pd.DataFrame) -> pd.DataFrame:
        _require(not pairs.empty, "Внутренняя ошибка: пустой блок для join")
        low = int(pairs["anchor_id"].min())
        high = int(pairs["anchor_id"].max())
        frames = []
        if self.current is None and not self.finished:
            self._advance()
        while self.current is not None:
            a = self.current["anchor_id"].to_numpy()
            if int(a[-1]) < low:
                self._advance()
                continue
            if int(a[0]) > high:
                break
            left = int(np.searchsorted(a, low, side="left"))
            right = int(np.searchsorted(a, high, side="right"))
            # Выбираем только требуемые пары до накопления частей: даже при
            # больших промежутках между опорами буфер ограничен числом пар.
            if right > left:
                piece = self.current.iloc[left:right].merge(
                    pairs[_KEYS], on=_KEYS, how="inner", sort=False, validate="one_to_one")
                if not piece.empty:
                    frames.append(piece)
            if int(a[-1]) > high:
                break
            self._advance()
        _require(bool(frames), "Не найдены опоры отфильтрованных пар в пуле")
        pool = pd.concat(frames, ignore_index=True)
        merged = pairs.merge(pool, on=_KEYS, how="left", sort=False,
                             validate="one_to_one", indicator=True)
        _require(len(merged) == len(pairs) and merged["_merge"].eq("both").all()
                 and merged[_KEYS].reset_index(drop=True).equals(pairs[_KEYS].reset_index(drop=True)),
                 "Пул и прогноз не совпадают по (anchor_id, item_id)")
        _require(np.array_equal(merged["base_rank"], merged["pool_rank"]) and
                 np.array_equal(merged["base_rrf"], merged["rrf"]),
                 "Пул и прогноз не совпадают по исходному рангу/RRF")
        return merged.drop(columns="_merge")


def _history_features(stats: pd.DataFrame, ids: pd.Series) -> tuple[np.ndarray, ...]:
    counts = stats.reindex(ids.to_numpy()).fillna(0)
    c = counts["count"].to_numpy(dtype=np.int64)
    p = counts["positive"].to_numpy(dtype=np.int64)
    share = np.divide(p, c, out=np.zeros(len(c), dtype=np.float64), where=c != 0)
    return np.log1p(c), np.log1p(p), share, (p == 0).astype(np.uint8), p


def _features(joined: pd.DataFrame, stats: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Единая схема признаков пары; ни один признак не зависит от пользователя."""
    columns = {}
    for s in _SOURCES:
        r = joined[f"rank_{s}"].to_numpy()
        columns[f"has_{s}"] = (r > 0).astype(np.uint8)
        columns[f"inv_rank_{s}"] = np.divide(1.0, r, out=np.zeros(len(r)), where=r > 0)
        columns[f"sim_{s}"] = joined[f"sim_{s}"].to_numpy()
    for name in ("n_sources", "rrf", "base_rank", "relevance_score"):
        columns[name] = joined[name].to_numpy()
    popularity = None
    for side, col in (("anchor", "anchor_id"), ("item", "item_id")):
        log_n, log_p, share, cold, positive = _history_features(stats, joined[col])
        for name, value in (("log_ratings", log_n), ("log_positive", log_p),
                            ("positive_share", share), ("no_positive", cold)):
            columns[f"{side}_{name}"] = value
        if side == "item":
            popularity = positive
    features = pd.DataFrame(columns, columns=_FEATURES)
    _require(list(features.columns) == _FEATURES and not np.isinf(features.to_numpy()).any(),
             "Некорректная матрица признаков")
    return features, popularity


def _read_observations(cache: Path, m: dict) -> pd.DataFrame:
    f = pd.read_parquet(_inside(cache, m["artifacts"][0]["path"]))
    _types(f, _OBS_TYPES, m["stage"])
    _require(len(f) == m["stats"]["n_observed"]
             and not f.duplicated([*_GROUP, "item_id"]).any()
             and f["y"].isin([0, 1]).all(), "Некорректные наблюдения")
    return f


def _mixed_train(obs: pd.DataFrame) -> pd.DataFrame:
    if obs.empty:
        return obs
    groups = obs.groupby(_GROUP, sort=False)["y"]
    good = groups.transform("min").eq(0) & groups.transform("max").eq(1)
    return obs.loc[good].sort_values([*_GROUP, "item_id"], kind="stable",
                                     ignore_index=True)


def _pair_features(cache: Path, pairs: dict, pool: Path, stats: pd.DataFrame,
                   wanted: pd.DataFrame) -> pd.DataFrame:
    cursor = _PoolCursor(pool)
    parts = []
    anchors = wanted["anchor_id"].to_numpy()
    n_found = 0
    for i, entry in enumerate(pairs["blocks"]):
        block = pd.read_parquet(_inside(cache, entry["path"]))
        low, high = int(block["anchor_id"].iloc[0]), int(block["anchor_id"].iloc[-1])
        l = np.searchsorted(anchors, low, side="left")
        r = np.searchsorted(anchors, high, side="right")
        if l == r:
            continue
        selected = block.merge(wanted.iloc[l:r], on=_KEYS, how="inner", sort=False,
                               validate="one_to_one")
        _require(len(selected) == r - l, "Обучающие пары отсутствуют в списке после фильтра")
        joined = cursor.match(selected)
        x, _ = _features(joined, stats)
        parts.append(pd.concat([selected[_KEYS].reset_index(drop=True), x], axis=1))
        n_found += len(x)
        if i % 20 == 0:
            print(f"Признаки train: {n_found}/{len(wanted)} уникальных пар", flush=True)
    _require(n_found == len(wanted), "Не все обучающие пары получили признаки")
    return pd.concat(parts, ignore_index=True)


def _train_matrix(cache: Path, pairs: dict, train: dict, pool: Path,
                  pool_inputs: dict, stats: pd.DataFrame) -> tuple[Path, dict, bool]:
    """Кеш полной обучающей матрицы независимо от модели и validation."""
    directory, identity = _location(cache, "train_matrix", {
        "train_key": train["key"], "train_sha": train["artifacts"][0]["sha256"],
        "pairs_key": pairs["key"], "history_sha": pairs["identity"]["history_sha"],
        **pool_inputs, "features": _FEATURES})
    old = _hit(directory, "train_matrix", False)
    if old is not None:
        return directory, old, True
    obs = _mixed_train(_read_observations(cache, train))
    _require(len(obs) == train["stats"]["n_mixed_rows"] and not obs.empty,
             "Число обучающих строк не совпадает с диагностикой")
    wanted = obs[_KEYS].drop_duplicates().sort_values(_KEYS, ignore_index=True)
    features = _pair_features(cache, pairs, pool, stats, wanted)
    merged = obs.merge(features, on=_KEYS, how="left", sort=False,
                       validate="many_to_one", indicator=True, suffixes=("", "_feature"))
    _require(merged["_merge"].eq("both").all() and len(merged) == len(obs)
             and merged[list(_OBS_TYPES)].equals(obs)
             and np.array_equal(merged["base_rank"], merged["base_rank_feature"])
             and np.array_equal(merged["relevance_score"], merged["relevance_score_feature"]),
             "Не совпадают X/y/group_id или исходные баллы")
    u = merged["user_idx"].to_numpy()
    a = merged["anchor_id"].to_numpy()
    boundaries = np.r_[True, (u[1:] != u[:-1]) | (a[1:] != a[:-1])]
    group_id = np.cumsum(boundaries, dtype=np.int64) - 1
    y = merged["y"].to_numpy()
    x = merged[_FEATURES].copy()
    _validate_training(x, y, group_id, train["stats"]["n_mixed"])
    # Метаданные хранятся отдельно; в X нет ID, group_id или меток.
    meta = merged[[*_GROUP, "item_id", "y"]].copy()
    meta["group_id"] = group_id
    x_path, meta_path = directory / "X.parquet", directory / "rows.parquet"
    _parquet(x_path, x)
    _parquet(meta_path, meta)
    training = {"n_rows": len(obs), "n_groups": int(group_id[-1] + 1),
                "n_users": int(obs["user_idx"].nunique()), "n_unique_pairs": len(wanted),
                "n_positive": int(y.sum()), "n_negative": int((y == 0).sum()),
                "n_features": len(_FEATURES)}
    m = _commit(directory, identity, [_artifact(cache, x_path), _artifact(cache, meta_path)],
                stats=training, features=_FEATURES)
    return directory, m, False


def _validate_training(x: pd.DataFrame, y: np.ndarray, group_id: np.ndarray,
                       n_groups: int) -> None:
    _require(len(x) == len(y) == len(group_id) and len(x) > 0
             and group_id[0] == 0 and group_id[-1] + 1 == n_groups
             and np.all(np.diff(group_id) >= 0) and np.all(np.diff(group_id) <= 1)
             and list(x.columns) == _FEATURES and np.isin(y, [0, 1]).all(),
             "Нарушена непрерывность групп CatBoost или схема X/y")
    n = np.bincount(group_id, minlength=n_groups)
    pos = np.bincount(group_id[y == 1], minlength=n_groups)
    _require(np.all((pos > 0) & (pos < n)), "В обучающей матрице есть несмешанная группа")


def _fit_worker(work: Path, cache: Path, pool: Path, groups: Path, seed: int,
                threads: int, force: bool) -> tuple[Path, dict]:
    start = time.perf_counter()
    pairs_dir, pairs = _group_ref(cache, groups, "pairs")
    train_dir, train = _group_ref(cache, groups, "train")
    _require(train["identity"]["pairs_key"] == pairs["key"]
             and train["identity"]["pairs_manifest_sha"] == _sha(pairs_dir / "manifest.json")
             and _sha(work / "train.parquet") == train["identity"]["ratings_sha"]
             and _sha(work / "users.parquet") == train["identity"]["users_sha"],
             "train/users изменились или не соответствуют prepare_groups")
    _require(train["stats"]["n_mixed"] > 0,
             "В train нет смешанных групп. Обучение CatBoost не запущено; см. диагностику.")
    pool_inputs = _pool_identity(pool, pairs)
    stats = _history_statistics(work, pairs)
    import catboost

    matrix_dir, matrix, matrix_hit = _train_matrix(cache, pairs, train, pool, pool_inputs, stats)
    params = {"loss_function": "YetiRank", "iterations": 150, "depth": 5,
              "learning_rate": 0.1, "random_seed": seed, "thread_count": threads,
              "task_type": "CPU", "allow_writing_files": False, "verbose": False,
              "use_best_model": False}
    directory, identity = _location(cache, "model", {
        "train_key": train["key"], "train_sha": train["artifacts"][0]["sha256"],
        "train_matrix_key": matrix["key"], "train_matrix_sha": _sha(matrix_dir / "manifest.json"),
        "pairs_key": pairs["key"], "history_sha": pairs["identity"]["history_sha"],
        **pool_inputs, "features": _FEATURES, "params": params,
        "catboost_version": catboost.__version__})
    old = _hit(directory, "model", force)
    matrix_info = {"train_matrix_key": matrix["key"], "train_matrix_cache_hit": matrix_hit}
    if old is not None:
        return directory, _info(old, True, start, **old["stats"], **matrix_info)
    x = pd.read_parquet(_inside(cache, matrix["artifacts"][0]["path"]))
    meta = pd.read_parquet(_inside(cache, matrix["artifacts"][1]["path"]))
    _types(meta, {"user_idx": "int32", "anchor_id": "int64", "item_id": "int64",
                  "y": "int8", "group_id": "int64"}, "метаданные train_matrix")
    y = meta["y"].to_numpy()
    group_id = meta["group_id"].to_numpy()
    u, a = meta["user_idx"].to_numpy(), meta["anchor_id"].to_numpy()
    expected = np.cumsum(np.r_[True, (u[1:] != u[:-1]) | (a[1:] != a[:-1])],
                         dtype=np.int64) - 1
    _require(np.array_equal(group_id, expected)
             and not meta.duplicated([*_GROUP, "item_id"]).any()
             and meta.sort_values([*_GROUP, "item_id"], ignore_index=True).equals(meta),
             "Нарушено соответствие метаданных train_matrix и group_id")
    _validate_training(x, y, group_id, train["stats"]["n_mixed"])
    model = catboost.CatBoostRanker(**params)
    dataset = catboost.Pool(x, label=y, group_id=group_id, thread_count=threads)
    print(f"CatBoost: {len(x)} строк, {group_id[-1] + 1} смешанных групп", flush=True)
    model.fit(dataset)
    path = directory / "model.cbm"
    _atomic(path, lambda p: model.save_model(str(p), format="cbm"))
    training = matrix["stats"]
    m = _commit(directory, identity, [_artifact(cache, path)],
                features=_FEATURES, params=params, catboost_version=catboost.__version__,
                stats=training, train_matrix_ref=_ref(cache, matrix_dir))
    return directory, _info(m, False, start, **training, **matrix_info)


def _score_worker(work: Path, cache: Path, pool: Path, groups: Path, model_dir: Path,
                  threads: int, force: bool) -> tuple[Path, dict]:
    start = time.perf_counter()
    pairs_dir, pairs = _group_ref(cache, groups, "pairs")
    _require(_cache_for(model_dir) == cache, "model_dir относится к другому CACHE")
    model_m = _manifest(model_dir, "model")
    _require(model_m["identity"]["train_sha"] == _group_ref(cache, groups, "train")[1]["artifacts"][0]["sha256"],
             "Сменились обучающие группы, повторите обучение")
    pool_inputs = _pool_identity(pool, pairs)
    stats = _history_statistics(work, pairs)
    mi = model_m["identity"]
    groups_m = _manifest(groups, "groups")
    _require(mi["train_key"] == groups_m["refs"]["train"]["key"],
             "Модель обучена на другой разметке train")
    _require(mi["pairs_key"] == pairs["key"] and all(mi[k] == v for k, v in pool_inputs.items())
             and mi["history_sha"] == pairs["identity"]["history_sha"]
             and model_m["features"] == _FEATURES, "Модель несовместима с парами или признаками")
    directory, identity = _location(cache, "scores", {
        "train_key": mi["train_key"], "model_key": model_m["key"], "model_sha": model_m["artifacts"][0]["sha256"],
        "pairs_key": pairs["key"], "pairs_manifest_sha": _sha(pairs_dir / "manifest.json"),
        "history_sha": pairs["identity"]["history_sha"], **pool_inputs, "features": _FEATURES})
    old = _hit(directory, "scores", force)
    if old is not None:
        return directory, _info(old, True, start, **old["stats"], n_reused_blocks=len(old["blocks"]))
    import catboost

    model = catboost.CatBoostRanker()
    model.load_model(str(_inside(cache, model_m["artifacts"][0]["path"])), format="cbm")
    _require(list(model.feature_names_) == _FEATURES, "Имена признаков в cbm не совпадают")
    cursor = _PoolCursor(pool)
    artifacts = []
    reused = 0
    for i, entry in enumerate(pairs["blocks"]):
        path = directory / f"scores-{i:06d}.parquet"
        sidecar = path.with_suffix(".json")
        block_identity = {"key": directory.name, "source_sha": entry["sha256"], "index": i}
        ready = None
        if not force:
            try:
                saved = _json(sidecar)
                item = saved["artifact"]
                if (saved["identity"] == block_identity and
                        item["path"] == _relative(cache, path) and
                        item["n_pairs"] == entry["n_pairs"] and
                        item["n_anchors"] == entry["n_anchors"] and _valid_artifact(cache, item)):
                    ready = item
            except (OSError, KeyError, TypeError, ValueError):
                pass
        if ready is not None:
            artifacts.append(ready)
            reused += 1
            continue
        block = pd.read_parquet(_inside(cache, entry["path"]))
        _types(block, _SCORE_TYPES, "пары после фильтра")
        _require(len(block) <= _MAX_BLOCK and len(block) == entry["n_pairs"]
                 and not block.duplicated(_KEYS).any(), "Некорректный блок исходных пар")
        joined = cursor.match(block)
        x, popularity = _features(joined, stats)
        prediction = np.asarray(model.predict(x, thread_count=threads), dtype=np.float64)
        _require(prediction.shape == (len(block),) and np.isfinite(prediction).all(),
                 "Некорректные баллы CatBoost")
        result = block[["anchor_id", "item_id", "base_rank", "relevance_score"]].copy()
        result["popularity"] = popularity
        result["attractiveness_score"] = prediction
        _types(result, _PRED_TYPES, "прогноз")
        _parquet(path, result)
        item = _artifact(cache, path, n_pairs=len(result), n_anchors=entry["n_anchors"])
        _write_json(sidecar, {"identity": block_identity, "artifact": item})
        artifacts.append(item)
        if i % 20 == 0:
            print(f"Прогноз: блок {i + 1}/{len(pairs['blocks'])}", flush=True)
    n = sum(x["n_pairs"] for x in artifacts)
    _require(n == pairs["stats"]["n_pairs_after"], "Прогноз потерял пары после фильтра")
    result_stats = {"n_pairs": n, "n_anchors": sum(x["n_anchors"] for x in artifacts),
                    "n_blocks": len(artifacts), "n_features": len(_FEATURES)}
    m = _commit(directory, identity, artifacts, blocks=artifacts, stats=result_stats,
                pairs_ref=_ref(cache, pairs_dir))
    return directory, _info(m, False, start, **result_stats, n_reused_blocks=reused)


def _worker(request: Path) -> None:
    # В отдельном процессе; не меняет настройки потоков Jupyter.
    import fcntl
    import pyarrow as pa
    from threadpoolctl import threadpool_limits

    p = _json(request)
    stage = p["stage"]
    cache = _abs(p["cache_dir"])
    work = _abs(p["work_dir"])
    threads = _check_threads(p["threads"])
    pa.set_cpu_count(threads)
    pa.set_io_thread_count(threads)
    lock = cache / "attractiveness" / ".stage.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as file, threadpool_limits(limits=threads):
        # Единственная тяжёлая стадия для данного CACHE.
        fcntl.flock(file.fileno(), fcntl.LOCK_EX)
        if stage == "prepare":
            directory, info = _prepare_worker(work, cache, _abs(p["score_dir"]),
                                               p["threshold"], p["force"])
        elif stage == "fit":
            directory, info = _fit_worker(work, cache, _abs(p["pool_dir"]),
                                           _abs(p["groups_dir"]), p["seed"], threads, p["force"])
        elif stage == "score":
            directory, info = _score_worker(work, cache, _abs(p["pool_dir"]),
                                             _abs(p["groups_dir"]), _abs(p["model_dir"]),
                                             threads, p["force"])
        elif stage == "evaluate":
            from .attractiveness_experiment import _evaluate_worker
            directory, info = _evaluate_worker(work, cache, _abs(p["groups_dir"]),
                                                _abs(p["scores_dir"]), p["k"], p["force"])
        else:
            raise ValueError(f"Неизвестная стадия: {stage}")
        _write_json(Path(p["response"]), {"directory": str(directory.resolve()), "info": info})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Используйте публичные функции attractiveness.py")
    _worker(Path(sys.argv[1]))

