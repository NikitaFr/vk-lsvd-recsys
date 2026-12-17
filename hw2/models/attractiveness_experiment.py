"""Этап 7: условный NDCG на наблюдаемых группах и экспорт i2i."""
from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .attractiveness import (
    _GROUP, _KEYS, _OBS_TYPES, _PRED_TYPES, _abs, _artifact, _cache_for,
    _check_anchor_order, _commit, _empty, _group_ref, _hit, _info, _inside,
    _location, _manifest, _parquet, _read_observations, _require, _run, _sha,
    _types,
)

_ORDERS = {"relevance": "relevance_score", "popularity": "popularity",
           "attractiveness": "attractiveness_score"}
_TOL = 1e-12
_GROUP_TYPES = {"user_idx": "int32", "anchor_id": "int64", "size": "int64",
                "n_pos": "int64", "is_mixed": "bool",
                **{f"ndcg_{order}": "float64" for order in _ORDERS}}
_SUMMARY_COLUMNS = ["scope", "order", "n_groups", "n_users", "n_excluded_groups",
                    "n_excluded_users", "mean_group_size", "ndcg_at_k", "user_macro_ndcg",
                    "delta_vs_relevance", "wins", "ties", "losses"]
_EXAMPLE_TYPES = {"user_idx": "int32", "anchor_id": "int64", "item_id": "int64",
                  "anchor_title": "object", "item_title": "object", "selection": "object",
                  "selection_method": "object", "order": "object", "position": "int32",
                  "y": "int8", "base_rank": "int32", "relevance_score": "float32",
                  "popularity": "int64", "attractiveness_score": "float64",
                  "ndcg_at_10": "float64"}


def _integer(value: int, name: str, *, allow_zero: bool = False) -> None:
    _require(isinstance(value, int) and not isinstance(value, bool)
             and value >= (0 if allow_zero else 1),
             f"{name}: требуется {'неотрицательное' if allow_zero else 'положительное'} целое число")


def _inputs(work: Path, cache: Path, groups: Path, scores: Path) -> tuple[dict, dict]:
    _require(_cache_for(scores) == cache, "scores_dir относится к другому CACHE")
    pairs_dir, pairs = _group_ref(cache, groups, "pairs")
    _, validation = _group_ref(cache, groups, "validation")
    score = _manifest(scores, "scores")
    _, train = _group_ref(cache, groups, "train")
    _require(score["identity"]["train_key"] == train["key"]
             and _sha(work / "train.parquet") == train["identity"]["ratings_sha"],
             "Прогноз и обучающая выборка несовместимы. Повторите подготовку и обучение.")
    _require(score["identity"]["pairs_key"] == pairs["key"]
             and score["identity"]["pairs_manifest_sha"] == _sha(pairs_dir / "manifest.json")
             and score["stats"]["n_pairs"] == pairs["stats"]["n_pairs_after"]
             and validation["identity"]["pairs_key"] == pairs["key"],
             "Прогноз, пары и validation получены из несовместимых кешей")
    _require(_sha(work / "validation.parquet") == validation["identity"]["ratings_sha"]
             and _sha(work / "history.parquet") == validation["identity"]["history_sha"]
             and _sha(work / "users.parquet") == validation["identity"]["users_sha"]
             and _sha(work / "items.parquet") == pairs["identity"]["items_sha"],
             "Рабочие данные изменились; повторите подготовку групп")
    return validation, score


def _score_blocks(cache: Path, manifest: dict) -> Iterator[pd.DataFrame]:
    n = 0
    last = None
    for entry in manifest["blocks"]:
        frame = pd.read_parquet(_inside(cache, entry["path"]), columns=list(_PRED_TYPES), use_threads=False)
        _types(frame, _PRED_TYPES, "прогноз аттрактивности")
        last = _check_anchor_order(frame, last, "прогноз аттрактивности")
        _require(len(frame) == entry["n_pairs"] and
                 frame["anchor_id"].nunique() == entry["n_anchors"] and
                 np.isfinite(frame[["relevance_score", "attractiveness_score"]].to_numpy()).all()
                 and frame["popularity"].ge(0).all(), "Некорректный блок прогноза")
        n += len(frame)
        yield frame
    _require(n == manifest["stats"]["n_pairs"], "Неполный прогноз аттрактивности")


def _join_validation(cache: Path, validation: dict, scores: dict) -> pd.DataFrame:
    obs = _read_observations(cache, validation).sort_values(
        ["anchor_id", "item_id", "user_idx"], kind="stable", ignore_index=True)
    if obs.empty:
        return _empty({**_OBS_TYPES, "popularity": "int64", "attractiveness_score": "float64"})
    anchors = obs["anchor_id"].to_numpy()
    result = []
    covered = 0
    for block in _score_blocks(cache, scores):
        if block.empty:
            continue
        left = int(np.searchsorted(anchors, block["anchor_id"].iloc[0], side="left"))
        right = int(np.searchsorted(anchors, block["anchor_id"].iloc[-1], side="right"))
        if left == right:
            continue
        source = obs.iloc[left:right].reset_index(drop=True)
        merged = source.merge(block, on=_KEYS, how="left", validate="many_to_one",
                              sort=False, indicator=True, suffixes=("", "_pred"))
        _require(len(merged) == len(source) and merged["_merge"].eq("both").all()
                 and merged[list(_OBS_TYPES)].equals(source)
                 and np.array_equal(merged["base_rank"], merged["base_rank_pred"])
                 and np.array_equal(merged["relevance_score"], merged["relevance_score_pred"]),
                 "Не удалось без потерь присоединить баллы к validation")
        result.append(merged[[*list(_OBS_TYPES), "popularity", "attractiveness_score"]])
        covered += len(merged)
    _require(covered == len(obs), "Прогноз не покрывает все наблюдаемые пары validation")
    joined = pd.concat(result, ignore_index=True)
    _require(not joined.duplicated([*_GROUP, "item_id"]).any(),
             "Повтор наблюдаемого кандидата после объединения")
    return joined


def _rank(frame: pd.DataFrame, by: list[str], order: str) -> pd.DataFrame:
    _require(order in _ORDERS, f"Неизвестный порядок: {order!r}; допустимы {list(_ORDERS)}")
    # Одинаковый неизменный tie-break во всех трёх публичных функциях.
    return frame.sort_values([*by, _ORDERS[order], "base_rank", "item_id"],
                             ascending=[True] * len(by) + [False, True, True],
                             kind="stable", ignore_index=True)


def _group_metrics(joined: pd.DataFrame, k: int) -> pd.DataFrame:
    if joined.empty:
        return _empty(_GROUP_TYPES)
    groups = (joined.groupby(_GROUP, sort=True)["y"].agg(size="size", n_pos="sum")
              .reset_index())
    groups["n_pos"] = groups["n_pos"].astype("int64")
    groups["is_mixed"] = (groups["n_pos"] > 0) & (groups["n_pos"] < groups["size"])
    ideal_len = np.minimum(groups["n_pos"].to_numpy(), k)
    discounts = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(1, int(ideal_len.max()) + 1) + 1))]
    idcg = discounts[ideal_len]
    for order in _ORDERS:
        ranked = _rank(joined, _GROUP, order)
        positions = ranked.groupby(_GROUP, sort=False).cumcount().to_numpy() + 1
        gain = np.where(positions <= k, ranked["y"].to_numpy() / np.log2(positions + 1), 0.0)
        dcg = (ranked.assign(_gain=gain).groupby(_GROUP, sort=True)["_gain"]
               .sum().reset_index())
        _require(dcg[_GROUP].equals(groups[_GROUP]), f"{order}: изменился набор групп")
        value = np.divide(dcg["_gain"].to_numpy(), idcg,
                          out=np.full(len(groups), np.nan), where=idcg > 0)
        defined = idcg > 0
        _require(np.isfinite(value[defined]).all() and np.isnan(value[~defined]).all()
                 and (value[defined] >= -_TOL).all() and (value[defined] <= 1 + _TOL).all(),
                 f"{order}: NDCG вне диапазона [0, 1]")
        groups[f"ndcg_{order}"] = np.clip(value, 0, 1)
    return groups[list(_GROUP_TYPES)]


def _summary(groups: pd.DataFrame, stats: dict) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    notices = []
    for scope, mask in (("all_positive", groups["n_pos"].gt(0)), ("mixed", groups["is_mixed"])):
        subset = groups.loc[mask]
        n = len(subset)
        n_users = int(subset["user_idx"].nunique())
        expected_groups = stats["n_groups_with_positive" if scope == "all_positive" else "n_mixed"]
        expected_users = stats["n_users_with_positive_group" if scope == "all_positive" else "n_mixed_users"]
        _require(n == expected_groups and n_users == expected_users,
                 f"{scope}: число групп/пользователей не совпадает с диагностикой validation")
        if n == 0:
            notices.append(f"{scope}: нет пригодных групп validation; средние NDCG не определены.")
        for order in _ORDERS:
            col = f"ndcg_{order}"
            vals = subset[col]
            delta = vals.to_numpy() - subset["ndcg_relevance"].to_numpy()
            _require(np.isfinite(delta).all(), f"{scope}/{order}: неопределённая NDCG в срезе")
            wins = int((delta > _TOL).sum())
            losses = int((delta < -_TOL).sum())
            ties = int((np.abs(delta) <= _TOL).sum())
            _require(wins + ties + losses == n, "Нарушен баланс wins/ties/losses")
            rows.append({
                "scope": scope, "order": order, "n_groups": n, "n_users": n_users,
                "n_excluded_groups": stats["n_groups_total"] - n,
                "n_excluded_users": stats["n_users_total"] - n_users,
                "mean_group_size": float(subset["size"].mean()) if n else float("nan"),
                "ndcg_at_k": float(vals.mean()) if n else float("nan"),
                "user_macro_ndcg": float(subset.groupby("user_idx", sort=False)[col]
                                         .mean().mean()) if n else float("nan"),
                "delta_vs_relevance": float(delta.mean()) if n else float("nan"),
                "wins": wins, "ties": ties, "losses": losses})
    return pd.DataFrame(rows, columns=_SUMMARY_COLUMNS), notices


def _evaluate_worker(work: Path, cache: Path, groups: Path, scores: Path,
                     k: int, force: bool) -> tuple[Path, dict]:
    start = time.perf_counter()
    _integer(k, "k")
    validation, score = _inputs(work, cache, groups, scores)
    directory, identity = _location(cache, "evaluation", {
        "validation_key": validation["key"], "validation_sha": validation["artifacts"][0]["sha256"],
        "scores_key": score["key"], "scores_manifest_sha": _sha(scores / "manifest.json"),
        "k": k})
    old = _hit(directory, "evaluation", force)
    if old is not None:
        return directory, _info(old, True, start, **old["stats"])
    joined = _join_validation(cache, validation, score)
    groups_df = _group_metrics(joined, k)
    _require(int(groups_df["size"].sum()) == validation["stats"]["n_observed"]
             and int(groups_df["n_pos"].sum()) == validation["stats"]["n_positive"]
             and len(groups_df) == validation["stats"]["n_groups_total"] - validation["stats"]["n_empty"],
             "Метрики потеряли наблюдаемые группы или метки validation")
    summary, notices = _summary(groups_df, validation["stats"])
    for notice in notices:
        print(notice, flush=True)
    paths = [directory / "summary.parquet", directory / "per_group.parquet"]
    _parquet(paths[0], summary)
    _parquet(paths[1], groups_df)
    stats = {"n_rows": len(joined), "n_groups": len(groups_df), "n_summary_rows": len(summary),
             "k": k, "warnings": notices}
    m = _commit(directory, identity, [_artifact(cache, p) for p in paths], stats=stats)
    return directory, _info(m, False, start, **stats)


def evaluate_attractiveness(work_dir: str | Path, cache_dir: str | Path,
                            groups_dir: str | Path, scores_dir: str | Path, *,
                            k: int = 10, force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Сравнивает три порядка на одинаковых наблюдениях validation; возвращает
    сводку all_positive/mixed и NDCG каждой непустой группы, включая NaN."""
    _integer(k, "k")
    r = _run("evaluate", cache_dir, 2, work_dir=str(_abs(work_dir)),
             groups_dir=str(_abs(groups_dir)), scores_dir=str(_abs(scores_dir)),
             k=k, force=force)
    directory = Path(r["directory"])
    summary = pd.read_parquet(directory / "summary.parquet", use_threads=False)
    per_group = pd.read_parquet(directory / "per_group.parquet", use_threads=False)
    for notice in r["info"]["warnings"]:
        warnings.warn(notice, RuntimeWarning, stacklevel=2)
    summary.attrs["info"] = r["info"]
    per_group.attrs["info"] = r["info"]
    return summary, per_group


def ranking_examples(work_dir: str | Path, groups_dir: str | Path, scores_dir: str | Path, *,
                     n_groups: int = 3, top_n: int = 10, seed: int = 42) -> pd.DataFrame:
    """Возвращает три порядка для одинаковых смешанных групп validation.
    При наличии выбирает победу, ничью и поражение аттрактивности по NDCG@10."""
    _integer(n_groups, "n_groups", allow_zero=True)
    _integer(top_n, "top_n")
    if n_groups == 0:
        return _empty(_EXAMPLE_TYPES)
    work, groups, scores = map(_abs, (work_dir, groups_dir, scores_dir))
    cache = _cache_for(groups)
    validation, score = _inputs(work, cache, groups, scores)
    joined = _join_validation(cache, validation, score)
    metrics = _group_metrics(joined, 10)
    mixed = metrics.loc[metrics["is_mixed"]].reset_index(drop=True)
    if mixed.empty:
        warnings.warn("Нет смешанных групп validation для примеров.", RuntimeWarning, stacklevel=2)
        return _empty(_EXAMPLE_TYPES)
    delta = mixed["ndcg_attractiveness"] - mixed["ndcg_relevance"]
    mixed["selection"] = np.where(delta > _TOL, "win",
                                  np.where(delta < -_TOL, "loss", "tie"))
    # Воспроизводимый стратифицированный выбор по исходу, затем случайное дополнение.
    rng = np.random.default_rng(seed)
    count = min(n_groups, len(mixed))
    chosen = []
    for kind in ("win", "tie", "loss"):
        if len(chosen) >= count:
            break
        candidates = mixed.index[mixed["selection"].eq(kind)].to_numpy()
        if len(candidates):
            chosen.append(int(rng.choice(candidates)))
    if len(chosen) < count:
        rest = np.setdiff1d(np.arange(len(mixed)), chosen)
        chosen.extend(int(x) for x in rng.choice(rest, size=count - len(chosen), replace=False))
    picked = mixed.iloc[chosen].copy()
    picked["_selection_rank"] = np.arange(len(picked))
    observed = joined.merge(picked, on=_GROUP, how="inner", validate="many_to_one")
    titles = pd.read_parquet(work / "items.parquet", columns=["item_id", "title"], use_threads=False)
    _types(titles, {"item_id": "int64"}, "items")
    _require(not titles["item_id"].duplicated().any(), "Повтор ID в items")
    title_map = titles.set_index("item_id")["title"]
    parts = []
    for order in _ORDERS:
        ranked = _rank(observed, _GROUP, order)
        ranked["position"] = (ranked.groupby(_GROUP, sort=False).cumcount() + 1).astype("int32")
        ranked = ranked.loc[ranked["position"].le(top_n)].copy()
        ranked["order"] = order
        ranked["ndcg_at_10"] = ranked[f"ndcg_{order}"]
        ranked["anchor_title"] = ranked["anchor_id"].map(title_map)
        ranked["item_title"] = ranked["item_id"].map(title_map)
        ranked["selection_method"] = "stratified_win_tie_loss_then_seeded_random"
        ranked["_order_rank"] = list(_ORDERS).index(order)
        parts.append(ranked)
    return (pd.concat(parts, ignore_index=True)
            .sort_values(["_selection_rank", "_order_rank", "position"], ignore_index=True)
            [list(_EXAMPLE_TYPES)])


def load_ranked_neighbors(scores_dir: str | Path, *, order: str = "attractiveness") -> pd.DataFrame:
    """Явно экспортирует все отфильтрованные пары в формат i2i:
    anchor_id, item_id, rank (1..N), similarity — балл выбранного порядка."""
    _require(order in _ORDERS, f"Неизвестный порядок: {order!r}; допустимы {list(_ORDERS)}")
    directory = _abs(scores_dir)
    cache = _cache_for(directory)
    m = _manifest(directory, "scores")
    out_types = {"anchor_id": "int64", "item_id": "int64", "rank": "int32",
                 "similarity": "float32"}
    n = m["stats"]["n_pairs"]
    buffers = {col: np.empty(n, dtype=dtype) for col, dtype in out_types.items()}
    offset = 0
    for block in _score_blocks(cache, m):
        ranked = _rank(block, ["anchor_id"], order)
        ranked["rank"] = (ranked.groupby("anchor_id", sort=False).cumcount() + 1).astype("int32")
        # Ранг определяется исходной точностью, а не округлённым similarity.
        ranked["similarity"] = ranked[_ORDERS[order]].astype("float32")
        _require(np.isfinite(ranked["similarity"]).all(), "Балл не представим конечным float32")
        stop = offset + len(ranked)
        for col, buffer in buffers.items():
            buffer[offset:stop] = ranked[col].to_numpy()
        offset = stop
    _require(offset == n, "Экспорт потерял пары")
    result = pd.DataFrame(buffers, copy=False)
    _types(result, out_types, "i2i")
    _require(len(result) == m["stats"]["n_pairs"], "Экспорт потерял пары")
    return result
