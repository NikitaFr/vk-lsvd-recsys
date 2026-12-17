"""Диагностика пользовательских списков и базовой выдачи из пула пар."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any
from tempfile import TemporaryDirectory
import hashlib
import json

import numpy as np
import pandas as pd

from .candidate_pool import (
    _SOURCES, _check_ranked, _check_schema, _check_sources, _positive_int,
    _read_history, baseline_neighbors, _manifest, _sha256, _verify_part,
)

__all__ = ["analyze_sources", "evaluate_pool"]

_PAIR = ["user_idx", "item_id"]
_CANDIDATE_SCHEMA = {"user_idx": "int32", "item_id": "int64", "rank": "int32",
                     "score": "float64", "n_anchors": "int32"}
_RATING_SCHEMA = {"user_idx": "int32", "item_id": "int64", "rating": "int8"}
_ALL = (1 << len(_SOURCES)) - 1


def _depths(values: Iterable[int]) -> tuple[int, ...]:
    """Проверяет набор глубин, сохраняя заданный порядок."""
    result = tuple(_positive_int(d, "depth", 100) for d in values)
    if not result or len(set(result)) != len(result):
        raise ValueError("depths: требуется непустой набор различных глубин")
    return result


def _ratio(numerator: int | float, denominator: int | float) -> float:
    """Возвращает долю или NaN при нулевом знаменателе."""
    return float(numerator / denominator) if denominator else float("nan")


@dataclass
class _Pairs:
    """Массивы пользователей, попаданий и битовых масок источников."""
    users: np.ndarray
    hits: np.ndarray
    cold_hits: np.ndarray
    mask: np.ndarray


class _Evaluation:
    """Фиксирует пользователей, цели и просмотренные пары до оценки."""

    def __init__(self, work_dir: Path, history: pd.DataFrame) -> None:
        users = pd.read_parquet(work_dir / "users.parquet")
        _check_schema(users, {"user_idx": "int32", "user_id": "int64"}, "users", exact=False)
        if users["user_id"].duplicated().any() or not np.array_equal(
                np.sort(users["user_idx"].to_numpy()), np.arange(len(users))):
            raise ValueError("users: требуются уникальные user_id и user_idx от 0 до N-1")
        self.users = pd.Index(users["user_idx"])
        if not history["user_idx"].isin(self.users).all():
            raise ValueError("history: неизвестный user_idx")
        self.seen = pd.MultiIndex.from_frame(history[_PAIR])
        if not self.seen.is_unique:
            raise ValueError("history: повторяющаяся пара")
        self.positive_items = pd.Index(history.loc[history["rating"] == 1, "item_id"].unique())
        validation = pd.read_parquet(work_dir / "validation.parquet")
        _check_schema(validation, _RATING_SCHEMA, "validation", exact=False)
        if not validation["rating"].isin([0, 1]).all():
            raise ValueError("validation.rating: допустимы только 0 и 1")
        if not validation["user_idx"].isin(self.users).all():
            raise ValueError("validation: неизвестный user_idx")
        val_keys = pd.MultiIndex.from_frame(validation[_PAIR])
        if not val_keys.is_unique or (self.seen.get_indexer(val_keys) >= 0).any():
            raise ValueError("validation: повторяющиеся пары или пересечение с history")
        targets = validation.loc[validation["rating"] == 1, _PAIR].drop_duplicates()
        self.targets = pd.MultiIndex.from_frame(targets)
        self.cold = ~targets["item_id"].isin(self.positive_items).to_numpy()
        self.target_sizes = np.bincount(self.users.get_indexer(targets["user_idx"]), minlength=len(self.users))
        self.eval_mask = self.target_sizes > 0
        self.n_cold_targets = int(self.cold.sum())

    def validate(self, frame: pd.DataFrame, name: str, maximum: int = 100) -> None:
        """Проверяет пользовательский список и отсутствие просмотренных пар."""
        _check_schema(frame, _CANDIDATE_SCHEMA, name)
        _check_ranked(frame, "user_idx", name, maximum)
        if (frame["n_anchors"] <= 0).any():
            raise ValueError(f"{name}: n_anchors должен быть положительным")
        if not frame["user_idx"].isin(self.users).all():
            raise ValueError(f"{name}: неизвестный user_idx")
        if (self.seen.get_indexer(pd.MultiIndex.from_frame(frame[_PAIR])) >= 0).any():
            raise ValueError(f"{name}: найдена уже просмотренная в history пара (user_idx, item_id)")

    def mark(self, frame: pd.DataFrame, mask: np.ndarray) -> _Pairs:
        """Отмечает попадания по точным составным ключам."""
        positions = self.targets.get_indexer(pd.MultiIndex.from_frame(frame[_PAIR]))
        hits = positions >= 0
        cold_hits = np.zeros(len(frame), dtype=bool)
        cold_hits[hits] = self.cold[positions[hits]]
        return _Pairs(self.users.get_indexer(frame["user_idx"]), hits, cold_hits, mask)

    def metrics(self, pairs: _Pairs, selected: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        """Считает макро-Recall и размеры списков по всем пользователям."""
        n_users = len(self.users)
        sizes = np.bincount(pairs.users[selected], minlength=n_users)
        hit_counts = np.bincount(pairs.users[selected & pairs.hits], minlength=n_users)
        n_eval = int(self.eval_mask.sum())
        n_cold_hits = int(np.count_nonzero(selected & pairs.cold_hits))
        recall = (float(np.mean(hit_counts[self.eval_mask] / self.target_sizes[self.eval_mask]))
                  if n_eval else float("nan"))
        return ({"n_users": n_users, "n_users_eval": n_eval, "n_targets": len(self.targets),
                 "n_pairs": int(sizes.sum()),
                 "mean_size": float(sizes.mean()) if n_users else float("nan"),
                 "p95_size": float(np.percentile(sizes, 95)) if n_users else float("nan"),
                 "n_empty": int((sizes == 0).sum()), "n_users_hit": int((hit_counts > 0).sum()),
                 "n_hits": int(hit_counts.sum()), "n_cold_targets": self.n_cold_targets,
                 "n_cold_hits": n_cold_hits, "cold_hit_rate": _ratio(n_cold_hits, self.n_cold_targets),
                 "recall": recall}, sizes)


def _memberships(candidates: Mapping[str, pd.DataFrame], quotas: tuple[int, ...],
                 evaluation: _Evaluation) -> _Pairs:
    """Объединяет префиксы по ключу, кодируя присутствие в четырёх источниках."""
    blocks = []
    for i, (s, quota) in enumerate(zip(_SOURCES, quotas, strict=True)):
        if quota:
            frame = candidates[s]
            block = frame.loc[frame["rank"] <= quota, _PAIR].copy()
            block["membership"] = np.uint8(1 << i)
            blocks.append(block)
    if blocks:
        joined = pd.concat(blocks, ignore_index=True)
        del blocks
        # Биты неповторяющиеся внутри пары: сумма эквивалентна побитовому OR.
        union = joined.groupby(_PAIR, sort=False, as_index=False)["membership"].sum()
        del joined
    else:
        union = pd.DataFrame({"user_idx": pd.Series(dtype="int32"),
                              "item_id": pd.Series(dtype="int64"),
                              "membership": pd.Series(dtype="uint8")})
    return evaluation.mark(union, union["membership"].to_numpy(dtype=np.uint8))


def _pool_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Отличает Recall неотсечённого объединения от Recall@100."""
    result = dict(metrics)
    result["pool_recall"] = result.pop("recall")
    return result


def _check_monotonic(rows: list[dict[str, Any]], group: str, recall_field: str) -> None:
    """Проверяет монотонность числа попаданий и Recall на вложенных префиксах."""
    for value in {row[group] for row in rows}:
        ordered = sorted((row for row in rows if row[group] == value), key=lambda x: x["depth"])
        for a, b in zip(ordered, ordered[1:]):
            if (a["n_hits"] > b["n_hits"] or a["n_cold_hits"] > b["n_cold_hits"] or
                    a["n_users_hit"] > b["n_users_hit"] or a[recall_field] > b[recall_field] + 1e-12):
                raise RuntimeError(f"Нарушена монотонность покрытия: {group}={value}")


def analyze_sources(work_dir: str | Path, candidates: Mapping[str, pd.DataFrame], *,
                    depths: Iterable[int] = (25, 50, 100)) -> dict[str, pd.DataFrame]:
    """Измеряет отдельные источники, пересечения, вклад и бюджетные объединения."""
    work_dir = Path(work_dir)
    depths = _depths(depths)
    _check_sources(candidates)
    history = _read_history(work_dir)
    evaluation = _Evaluation(work_dir, history)
    del history
    for s in _SOURCES:
        evaluation.validate(candidates[s], f"candidates[{s}]")

    single: list[dict[str, Any]] = []
    overlap: list[dict[str, Any]] = []
    pools: list[dict[str, Any]] = []
    contribution: list[dict[str, Any]] = []
    budgets: list[dict[str, Any]] = []
    for d in depths:
        pairs = _memberships(candidates, (d,) * 4, evaluation)
        for i, s in enumerate(_SOURCES):
            metrics, _ = evaluation.metrics(pairs, (pairs.mask & (1 << i)) != 0)
            single.append({"source": s, "depth": d, **metrics})
        for i, j in combinations(range(4), 2):
            bits = (1 << i) | (1 << j)
            common = (pairs.mask & bits) == bits
            intersect = int(common.sum())
            union = int(np.count_nonzero(pairs.mask & bits))
            overlap.append({"depth": d, "source_a": _SOURCES[i], "source_b": _SOURCES[j],
                            "intersection": intersect, "union": union, "jaccard": _ratio(intersect, union),
                            "shared_hits": int(np.count_nonzero(common & pairs.hits))})
        full, _ = evaluation.metrics(pairs, pairs.mask != 0)
        pools.append({"depth": d, "removed": "all_present", "max_budget": 4 * d, **_pool_metrics(full)})
        for i, s in enumerate(_SOURCES):
            bit = 1 << i
            reduced, _ = evaluation.metrics(pairs, (pairs.mask & (_ALL ^ bit)) != 0)
            pools.append({"depth": d, "removed": s, "max_budget": 3 * d, **_pool_metrics(reduced)})
            unique = pairs.mask == bit
            unique_metrics, _ = evaluation.metrics(pairs, unique)
            if unique_metrics["n_hits"] != full["n_hits"] - reduced["n_hits"]:
                raise RuntimeError(f"Несогласованный уникальный вклад {s} на глубине {d}")
            if reduced["n_hits"] > full["n_hits"] or reduced["recall"] > full["recall"] + 1e-12:
                raise RuntimeError(f"Сокращённый пул превосходит полное объединение: {s}, d={d}")
            contribution.append({"depth": d, "source": s, "unique_pairs": unique_metrics["n_pairs"],
                                 "unique_hits": unique_metrics["n_hits"], "unique_cold_hits": unique_metrics["n_cold_hits"],
                                 "unique_users_hit": unique_metrics["n_users_hit"],
                                 "delta_recall_pp": 100.0 * (full["recall"] - reduced["recall"])})
        del pairs
    _check_monotonic(single, "source", "recall")
    _check_monotonic(pools, "removed", "pool_recall")
    for profile, quotas in (("lightgcn_only", (0, 100, 0, 0)), ("equal", (25, 25, 25, 25)),
                            ("hybrid", (20, 50, 20, 10))):
        pairs = _memberships(candidates, quotas, evaluation)
        metrics, sizes = evaluation.metrics(pairs, pairs.mask != 0)
        if (sizes > 100).any():
            raise RuntimeError(f"Превышен бюджет профиля {profile}")
        budgets.append({"profile": profile, **{f"quota_{s}": q for s, q in zip(_SOURCES, quotas, strict=True)},
                        **metrics, "share_lt_100": _ratio(int((sizes < 100).sum()), len(sizes))})
        del pairs
    return {name: pd.DataFrame(rows) for name, rows in (("single", single), ("overlap", overlap),
            ("pools", pools), ("contribution", contribution), ("budgets", budgets))}


def evaluate_pool(work_dir: str | Path, pool_dir: str | Path, *,
                  depths: Iterable[int] = (25, 50, 100), limit: int = 100,
                  m: int = 100, force: bool = False) -> pd.DataFrame:
    """Оценивает RRF-базу отдельно для каждой глубины соседей опоры."""
    from .i2i import make_candidates, evaluate_candidates

    work_dir = Path(work_dir)
    depths = _depths(depths)
    limit = _positive_int(limit, "limit")
    m = _positive_int(m, "m")
    history = _read_history(work_dir)
    evaluation = _Evaluation(work_dir, history)
    pool_dir = Path(pool_dir)
    manifest = _manifest(pool_dir)
    if max(depths) > manifest["k"]:
        raise ValueError("Запрошенная глубина превышает глубину пула")
    anchor_hash = hashlib.sha256(np.sort(evaluation.positive_items.to_numpy()).tobytes()).hexdigest()
    if manifest["key_data"]["anchors"] != anchor_hash:
        raise ValueError("Пул построен для других опор. Повторите build_pool.")
    # Сохраняем каждую завершённую глубину. Разметка влияет только на кеш метрик.
    inputs = [work_dir / f"{name}.parquet" for name in ("users", "history", "validation")]
    inputs += [Path(__file__), Path(__file__).with_name("candidate_pool.py"),
               Path(__file__).with_name("i2i.py"), pool_dir / "manifest.json"]
    signature = [_sha256(path) for path in inputs] + [pd.__version__, np.__version__, m, limit]
    folder = pool_dir / "evaluation"
    folder.mkdir(exist_ok=True)
    rows = []
    verified = False
    for d in depths:
        key = hashlib.sha256(json.dumps(signature + [d]).encode()).hexdigest()
        path = folder / (key + ".parquet")
        check = path.with_suffix(".sha256")
        if not force and path.is_file() and check.is_file():
            if not verified:
                for part in manifest["parts"]:
                    _verify_part(pool_dir, part)
                verified = True
            if _sha256(path).encode() == check.read_bytes():
                rows.append(dict(pd.read_parquet(path).to_dict("records")[0], cache_hit=True))
                print(f"Глубина {d} · метрики из кеша", flush=True)
                continue
        print(f"Глубина {d} · объединяем соседей", flush=True)
        neighbors_d = baseline_neighbors(pool_dir, k=d, limit=limit)
        n_before = neighbors_d.attrs["n_pairs_before_limit"]
        n_anchors = neighbors_d.attrs["n_anchors"]
        n_after = len(neighbors_d)
        user_list = make_candidates(history, neighbors_d, m=m)
        del neighbors_d
        evaluation.validate(user_list, f"baseline[d={d}]", maximum=m)
        summary, per_user = evaluate_candidates(work_dir, user_list, m=m)
        pairs = evaluation.mark(user_list, np.ones(len(user_list), dtype=np.uint8))
        own, _ = evaluation.metrics(pairs, pairs.mask != 0)
        if summary["n_hits"] != own["n_hits"]:
            raise RuntimeError(f"d={d}: n_hits не совпадает с evaluate_candidates")
        if not np.isclose(summary["recall_at_m"], own["recall"], rtol=1e-10, atol=1e-12, equal_nan=True):
            raise RuntimeError(f"d={d}: макро-Recall не совпадает с evaluate_candidates")
        rows.append({"depth": d, "limit": limit, **summary,
                     "n_pairs_before_limit": n_before, "n_pairs_after_limit": n_after,
                     "mean_neighbors_after_limit": _ratio(n_after, n_anchors),
                     "n_cold_hits": own["n_cold_hits"], "n_cold_targets": own["n_cold_targets"],
                     "cold_hit_rate": own["cold_hit_rate"]})
        with TemporaryDirectory(dir=folder) as tmp:
            result = Path(tmp) / path.name
            pd.DataFrame([rows[-1]]).to_parquet(result, index=False)
            digest = Path(tmp) / check.name
            digest.write_bytes(_sha256(result).encode())
            result.replace(path)
            digest.replace(check)
        rows[-1]["cache_hit"] = False
        del user_list, summary, per_user, pairs, own
    return pd.DataFrame(rows)
