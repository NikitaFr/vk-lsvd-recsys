"""Пилот и последовательная оценка фильтра релевантности без переобучения."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .relevance import (
    _ID, _SCORE, _checked_json, _history, _key, _manifest, _positive,
    _resolve, _root, _run_child, _save_checked_json, _save_table, _sha, _valid,
)

_NEIGHBORS = ["anchor_id", "item_id", "rank", "similarity"]


def _threshold(value: float | None) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not np.isfinite(result) or not 0 <= result <= 1:
        raise ValueError("threshold должен быть конечным числом в [0,1] или None.")
    return result


def _score_manifest(score_dir: Path) -> dict:
    sm = _manifest(score_dir)
    for b in sm["blocks"]:
        path = score_dir / b["name"]
        if not _valid(path) or _sha(path) != b["sha256"]:
            raise ValueError(f"Повреждён блок прогноза {path}. Вызовите score_relevance для восстановления.")
    return sm


def _score_frames(score_dir: Path, manifest: dict,
                  columns: list[str]) -> Iterator[pd.DataFrame]:
    for b in manifest["blocks"]:
        path = score_dir / b["name"]
        frame = pd.read_parquet(path, columns=columns, use_threads=False)
        if len(frame) != b["n_pairs"]:
            raise ValueError(f"Неверное число строк: {path}")
        yield frame


def _neighbors(score_dir: Path, manifest: dict, threshold: float | None) -> pd.DataFrame:
    parts = []
    for frame in _score_frames(score_dir, manifest, _SCORE):
        if threshold is not None:
            frame = frame.loc[frame.relevance_score.ge(threshold)]
        if frame.empty:
            continue
        out = frame[_ID].copy()
        out["rank"] = (frame.groupby("anchor_id", sort=False).cumcount()+1).to_numpy(dtype=np.int32)
        out["similarity"] = frame.base_rrf.to_numpy(dtype=np.float32)
        parts.append(out)
    if not parts:
        return pd.DataFrame({k: pd.Series(dtype=d) for k, d in
                             zip(_NEIGHBORS, ("int64", "int64", "int32", "float32"))})
    return pd.concat(parts, ignore_index=True)[_NEIGHBORS]


def _holdout(score_dir: Path, manifest: dict) -> pd.DataFrame:
    cache = score_dir.resolve().parent.parent.parent
    sample = _resolve(cache, manifest["sample_dir"])
    sample_manifest = _manifest(sample)
    file = sample / "pairs.parquet"
    if (not _valid(file) or _sha(file) != manifest["sample_sha"]
            or sample_manifest["pairs_sha"] != manifest["sample_sha"]):
        raise ValueError(f"Отложенная разметка отсутствует или повреждена: {file}")
    # Маленькая таблица для примеров и повторной оценки с новыми порогами.
    hold_key = _key("holdout", manifest["blocks"], manifest["sample_sha"])
    joined_path = score_dir / f"holdout-{hold_key}.parquet"
    if _valid(joined_path):
        return pd.read_parquet(joined_path, use_threads=False)
    labels = pd.read_parquet(file, columns=_ID + ["split", "y", "cos_tfidf", "cos_e5"], use_threads=False)
    labels = labels.loc[labels.split.eq("holdout")].drop(columns="split")
    anchors = labels.anchor_id.unique()
    kept = []
    for frame in _score_frames(score_dir, manifest, _SCORE):
        part = frame.loc[frame.anchor_id.isin(anchors)]
        if not part.empty:
            kept.append(part)
    if kept:
        predictions = pd.concat(kept, ignore_index=True)
    else:
        predictions = pd.DataFrame({k: pd.Series(dtype=labels[k].dtype if k in _ID else "float32")
                                    for k in _SCORE})
    joined = labels.merge(predictions, on=_ID, how="left", validate="one_to_one", sort=False)
    if joined.relevance_score.isna().any():
        raise ValueError("Не все отложенные пары найдены в прогнозе; проверьте совместимость кеша.")
    _save_table(joined_path, joined)
    return joined


def _ratio(n: int | float, d: int | float) -> float:
    return float(n / d) if d else float("nan")


def _label_metrics(holdout: pd.DataFrame, threshold: float | None) -> dict:
    kept = holdout if threshold is None else holdout.loc[holdout.relevance_score.ge(threshold)]
    n = len(kept)
    labeled = int(kept.y.ge(0).sum())
    positive = int(kept.y.eq(1).sum())
    return dict(n_holdout_kept=n, n_labeled_kept=labeled, n_positive_kept=positive,
                labeled_share=_ratio(labeled, n), related_share=_ratio(positive, labeled),
                positive_retention=_ratio(positive, int(holdout.y.eq(1).sum())))


def _cold_metrics(validation: pd.DataFrame, positive: np.ndarray, candidates: pd.DataFrame,
                  m: int) -> dict:
    targets = validation.loc[validation.rating.eq(1) & ~validation.item_id.isin(positive),
                             ["user_idx", "item_id"]].drop_duplicates()
    recommended = candidates.loc[candidates["rank"].le(m), ["user_idx", "item_id"]].drop_duplicates()
    hits = len(targets.merge(recommended, on=["user_idx", "item_id"], how="inner"))
    return dict(n_cold_targets=len(targets), n_cold_hits=hits,
                cold_hit_rate=_ratio(hits, len(targets)))


def _plain(row: dict) -> dict:
    return {str(k): v.item() if isinstance(v, np.generic) else v for k,v in row.items()}


def pilot_relevance(work_dir: Path, cache_dir: Path, pool_dir: Path, *,
                    tfidf_key: str, e5_key: str, seed: int = 42,
                    threads: int = 2, force: bool = False) -> dict:
    """Запускает изолированный пилот на первых двух блоках, не запуская основной расчёт."""
    return _run_child("pilot", Path(cache_dir), threads, work=Path(work_dir),
                      pool=Path(pool_dir), tfidf_key=tfidf_key, e5_key=e5_key,
                      seed=seed, force=force)


def load_neighbors(score_dir: Path, *, threshold: float | None = None) -> pd.DataFrame:
    """Читает базовых или отфильтрованных соседей в исходном порядке с непрерывными рангами."""
    score_dir = Path(score_dir)
    threshold = _threshold(threshold)
    return _neighbors(score_dir, _score_manifest(score_dir), threshold)


def evaluate_filters(work_dir: Path, cache_dir: Path, score_dir: Path, *,
                     thresholds: tuple[float, ...] = (0.3, 0.5, 0.7), m: int = 100,
                     force: bool = False) -> pd.DataFrame:
    """Сравнивает baseline и пороги: псевдометки, длины списков, пользовательский Recall и холодные цели."""
    from .i2i import make_candidates, evaluate_candidates

    work_dir, cache_dir, score_dir = map(Path, (work_dir, cache_dir, score_dir))
    if not isinstance(m, int) or m <= 0:
        raise ValueError("m должен быть положительным целым числом.")
    values = [_threshold(t) for t in thresholds]
    if any(t is None for t in values) or len(set(values)) != len(values):
        raise ValueError("Пороги должны быть уникальными числами; baseline добавляется автоматически.")
    manifest = _score_manifest(score_dir)
    # Проверка совместимости только с входами, доступными при обучении.
    identity = manifest["identity"]
    if (identity["history_sha"] != _sha(work_dir / "history.parquet")
            or identity["items_sha"] != _sha(work_dir / "items.parquet")):
        raise ValueError("Прогноз построен для другой истории или каталога.")
    eval_key = _key("evaluation", manifest["key"], manifest["blocks"], manifest["sample_sha"],
                    _sha(Path(__file__).with_name("i2i.py")), identity["history_sha"], _sha(work_dir / "validation.parquet"),
                    _sha(work_dir / "users.parquet"), m)
    directory = _root(cache_dir) / "metrics" / eval_key
    history = _history(work_dir)
    positive = _positive(history)
    holdout = None
    validation = None
    rows = []
    for threshold in [None, *values]:
        tic = time.perf_counter()
        row_key = _key("threshold", eval_key, threshold)
        meta = directory / f"{row_key}.json"
        if not force and _valid(meta):
            row = _checked_json(meta)
            row["cache_hit"] = True
            rows.append(row)
            continue
        # Сначала строится пользовательская выдача, только затем читается validation.
        print("Без фильтра" if threshold is None else f"Порог {threshold:g}", flush=True)
        neighbors = _neighbors(score_dir, manifest, threshold)
        n_pairs = len(neighbors)
        n_nonempty = int(neighbors.anchor_id.nunique())
        n_anchors = len(positive)
        if n_nonempty > n_anchors or not np.isin(neighbors.anchor_id.unique(), positive).all():
            raise ValueError("Прогноз содержит опоры вне положительной истории.")
        candidates = make_candidates(history, neighbors, m=m)
        del neighbors
        summary, per_user = evaluate_candidates(work_dir, candidates, m=m)
        del per_user
        if validation is None:
            validation = pd.read_parquet(work_dir / "validation.parquet",
                                         columns=["user_idx", "item_id", "rating"], use_threads=False)
        cold = _cold_metrics(validation, positive, candidates, m)
        del candidates
        if holdout is None:
            holdout = _holdout(score_dir, manifest)
        row = dict(variant="baseline" if threshold is None else f"threshold_{threshold:g}",
                   threshold=threshold, n_pairs=n_pairs, n_anchors=n_anchors,
                   mean_neighbors=_ratio(n_pairs, n_anchors),
                   n_empty_anchors=n_anchors-n_nonempty,
                   retained_share=_ratio(n_pairs, manifest["n_pairs"]),
                   **_label_metrics(holdout, threshold))
        row.update(dict(summary))
        row.update(cold)
        row.update(seconds=time.perf_counter()-tic, cache_hit=False,
                   key=row_key, evaluation_key=eval_key, score_key=manifest["key"])
        row = _plain(row)
        _save_checked_json(meta, row)
        rows.append(row)
        gc.collect()
    result = pd.DataFrame(rows)
    result["delta_pp"] = 100*(result.recall_at_m-result.iloc[0].recall_at_m)
    ordered = result.assign(_t=result.threshold.fillna(-1)).sort_values("_t")
    for col in ("n_pairs", "n_positive_kept"):
        if (ordered[col].diff().dropna() > 0).any():
            raise ValueError(f"Нарушена монотонность {col} при ужесточении порога.")
    for col in ("n_users_eval", "n_users_excluded", "n_targets", "n_cold_targets"):
        if result[col].nunique(dropna=False) > 1:
            raise ValueError(f"Между вариантами изменился фиксированный набор целей/пользователей: {col}")
    return result


def filter_examples(work_dir: Path, score_dir: Path, *, threshold: float,
                    n: int = 5, seed: int = 42) -> pd.DataFrame:
    """Возвращает до n принятых и n отклонённых размеченных пар; ошибки отбираются первыми."""
    score_dir, work_dir = Path(score_dir), Path(work_dir)
    threshold = _threshold(threshold)
    if threshold is None or not isinstance(n, int) or n < 0:
        raise ValueError("Нужен числовой threshold и неотрицательное целое n.")
    manifest = _score_manifest(score_dir)
    if _sha(work_dir / "items.parquet") != manifest["identity"]["items_sha"]:
        raise ValueError("Каталог статей не соответствует прогнозу.")
    hold = _holdout(score_dir, manifest)
    hold = hold.loc[hold.y.ge(0)].copy()
    hold["accepted"] = hold.relevance_score.ge(threshold)
    hold["error"] = hold.accepted.ne(hold.y.eq(1))
    hold["decision"] = np.where(hold.accepted, "accepted", "rejected")
    rng = np.random.default_rng(seed)
    parts = []
    for decision in (True, False):
        group = hold.loc[hold.accepted.eq(decision)]
        errors = group.loc[group.error]
        correct = group.loc[~group.error]
        n_err = min(len(errors), max((n+1)//2, n-len(correct)))
        take_error = errors.iloc[rng.permutation(len(errors))[:n_err]]
        take_correct = correct.iloc[rng.permutation(len(correct))[:max(0,n-len(take_error))]]
        parts.append(pd.concat([take_error, take_correct]))
    out = pd.concat(parts, ignore_index=True)
    titles = pd.read_parquet(work_dir / "items.parquet", columns=["item_id", "title"], use_threads=False).set_index("item_id").title
    out["anchor_title"] = out.anchor_id.map(titles)
    out["item_title"] = out.item_id.map(titles)
    out["selection"] = "Примеры совпадений и ошибок, случайный отбор внутри групп"
    return out[["anchor_id", "item_id", "anchor_title", "item_title", "base_rank",
                "relevance_score", "y", "decision", "error", "cos_tfidf", "cos_e5", "selection"]]
