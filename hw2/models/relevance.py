"""Лёгкая модель релевантности; тяжёлые стадии выполняются в дочернем процессе."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from scipy import sparse

_VERSION = "relevance-v2"
_SOURCE = ("als", "lightgcn")
FEATURES = tuple(
    [f"{s}_{f}" for s in _SOURCE for f in ("present", "inverse_rank", "similarity")]
    + [f"{side}_{f}" for side in ("anchor", "item")
       for f in ("log_count", "log_positive", "positive_share", "no_positive")]
    + ["anchor_title_words", "item_title_words", "title_jaccard"]
)
_ID = ["anchor_id", "item_id"]
_BASE = _ID + ["base_rank", "base_rrf"] + [
    f"{f}_{s}" for s in _SOURCE for f in ("rank", "sim")
]
_SCORE = _ID + ["base_rank", "base_rrf", "relevance_score"]
_WORD = re.compile(r"\b\w+\b", re.UNICODE)
_CONFIG = dict(iterations=150, depth=5, learning_rate=0.1, loss_function="Logloss",
               task_type="CPU", allow_writing_files=False, verbose=False, use_best_model=False)
_MAX_BLOCK = 50_000


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Не найден обязательный артефакт: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps([_VERSION, *parts], sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()


def _atomic(path: Path, writer: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, obj: Any) -> None:
    _atomic(path, lambda p: p.write_text(json.dumps(obj, ensure_ascii=False, indent=2),
                                         encoding="utf-8"))


def _side(path: Path) -> Path:
    return path.with_name(path.name + ".sha256.json")


def _seal(path: Path) -> None:
    _write_json(_side(path), {"sha256": _sha(path)})


def _valid(path: Path) -> bool:
    try:
        return _json(_side(path))["sha256"] == _sha(path)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _save_table(path: Path, df: pd.DataFrame) -> None:
    _atomic(path, lambda p: df.to_parquet(p, index=False))
    _seal(path)


def _save_checked_json(path: Path, obj: Any) -> None:
    _write_json(path, obj)
    _seal(path)


def _checked_json(path: Path) -> dict:
    if not _valid(path):
        raise ValueError(f"Отсутствующий или повреждённый кеш: {path}")
    return _json(path)


def _manifest(directory: Path) -> dict:
    return _checked_json(directory / "manifest.json")


def _done(directory: Path, manifest: dict) -> None:
    _save_checked_json(directory / "manifest.json", manifest)


def _try_manifest(directory: Path) -> dict | None:
    try:
        return _manifest(directory)
    except (OSError, ValueError):
        return None


def _root(cache_dir: Path) -> Path:
    return Path(cache_dir).resolve() / "relevance"


def _rel(path: Path, cache_dir: Path) -> str:
    return path.resolve().relative_to(Path(cache_dir).resolve()).as_posix()


def _resolve(cache_dir: Path, relative: str) -> Path:
    root = Path(cache_dir).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root / "relevance"):
        raise ValueError(f"Недопустимый путь в манифесте: {relative}")
    return result


def _cat_version() -> str:
    try:
        return version("catboost")
    except PackageNotFoundError as exc:
        raise RuntimeError("Не установлен catboost. Установите совместимую с Python версию CatBoost.") from exc


def _identity(work_dir: Path, pool_dir: Path) -> dict:
    p = _json(pool_dir / "manifest.json")
    if p.get("k") != 100 or p.get("e5_variant") != "e5_128":
        raise ValueError("Требуется пул k=100, e5_variant=e5_128.")
    if not p.get("key") or "n_anchors" not in p.get("stats", {}):
        raise ValueError("В манифесте пула отсутствует key или stats.n_anchors.")
    return dict(pool_key=p["key"], pool_manifest_sha=_sha(pool_dir / "manifest.json"),
                history_sha=_sha(work_dir / "history.parquet"),
                items_sha=_sha(work_dir / "items.parquet"))


def _history(work: Path) -> pd.DataFrame:
    return pd.read_parquet(work / "history.parquet", columns=["user_idx", "item_id", "rating"])


def _positive(history: pd.DataFrame) -> np.ndarray:
    return np.sort(history.loc[history.rating.eq(1), "item_id"].unique().astype(np.int64))


def _split_anchors(anchors: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    chosen = np.random.default_rng(seed).permutation(anchors)[:2500]
    if len(chosen) < 2:
        raise ValueError("Для разбиения требуются как минимум две положительные опоры.")
    n_hold = max(1, len(chosen) // 5)
    return chosen[n_hold:], chosen[:n_hold]


def _top(frame: pd.DataFrame) -> pd.DataFrame:
    # iter_pool уже упорядочен. Не сортируем заново и не приводим ID к float.
    rank = frame.groupby("anchor_id", sort=False).cumcount() + 1
    keep = rank.le(100)
    out = frame.loc[keep, _ID + ["rrf"] + [f"{f}_{s}" for s in _SOURCE
                                         for f in ("rank", "sim")]].copy()
    out.rename(columns={"rrf": "base_rrf"}, inplace=True)
    out["base_rank"] = rank[keep].to_numpy(dtype=np.int32)
    types = {"anchor_id": "int64", "item_id": "int64", "base_rank": "int32",
             "base_rrf": "float64"}
    for s in _SOURCE:
        types.update({f"rank_{s}": "int16", f"sim_{s}": "float32"})
    return out[_BASE].astype(types).reset_index(drop=True)


def _chunks(frame: pd.DataFrame, limit: int = _MAX_BLOCK) -> Iterator[pd.DataFrame]:
    # Не разрезаем опоры; после top каждая имеет не более 100 строк.
    ids = frame.anchor_id.to_numpy()
    start = 0
    while start < len(frame):
        end = min(start + limit, len(frame))
        if end < len(frame) and ids[end - 1] == ids[end]:
            while end > start and ids[end - 1] == ids[end]:
                end -= 1
        if end == start:
            raise ValueError("Опора превышает размер допустимого блока.")
        yield frame.iloc[start:end].reset_index(drop=True)
        start = end


def _base_blocks(work: Path, cache: Path, pool: Path, identity: dict,
                 positive: np.ndarray) -> tuple[Path, dict, bool]:
    from .candidate_pool import iter_pool

    base_key = _key("base", identity["pool_key"], identity["pool_manifest_sha"],
                    identity["history_sha"], 100, _MAX_BLOCK)
    directory = _root(cache) / "base" / base_key
    expected_anchors = _json(pool / "manifest.json").get("key_data", {}).get("anchors")
    if expected_anchors and expected_anchors != hashlib.sha256(positive.tobytes()).hexdigest():
        raise ValueError("Опоры из истории не совпадают с пулом раздела 8.")
    old = _try_manifest(directory)
    if old and all(_valid(directory / b["name"]) and
                   _sha(directory / b["name"]) == b["sha256"] for b in old["blocks"]):
        return directory, old, True
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").unlink(missing_ok=True)
    blocks = []
    for raw in iter_pool(pool, k=100):
        top = _top(raw)
        top = top.loc[top.anchor_id.isin(positive)]
        for block in _chunks(top):
            name = f"block-{len(blocks):06d}.parquet"
            path = directory / name
            expected = (old["blocks"][len(blocks)]["sha256"]
                        if old and len(blocks) < len(old["blocks"]) else None)
            if not _valid(path) or (expected is not None and _sha(path) != expected):
                _save_table(path, block)
            blocks.append(dict(name=name, n_pairs=len(block), sha256=_sha(path)))
    manifest = dict(key=base_key, blocks=blocks, n_pairs=sum(b["n_pairs"] for b in blocks),
                    n_anchors=len(positive), identity=identity)
    _done(directory, manifest)
    return directory, manifest, False


def _sample_blocks(directory: Path, manifest: dict, train: np.ndarray,
                   hold: np.ndarray) -> pd.DataFrame:
    parts = []
    chosen = np.concatenate([train, hold])
    for b in manifest["blocks"]:
        block = pd.read_parquet(directory / b["name"])
        part = block.loc[block.anchor_id.isin(chosen)]
        if not part.empty:
            parts.append(part)
    if not parts:
        raise ValueError("Для выбранных опор нет пар в пуле.")
    return pd.concat(parts, ignore_index=True)


def _remove_reverse(sample: pd.DataFrame, train: np.ndarray, hold: np.ndarray
                    ) -> tuple[pd.DataFrame, dict]:
    tr = sample.loc[sample.anchor_id.isin(train)].copy()
    va = sample.loc[sample.anchor_id.isin(hold)].copy()
    if len(tr) > 200_000 or len(va) > 50_000:
        raise ValueError("Превышен предел размера выборки.")
    reverse = pd.MultiIndex.from_arrays([va.item_id, va.anchor_id])
    idx = pd.MultiIndex.from_frame(tr[_ID])
    remove = idx.isin(reverse)
    counts = dict(train_before_reverse=len(tr), holdout_before_reverse=len(va),
                  reverse_removed=int(remove.sum()))
    tr = tr.loc[~remove].assign(split="train")
    va = va.assign(split="holdout")
    return pd.concat([tr, va], ignore_index=True), counts


def _label(sample: pd.DataFrame, cache: Path, tfidf_key: str, e5_key: str
           ) -> tuple[pd.DataFrame, dict]:
    from .content import pair_similarity

    for name, key in (("tfidf", tfidf_key), ("e5_128", e5_key)):
        if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError(f"Неверный ключ представления {name}")
        info = _json(cache / "content" / "representations" / key / "info.json")
        if info.get("variant") != name or info.get("key") != key:
            raise ValueError(f"Нужен кеш {name}, получен {info.get('variant')}")
    result = sample.copy()
    for column, key in (("cos_tfidf", tfidf_key), ("cos_e5", e5_key)):
        try:
            values = np.asarray(pair_similarity(cache, result[_ID], key=key), dtype=np.float32)
        except Exception as exc:
            raise RuntimeError(f"Не удалось прочитать представление {key!r} из {cache}: {exc}") from exc
        if values.shape != (len(result),):
            raise ValueError(f"Неверный размер pair_similarity для {key!r}: {values.shape}")
        result[column] = values
    return _apply_labels(result)


def _apply_labels(result: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    result = result.copy()
    cols = ["cos_tfidf", "cos_e5"]
    x = result[cols].to_numpy()
    finite = np.isfinite(x).all(axis=1)
    tr = result.split.eq("train").to_numpy()
    if not (tr & finite).any():
        raise ValueError("Нет обучающих пар с обоими конечными косинусами.")
    low, high = np.percentile(x[tr & finite], [30, 70], axis=0)
    if np.any(low >= high):
        raise ValueError(f"Совпали границы 30/70 процентилей: {low}, {high}.")
    y = np.full(len(result), -1, dtype=np.int8)
    y[finite & (x <= low).all(axis=1)] = 0
    y[finite & (x >= high).all(axis=1)] = 1
    result["y"] = y
    info = {"bounds": {c: {"p30": float(low[i]), "p70": float(high[i])}
                       for i, c in enumerate(cols)}}
    for split, mask in (("train", tr), ("holdout", ~tr)):
        n = int(mask.sum())
        n0, n1 = (int((mask & (y == k)).sum()) for k in (0, 1))
        missing = int((mask & ~finite).sum())
        info[split] = dict(n_pairs=n, n_labeled=n0+n1, n_negative=n0, n_positive=n1,
                           n_missing=missing, n_ambiguous=n-n0-n1-missing,
                           labeled_share=(n0+n1)/n if n else float("nan"))
    if not info["train"]["n_negative"] or not info["train"]["n_positive"]:
        raise ValueError(f"После разметки отсутствует обучающий класс: {info['train']}; "
                         f"границы: {info['bounds']}")
    return result, info


class _Features:
    def __init__(self, work: Path, history: pd.DataFrame):
        stats = history.groupby("item_id", sort=False).rating.agg(["size", "sum"])
        self.hist_index = pd.Index(stats.index, dtype="int64")
        total = stats["size"].to_numpy(dtype=np.float64)
        pos = stats["sum"].to_numpy(dtype=np.float64)
        self.stats = np.vstack([np.column_stack([np.log1p(total), np.log1p(pos),
                                                 pos / total, pos == 0]),
                                [0, 0, 0, 1]]).astype(np.float32)
        items = pd.read_parquet(work / "items.parquet", columns=["item_id", "title"])
        if items.item_id.duplicated().any():
            raise ValueError("В items.parquet есть повторные item_id.")
        self.item_index = pd.Index(items.item_id, dtype="int64")
        vocab: dict[str, int] = {}
        indptr = [0]
        indices: list[int] = []
        lengths = []
        for title in items.title:
            words = _WORD.findall(str(title).lower()) if pd.notna(title) else []
            lengths.append(len(words))
            indices.extend(sorted(vocab.setdefault(word, len(vocab)) for word in sorted(set(words))))
            indptr.append(len(indices))
        indptr.append(len(indices))  # неизвестный ID — пустой заголовок
        self.words = sparse.csr_matrix((np.ones(len(indices), dtype=np.int32),
                                        np.asarray(indices, dtype=np.int32),
                                        np.asarray(indptr, dtype=np.int64)),
                                       shape=(len(items)+1, len(vocab)))
        self.lengths = np.asarray(lengths + [0], dtype=np.float32)
        self.unique_words = np.diff(self.words.indptr).astype(np.int64)

    def transform(self, pairs: pd.DataFrame) -> pd.DataFrame:
        columns: dict[str, np.ndarray] = {}
        for s in _SOURCE:
            rank = pairs[f"rank_{s}"].to_numpy()
            present = rank > 0
            inverse = np.zeros(len(rank), dtype=np.float32)
            np.divide(1., rank, out=inverse, where=present)
            sim = pairs[f"sim_{s}"].to_numpy(dtype=np.float32, copy=True)
            sim[~present] = np.nan
            columns.update({f"{s}_present": present.astype(np.float32),
                            f"{s}_inverse_rank": inverse, f"{s}_similarity": sim})
        title_rows = []
        for side, idcol in zip(("anchor", "item"), _ID):
            ids = pairs[idcol].to_numpy(dtype=np.int64)
            hist = self.hist_index.get_indexer(ids)
            for i, f in enumerate(("log_count", "log_positive", "positive_share", "no_positive")):
                columns[f"{side}_{f}"] = self.stats[hist, i]
            rows = self.item_index.get_indexer(ids)
            rows[rows < 0] = len(self.item_index)
            title_rows.append(rows)
            columns[f"{side}_title_words"] = self.lengths[rows]
        a, b = title_rows
        jaccard = np.zeros(len(pairs), dtype=np.float32)
        for start in range(0, len(pairs), 4096):
            sl = slice(start, start+4096)
            aa, bb = a[sl], b[sl]
            inter = np.asarray(self.words[aa].multiply(self.words[bb]).sum(axis=1,
                                                                            dtype=np.int64)).ravel()
            union = self.unique_words[aa] + self.unique_words[bb] - inter
            np.divide(inter, union, out=jaccard[sl], where=union > 0)
        columns["title_jaccard"] = jaccard
        return pd.DataFrame(columns, columns=list(FEATURES), dtype=np.float32)


def _train(sample: pd.DataFrame, features: _Features, seed: int, threads: int
           ) -> tuple[Any, dict]:
    from catboost import CatBoostClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    tr = sample.loc[sample.split.eq("train") & sample.y.ge(0)]
    va = sample.loc[sample.split.eq("holdout") & sample.y.ge(0)]
    tic = time.perf_counter()
    x_train = features.transform(tr)
    x_val = features.transform(va)
    feat_time = time.perf_counter()-tic
    model = CatBoostClassifier(**_CONFIG, random_seed=seed, thread_count=threads)
    tic = time.perf_counter()
    model.fit(x_train, tr.y)
    fit_time = time.perf_counter()-tic
    del x_train
    auc = ap = float("nan")
    reasons = {}
    tic = time.perf_counter()
    if len(va):
        pred = _predict(model, x_val, threads)
        if va.y.nunique() == 2:
            auc = float(roc_auc_score(va.y, pred))
        else:
            reasons["roc_auc"] = "На размеченной проверке только один класс."
        if va.y.eq(1).any():
            ap = float(average_precision_score(va.y, pred))
        else:
            reasons["average_precision"] = "На размеченной проверке нет положительных пар."
    else:
        reasons = dict(roc_auc="Нет размеченных проверочных пар.",
                       average_precision="Нет размеченных проверочных пар.")
    return model, dict(roc_auc=auc, average_precision=ap, metric_notes=reasons,
                       holdout_positive_share=float(va.y.mean()) if len(va) else float("nan"),
                       feature_importance=dict(zip(FEATURES, map(float, model.feature_importances_))),
                       seconds=dict(features=feat_time, training=fit_time,
                                    holdout_metrics=time.perf_counter()-tic))


def _predict(model: Any, x: pd.DataFrame, threads: int) -> np.ndarray:
    index = list(model.classes_).index(1)
    pred = np.asarray(model.predict_proba(x, thread_count=threads)[:, index], dtype=np.float32)
    if not np.isfinite(pred).all() or np.any((pred < 0) | (pred > 1)):
        raise ValueError("Некорректные баллы CatBoost: ожидаются конечные значения в [0,1].")
    return pred


def _fit(work: Path, cache: Path, pool: Path, tfidf_key: str, e5_key: str,
         seed: int, threads: int, force: bool) -> tuple[str, dict]:
    t = time.perf_counter()
    identity = _identity(work, pool)
    cb = _cat_version()
    history = _history(work)
    positive = _positive(history)
    train, hold = _split_anchors(positive, seed)
    base, bm, base_hit = _base_blocks(work, cache, pool, identity, positive)
    print(f"База · {bm['n_pairs']:,} пар", flush=True)
    base_seconds = time.perf_counter()-t
    sample_key = _key("sample", bm["key"], tfidf_key, e5_key, seed, 2500, 0.2, [30, 70])
    sample_dir = _root(cache) / "samples" / sample_key
    sample_file = sample_dir / "pairs.parquet"
    sm = _try_manifest(sample_dir)
    sample_hit = bool(sm and _valid(sample_file) and sm["pairs_sha"] == _sha(sample_file))
    if not sample_hit:
        print("Подготовка выборки и разметка по двум косинусам", flush=True)
        tic = time.perf_counter()
        raw = _sample_blocks(base, bm, train, hold)
        sample, counts = _remove_reverse(raw, train, hold)
        sampling_seconds = time.perf_counter()-tic
        tic = time.perf_counter()
        sample, labels = _label(sample, cache, tfidf_key, e5_key)
        label_seconds = time.perf_counter()-tic
        _save_table(sample_file, sample)
        sm = dict(key=sample_key, pairs_sha=_sha(sample_file), train_anchors=train.tolist(),
                  holdout_anchors=hold.tolist(), counts=counts, labels=labels,
                  tfidf_key=tfidf_key, e5_key=e5_key,
                  seconds=dict(sampling=sampling_seconds, labeling=label_seconds))
        _done(sample_dir, sm)
    model_key = _key("model", identity, sample_key, sm["pairs_sha"], FEATURES,
                     _CONFIG, cb, seed, threads)
    directory = _root(cache) / "models" / model_key
    model_file = directory / "model.cbm"
    mm = _try_manifest(directory)
    if (not force and mm and _valid(model_file)
            and mm["model_sha"] == _sha(model_file)):
        return str(directory), dict(mm["info"], cache_hit=True,
                                    base_cache_hit=base_hit, sample_cache_hit=sample_hit)
    (directory / "manifest.json").unlink(missing_ok=True)
    sample = pd.read_parquet(sample_file)
    tic = time.perf_counter()
    features = _Features(work, history)
    preparation = time.perf_counter()-tic
    print("Обучение CatBoost", flush=True)
    model, info = _train(sample, features, seed, threads)
    _atomic(model_file, lambda p: model.save_model(str(p), format="cbm"))
    _seal(model_file)
    info.update(key=model_key, base_key=bm["key"], sample_key=sample_key, model_key=model_key,
                catboost_version=cb, cache_hit=False, base_cache_hit=base_hit,
                sample_cache_hit=sample_hit, counts=sm["counts"], labels=sm["labels"],
                n_train_anchors=len(train), n_holdout_anchors=len(hold),
                note="Согласие с псевдометками условно на исходном топ-100, не вероятность лайка.")
    info["seconds"].update(base=base_seconds, preparation=preparation,
                           **sm["seconds"], total=time.perf_counter()-t)
    _done(directory, dict(key=model_key, identity=identity, info=info, features=list(FEATURES),
                          config=_CONFIG, seed=seed, threads=threads, catboost_version=cb,
                          base_dir=_rel(base, cache), sample_dir=_rel(sample_dir, cache),
                          model_sha=_sha(model_file)))
    return str(directory), info


def _score(work: Path, cache: Path, pool: Path, model_dir: Path, threads: int,
           force: bool) -> tuple[str, dict]:
    from catboost import CatBoostClassifier

    t = time.perf_counter()
    identity = _identity(work, pool)
    _rel(model_dir, cache)  # модель должна находиться внутри текущего кеша
    mm = _manifest(model_dir)
    if mm["identity"] != identity or mm["features"] != list(FEATURES):
        raise ValueError("Модель несовместима с текущим пулом, историей, каталогом или признаками.")
    if mm["catboost_version"] != _cat_version():
        raise ValueError("Версия CatBoost отличается от версии сохранённой модели.")
    model_file = model_dir / "model.cbm"
    if not _valid(model_file) or _sha(model_file) != mm["model_sha"]:
        raise ValueError(f"Повреждена модель: {model_file}")
    sample_dir = _resolve(cache, mm["sample_dir"])
    sm = _manifest(sample_dir)
    if (not _valid(sample_dir / "pairs.parquet")
            or sm["pairs_sha"] != _sha(sample_dir / "pairs.parquet")):
        raise ValueError(f"Повреждена разметка: {sample_dir}")
    base = _resolve(cache, mm["base_dir"])
    bm = _manifest(base)
    if not all(_valid(base / b["name"]) and _sha(base / b["name"]) == b["sha256"]
               for b in bm["blocks"]):
        # Восстановление базовых блоков — только чтение существующего пула.
        base, bm, _ = _base_blocks(work, cache, pool, identity, _positive(_history(work)))
    key = _key("score", mm["key"], mm["model_sha"], bm["key"], bm["blocks"], threads)
    directory = _root(cache) / "scores" / key
    old = _try_manifest(directory)
    if not force and old and all(_valid(directory / b["name"]) and
                                  _sha(directory / b["name"]) == b["sha256"]
                                  for b in old["blocks"]):
        return str(directory), dict(old["info"], cache_hit=True)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").unlink(missing_ok=True)
    if force:
        for b in bm["blocks"]:
            (directory / b["name"]).unlink(missing_ok=True)
            _side(directory / b["name"]).unlink(missing_ok=True)
    model = None
    features = None
    feat_sec = pred_sec = prep_sec = 0.
    blocks = []
    reused = 0
    for i, b in enumerate(bm["blocks"]):
        dest = directory / b["name"]
        expected = (old["blocks"][i]["sha256"]
                    if old and i < len(old["blocks"]) else None)
        if _valid(dest) and (expected is None or _sha(dest) == expected):
            reused += 1
        else:
            if model is None:
                tic = time.perf_counter()
                model = CatBoostClassifier()
                model.load_model(str(model_file))
                if list(model.feature_names_) != list(FEATURES):
                    raise ValueError("Несовместимые имена признаков в CBM.")
                features = _Features(work, _history(work))
                prep_sec = time.perf_counter()-tic
            frame = pd.read_parquet(base / b["name"])
            if len(frame) > _MAX_BLOCK:
                raise ValueError("Слишком большой блок прогноза.")
            tic = time.perf_counter()
            x = features.transform(frame)
            feat_sec += time.perf_counter()-tic
            tic = time.perf_counter()
            pred = _predict(model, x, threads)
            pred_sec += time.perf_counter()-tic
            out = frame[_SCORE[:-1]].copy()
            out["relevance_score"] = pred
            _save_table(dest, out)
            del frame, x, pred, out
        blocks.append(dict(name=b["name"], n_pairs=b["n_pairs"], sha256=_sha(dest)))
        if (i+1) % 10 == 0 or i+1 == len(bm["blocks"]):
            print(f"score: {i+1}/{len(bm['blocks'])}, elapsed={time.perf_counter()-t:.2f}s",
                  flush=True)
    info = dict(key=key, score_key=key, model_key=mm["key"], sample_key=sm["key"],
                base_key=bm["key"], cache_hit=False, n_pairs=bm["n_pairs"],
                n_anchors=bm["n_anchors"], n_blocks=len(blocks), reused_blocks=reused,
                counts=sm["counts"], labels=sm["labels"],
                catboost_version=mm["catboost_version"],
                seconds=dict(preparation=prep_sec, features=feat_sec, prediction=pred_sec,
                             total=time.perf_counter()-t))
    _done(directory, dict(key=key, identity=identity, info=info,
                          model_dir=_rel(model_dir, cache), model_sha=mm["model_sha"],
                          sample_dir=mm["sample_dir"],
                          sample_sha=sm["pairs_sha"], blocks=blocks,
                          n_pairs=bm["n_pairs"], n_anchors=bm["n_anchors"]))
    return str(directory), info


def _pilot(work: Path, cache: Path, pool: Path, tfidf_key: str, e5_key: str,
           seed: int, threads: int, force: bool) -> dict:
    from itertools import islice
    from .candidate_pool import iter_pool

    t = time.perf_counter()
    identity = _identity(work, pool)
    cb = _cat_version()
    key = _key("pilot", identity, tfidf_key, e5_key, seed, threads, cb, FEATURES, _CONFIG)
    directory = _root(cache) / "pilot" / key
    old = _try_manifest(directory)
    if not force and old:
        return dict(old["info"], cache_hit=True)
    history = _history(work)
    positive = _positive(history)
    parts, n_anchors = [], 0
    for raw in islice(iter_pool(pool, k=100), 2):
        top = _top(raw)
        available = top.loc[top.anchor_id.isin(positive), "anchor_id"].unique()
        selected = available[:200-n_anchors]
        parts.append(top.loc[top.anchor_id.isin(selected)])
        n_anchors += len(selected)
        if n_anchors >= 200:
            break
    info = dict(key=key, pilot_key=key, cache_hit=False, catboost_version=cb,
                n_anchors=n_anchors, n_pairs=sum(map(len, parts)), seconds={},
                status="ok")
    stage = "sampling"
    try:
        if not parts:
            raise ValueError("Первые блоки пула пусты.")
        raw = pd.concat(parts, ignore_index=True)
        train, hold = _split_anchors(np.sort(raw.anchor_id.unique()), seed)
        sample, counts = _remove_reverse(raw, train, hold)
        info.update(counts=counts, n_train_anchors=len(train), n_holdout_anchors=len(hold),
                    train_anchors=train.tolist(), holdout_anchors=hold.tolist())
        info["seconds"]["sampling"] = time.perf_counter()-t
        tic = time.perf_counter()
        stage = "labeling"
        sample, labels = _label(sample, cache, tfidf_key, e5_key)
        info["seconds"]["labeling"] = time.perf_counter()-tic
        info["labels"] = labels
        stage = "training"
        tic = time.perf_counter()
        features = _Features(work, history)
        info["seconds"]["preparation"] = time.perf_counter()-tic
        model, metrics = _train(sample, features, seed, threads)
        info["seconds"].update(metrics.pop("seconds"))
        info.update(metrics)
        warm = features.transform(raw.iloc[:min(512, len(raw))])
        _predict(model, warm, threads)
        tic = time.perf_counter()
        x = features.transform(raw)
        ftime = time.perf_counter()-tic
        tic = time.perf_counter()
        _predict(model, x, threads)
        ptime = time.perf_counter()-tic
        seconds = ftime+ptime
        estimate_pairs = int(_json(pool / "manifest.json")["stats"]["n_anchors"])*100
        info["seconds"].update(scoring_features=ftime, scoring_prediction=ptime)
        info.update(pairs_per_second=len(raw)/seconds if seconds else float("nan"),
                    estimate_pairs=estimate_pairs,
                    estimated_feature_prediction_minutes=estimate_pairs*seconds/len(raw)/60,
                    estimated_feature_minutes=estimate_pairs*ftime/len(raw)/60,
                    estimated_prediction_minutes=estimate_pairs*ptime/len(raw)/60,
                    timing_note="Экстраполяция только признаков и predict после прогрева; не включает I/O, обучение и подготовку.")
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            info["peak_rss_mib"] = peak / (1024**2 if sys.platform == "darwin" else 1024)
        except (ImportError, OSError):
            pass
    except ValueError as exc:
        if stage == "training":
            raise
        info.update(status="insufficient_data", reason=str(exc))
    info["seconds"]["total"] = time.perf_counter()-t
    _done(directory, dict(key=key, info=info))
    return info


def _run_child(action: str, cache: Path, threads: int, **kwargs: Any) -> Any:
    if type(threads) is not int or not 1 <= threads <= (2 if action == "pilot" else 4):
        raise ValueError("threads должен быть целым числом от 1 до 4 (для пилота — до 2).")
    cache = Path(cache).resolve()
    logs = _root(cache) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = str(threads)
    with tempfile.TemporaryDirectory(prefix=f"{action}-", dir=logs) as job:
        response = Path(job) / "response.json"
        fd, log_name = tempfile.mkstemp(prefix=f"{action}-", suffix=".log", dir=logs)
        os.close(fd)
        log = Path(log_name)
        payload = dict(action=action, cache=str(cache), threads=threads, response=str(response),
                       **{k: str(v.resolve()) if isinstance(v, Path) else v for k,v in kwargs.items()})
        with log.open("w", encoding="utf-8") as stream:
            try:
                with subprocess.Popen([sys.executable, "-u", "-m", "models.relevance",
                                       json.dumps(payload, ensure_ascii=False)],
                                      cwd=Path(__file__).resolve().parent.parent,
                                      env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace") as completed:
                    try:
                        for line in completed.stdout:
                            stream.write(line)
                            stream.flush()
                            if line.startswith(("score:", "База ·", "Подготовка", "Обучение")):
                                print(line.rstrip(), flush=True)
                        completed.wait()
                    except BaseException:
                        completed.terminate()
                        try:
                            completed.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            completed.kill()
                        raise
            except OSError as exc:
                raise RuntimeError(f"Не удалось запустить {action}: {exc}. Лог: {log}") from exc
        if completed.returncode or not response.exists():
            detail = ""
            if response.is_file():
                detail = _json(response).get("error", "")
            raise RuntimeError(f"Стадия {action} завершилась с ошибкой (код {completed.returncode}): "
                               f"{detail}. Лог: {log}")
        result = _json(response)["result"]
        if isinstance(result, list):
            result[1]["log_path"] = str(log)
        else:
            result["log_path"] = str(log)
        return result


def fit_relevance(work_dir: Path, cache_dir: Path, pool_dir: Path, *, tfidf_key: str,
                  e5_key: str, seed: int = 42, threads: int = 4,
                  force: bool = False) -> tuple[Path, dict]:
    """Обучает либо читает сохранённую модель по псевдометкам; возвращает путь и статистику."""
    directory, info = _run_child("fit", Path(cache_dir), threads, work=Path(work_dir),
                                 pool=Path(pool_dir), tfidf_key=tfidf_key, e5_key=e5_key,
                                 seed=seed, force=force)
    return Path(directory), info


def score_relevance(work_dir: Path, cache_dir: Path, pool_dir: Path, model_dir: Path, *,
                    threads: int = 4, force: bool = False) -> tuple[Path, dict]:
    """Один раз оценивает все базовые пары; возвращает каталог блочного прогноза и статистику."""
    directory, info = _run_child("score", Path(cache_dir), threads, work=Path(work_dir),
                                 pool=Path(pool_dir), model_dir=Path(model_dir), force=force)
    return Path(directory), info


def _main() -> None:
    import traceback
    from threadpoolctl import threadpool_limits

    payload = json.loads(sys.argv[1])
    response = Path(payload.pop("response"))
    action = payload.pop("action")
    for k in ("work", "cache", "pool", "model_dir"):
        if k in payload:
            payload[k] = Path(payload[k])
    try:
        try:
            import pyarrow as pa
            pa.set_cpu_count(payload["threads"])
            pa.set_io_thread_count(payload["threads"])
        except ImportError:
            pass
        with threadpool_limits(limits=payload["threads"]):
            result = {"fit": _fit, "score": _score, "pilot": _pilot}[action](**payload)
        _write_json(response, {"result": result})
    except Exception as exc:
        traceback.print_exc()
        _write_json(response, {"error": str(exc)})
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
