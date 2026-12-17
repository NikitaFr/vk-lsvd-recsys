"""Блочный пул соседей с признаками происхождения и RRF."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["build_pool", "iter_pool", "baseline_neighbors"]

_SOURCES = ("als", "lightgcn", "tfidf", "e5")
_VERSION = "candidate-pool-v1"
_E5_VARIANT = "e5_128"
_NEIGHBOR_SCHEMA = {"anchor_id": "int64", "item_id": "int64",
                    "rank": "int32", "similarity": "float32"}
_POOL_SCHEMA = {"anchor_id": "int64", "item_id": "int64"}
for _source in _SOURCES:
    _POOL_SCHEMA.update({f"rank_{_source}": "int16", f"sim_{_source}": "float32"})
_POOL_SCHEMA.update({"n_sources": "uint8", "rrf": "float64"})
_RANK_COLS = [f"rank_{s}" for s in _SOURCES]


def _positive_int(value: int, name: str, maximum: int | None = None) -> int:
    """Проверяет целочисленный параметр."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name}: требуется целое число")
    value = int(value)
    if value < 1 or (maximum is not None and value > maximum):
        raise ValueError(f"{name}: требуется {'1..' + str(maximum) if maximum else 'значение >= 1'}")
    return value


def _check_sources(tables: Mapping[str, pd.DataFrame]) -> None:
    """Проверяет состав источников независимо от порядка ключей."""
    if not isinstance(tables, Mapping) or set(tables) != set(_SOURCES):
        raise ValueError(f"Ожидаются ровно четыре источника: {_SOURCES}")


def _check_schema(frame: pd.DataFrame, schema: Mapping[str, str], name: str,
                  *, exact: bool = True, allow_nan: bool = False) -> None:
    """Проверяет схему, типы и конечность значений."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{name}: требуется DataFrame")
    if not frame.columns.is_unique:
        raise ValueError(f"{name}: повторяющиеся имена столбцов")
    if (exact and list(frame.columns) != list(schema)) or not set(schema).issubset(frame.columns):
        raise ValueError(f"{name}: ожидаются столбцы {list(schema)}")
    for col, dtype in schema.items():
        if frame[col].dtype != np.dtype(dtype):
            raise ValueError(f"{name}.{col}: ожидается {dtype}, получен {frame[col].dtype}")
        if np.dtype(dtype).kind == "f":
            values = frame[col].to_numpy(copy=False)
            invalid = np.isinf(values) if allow_nan else ~np.isfinite(values)
            if invalid.any():
                raise ValueError(f"{name}.{col}: обнаружены некорректные значения")


def _check_ranked(frame: pd.DataFrame, group: str, name: str,
                  maximum: int = 100) -> np.ndarray:
    """Проверяет ранги и пары; возвращает индекс порядка (группа, ранг)."""
    if frame.duplicated([group, "item_id"]).any():
        raise ValueError(f"{name}: дубли пар ({group}, item_id)")
    groups = frame[group].to_numpy(copy=False)
    ranks = frame["rank"].to_numpy(copy=False)
    if ((ranks < 1) | (ranks > maximum)).any():
        raise ValueError(f"{name}: rank вне диапазона 1..{maximum}")
    order = np.lexsort((ranks, groups))
    if len(order):
        gr, rr = groups[order], ranks[order]
        starts = np.empty(len(order), dtype=bool)
        starts[0] = True
        starts[1:] = gr[1:] != gr[:-1]
        if (rr[starts] != 1).any() or (np.diff(rr)[~starts[1:]] != 1).any():
            raise ValueError(f"{name}: rank должен идти с 1 без повторов и разрывов")
    return order


def _read_history(work_dir: Path) -> pd.DataFrame:
    """Читает только историю и проверяет её контракт."""
    history = pd.read_parquet(work_dir / "history.parquet")
    _check_schema(history, {"user_idx": "int32", "item_id": "int64", "rating": "int8"},
                  "history", exact=False)
    if not history["rating"].isin([0, 1]).all():
        raise ValueError("history.rating: допустимы только 0 и 1")
    return history


def _sha256(path: Path) -> str:
    """Вычисляет контрольную сумму файла потоково."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _NeighborIndex:
    """Однократный индекс по опорам без копии всех исходных таблиц."""

    def __init__(self, frame: pd.DataFrame, name: str) -> None:
        _check_schema(frame, _NEIGHBOR_SCHEMA, name)
        if (frame["anchor_id"].to_numpy() == frame["item_id"].to_numpy()).any():
            raise ValueError(f"{name}: самоссылка anchor_id == item_id")
        self.order = _check_ranked(frame, "anchor_id", name)
        self.frame = frame
        self.anchors = frame["anchor_id"].to_numpy(copy=False)[self.order]

    def fingerprint(self) -> str:
        """Хеширует содержимое в каноническом порядке независимо от индекса строк."""
        digest = hashlib.sha256()
        digest.update(str(len(self.order)).encode() + b"\0")
        for col in _NEIGHBOR_SCHEMA:
            digest.update(col.encode() + b"\0")
            values = self.frame[col].to_numpy(copy=False)
            for start in range(0, len(self.order), 262_144):
                digest.update(values[self.order[start:start + 262_144]].tobytes())
        return digest.hexdigest()

    def block(self, anchors: np.ndarray, k: int) -> pd.DataFrame:
        """Выбирает только положительные опоры текущего блока и нужную глубину."""
        left = np.searchsorted(self.anchors, anchors[0], side="left")
        right = np.searchsorted(self.anchors, anchors[-1], side="right")
        idx = self.order[left:right]
        ranks = self.frame["rank"].to_numpy(copy=False)
        keep = (ranks[idx] <= k) & np.isin(self.anchors[left:right], anchors)
        return self.frame.iloc[idx[keep]]


def _empty(schema: Mapping[str, str]) -> pd.DataFrame:
    """Создаёт пустую таблицу с точными типами."""
    return pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in schema.items()})


def _rrf(ranks: np.ndarray) -> np.ndarray:
    """Суммирует вклады в каноническом порядке рангов для точных ничьих."""
    ordered = np.sort(ranks, axis=1)
    scores = np.zeros(ordered.shape, dtype=np.float64)
    np.divide(1.0, 60.0 + ordered, out=scores, where=ordered > 0)
    return scores.sum(axis=1)


def _sort_pool(frame: pd.DataFrame) -> pd.DataFrame:
    """Восстанавливает детерминированный порядок пула."""
    return frame.sort_values(["anchor_id", "rrf", "item_id"],
                             ascending=[True, False, True], ignore_index=True)


def _merge_block(indexes: Mapping[str, _NeighborIndex], anchors: np.ndarray,
                 k: int) -> pd.DataFrame:
    """Строит объединение пар только для одного блока опор."""
    inputs = {s: indexes[s].block(anchors, k) for s in _SOURCES}
    keys = ("anchor_id", "item_id")
    pairs = pd.concat([df[list(keys)] for df in inputs.values()], ignore_index=True)
    pairs = pairs.drop_duplicates(ignore_index=True)
    if pairs.empty:
        return _empty(_POOL_SCHEMA)
    pair_index = pd.MultiIndex.from_frame(pairs)
    for s, frame in inputs.items():
        positions = pair_index.get_indexer(pd.MultiIndex.from_frame(frame[list(keys)]))
        rank = np.zeros(len(pairs), dtype=np.int16)
        sim = np.full(len(pairs), np.nan, dtype=np.float32)
        rank[positions] = frame["rank"].to_numpy(dtype=np.int16)
        sim[positions] = frame["similarity"].to_numpy(copy=False)
        pairs[f"rank_{s}"] = rank
        pairs[f"sim_{s}"] = sim
    ranks = pairs[_RANK_COLS].to_numpy(copy=False)
    pairs["n_sources"] = np.count_nonzero(ranks, axis=1).astype(np.uint8)
    pairs["rrf"] = _rrf(ranks)
    return _sort_pool(pairs)


def _manifest(pool_dir: Path) -> dict[str, Any]:
    """Проверяет манифест, полный набор блоков и согласованность диапазонов."""
    try:
        with (pool_dir / "manifest.json").open(encoding="utf-8") as stream:
            data = json.load(stream)
        if data["version"] != _VERSION or data["e5_variant"] != _E5_VARIANT:
            raise ValueError("несовместимая версия кеша")
        if data["sources"] != list(_SOURCES) or data["key"] != pool_dir.name:
            raise ValueError("некорректный ключ или источники")
        key_data = data["key_data"]
        expected_key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
        if expected_key != data["key"] or key_data["k"] != data["k"]:
            raise ValueError("несогласованный ключ кеша")
        k = _positive_int(data["k"], "k", 100)
        stats = data["stats"]
        n_anchors, n_pairs = stats["n_anchors"], stats["n_pairs"]
        if not isinstance(n_anchors, int) or n_anchors < 0 or not isinstance(n_pairs, int) or n_pairs < 0:
            raise ValueError("некорректная статистика")
        n_empty = stats["n_empty_anchors"]
        max_size = stats["max_size"]
        counts = stats["counts_by_n_sources"]
        if (not isinstance(n_empty, int) or not 0 <= n_empty <= n_anchors or
                not isinstance(max_size, int) or not 0 <= max_size <= 4 * k or
                set(counts) != {"1", "2", "3", "4"} or
                any(not isinstance(v, int) or v < 0 for v in counts.values()) or
                sum(counts.values()) != n_pairs or
                not n_anchors - n_empty <= n_pairs <= (n_anchors - n_empty) * 4 * k or
                (n_pairs > 0) != (max_size > 0)):
            raise ValueError("несогласованная статистика пула")
        if n_anchors:
            if (not np.isclose(stats["mean_size"], n_pairs / n_anchors) or
                    not 0 <= stats["p95_size"] <= max_size):
                raise ValueError("несогласованные размеры пула")
        elif stats["mean_size"] is not None or stats["p95_size"] is not None:
            raise ValueError("некорректные размеры пустого пула")
        offset = total_rows = 0
        previous = None
        names = set()
        for i, part in enumerate(data["parts"]):
            name = f"part-{i:06d}.parquet"
            if part["name"] != name or part["start"] != offset or part["stop"] <= offset:
                raise ValueError("пропущенный или повторный диапазон опор")
            first, last = part["first_anchor"], part["last_anchor"]
            if not all(isinstance(part[field], int) for field in
                       ("start", "stop", "first_anchor", "last_anchor", "n_rows", "bytes")):
                raise ValueError("некорректные поля блока")
            if first > last or (previous is not None and first <= previous):
                raise ValueError("пересекающиеся диапазоны опор")
            if not 0 <= part["n_rows"] <= (part["stop"] - offset) * 4 * k:
                raise ValueError("некорректное число строк блока")
            path = pool_dir / name
            if not path.is_file() or path.stat().st_size != part["bytes"]:
                raise ValueError(f"отсутствующий или повреждённый блок {name}")
            if not isinstance(part["sha256"], str) or len(part["sha256"]) != 64:
                raise ValueError("некорректная контрольная сумма")
            names.add(name)
            offset = part["stop"]
            total_rows += part["n_rows"]
            previous = last
        if offset != n_anchors or total_rows != n_pairs:
            raise ValueError("неполный пул по статистике манифеста")
        if names != {p.name for p in pool_dir.glob("part-*.parquet")}:
            raise ValueError("набор файлов не соответствует манифесту")
        return data
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Некорректный кеш пула {pool_dir}: {exc}") from exc


def _verify_part(pool_dir: Path, part: dict[str, Any]) -> Path:
    """Проверяет контрольную сумму блока перед чтением."""
    path = pool_dir / part["name"]
    try:
        checksum = _sha256(path)
    except OSError as exc:
        raise ValueError(f"Не удалось прочитать блок пула: {path}") from exc
    if checksum != part["sha256"]:
        raise ValueError(f"Повреждённый блок пула: {path}")
    return path


def _info(pool_dir: Path, manifest: dict[str, Any], cache_hit: bool,
          elapsed: float) -> dict[str, Any]:
    """Возвращает статистику пула и текущего вызова."""
    stats = dict(manifest["stats"])
    for field in ("mean_size", "p95_size"):
        if stats[field] is None:
            stats[field] = float("nan")
    stats["counts_by_n_sources"] = {int(k): v for k, v in stats["counts_by_n_sources"].items()}
    return {"key": manifest["key"], "cache_hit": cache_hit, "k": manifest["k"],
            **stats, "elapsed_seconds": elapsed,
            "bytes_on_disk": sum(p["bytes"] for p in manifest["parts"])
                             + (pool_dir / "manifest.json").stat().st_size,
            "e5_variant": _E5_VARIANT}


def build_pool(work_dir: str | Path, cache_dir: str | Path,
               neighbors: Mapping[str, pd.DataFrame], *, k: int = 100,
               block_size: int = 512, force: bool = False) -> tuple[Path, dict[str, Any]]:
    """Создаёт/переиспользует пул; читает только history и явные NEIGHBORS."""
    started = perf_counter()
    k = _positive_int(k, "k", 100)
    block_size = _positive_int(block_size, "block_size")
    _check_sources(neighbors)
    history = _read_history(Path(work_dir))
    anchors = np.unique(history.loc[history["rating"] == 1, "item_id"].to_numpy())
    del history
    indexes = {s: _NeighborIndex(neighbors[s], f"neighbors[{s}]") for s in _SOURCES}
    key_data = {"version": _VERSION, "k": k, "e5_variant": _E5_VARIANT,
                "neighbors": {s: indexes[s].fingerprint() for s in _SOURCES},
                "anchors": hashlib.sha256(anchors.tobytes()).hexdigest()}
    key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
    root = Path(cache_dir) / "candidate_pool"
    pool_dir = root / key
    if not force and pool_dir.is_dir():
        try:
            data = _manifest(pool_dir)
            if data["key_data"] != key_data or data["stats"]["n_anchors"] != len(anchors):
                raise ValueError("несовпадение входных данных")
            for part in data["parts"]:
                if (part["first_anchor"] != int(anchors[part["start"]]) or
                        part["last_anchor"] != int(anchors[part["stop"] - 1])):
                    raise ValueError("несоответствие диапазонов входным опорам")
                _verify_part(pool_dir, part)
            return pool_dir, _info(pool_dir, data, True, perf_counter() - started)
        except (OSError, ValueError, IndexError, KeyError, TypeError):
            pass  # Битый/незавершённый кеш пересобирается только для этого ключа.
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=root))
    try:
        parts = []
        sizes = np.zeros(len(anchors), dtype=np.int32)
        source_counts = np.zeros(5, dtype=np.int64)
        for start in range(0, len(anchors), block_size):
            stop = min(start + block_size, len(anchors))
            anchor_block = anchors[start:stop]
            frame = _merge_block(indexes, anchor_block, k)
            positions = np.searchsorted(anchor_block, frame["anchor_id"].to_numpy())
            sizes[start:stop] = np.bincount(positions, minlength=len(anchor_block))
            source_counts += np.bincount(frame["n_sources"].to_numpy(), minlength=5)
            name = f"part-{len(parts):06d}.parquet"
            path = staging / name
            tmp = path.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False, engine="pyarrow")
            os.replace(tmp, path)
            parts.append({"name": name, "start": start, "stop": stop,
                          "first_anchor": int(anchor_block[0]), "last_anchor": int(anchor_block[-1]),
                          "n_rows": len(frame), "bytes": path.stat().st_size, "sha256": _sha256(path)})
            if len(parts) % 10 == 0 or stop == len(anchors):
                print(f"Пул · обработано опор {stop:,} из {len(anchors):,}", flush=True)
            del frame
        stats = {"n_anchors": len(anchors), "n_empty_anchors": int((sizes == 0).sum()),
                 "n_pairs": int(sizes.sum()), "mean_size": float(sizes.mean()) if len(sizes) else None,
                 "p95_size": float(np.percentile(sizes, 95)) if len(sizes) else None,
                 "max_size": int(sizes.max()) if len(sizes) else 0,
                 "counts_by_n_sources": {str(i): int(source_counts[i]) for i in range(1, 5)}}
        data = {"version": _VERSION, "key": key, "key_data": key_data, "k": k,
                "sources": list(_SOURCES), "e5_variant": _E5_VARIANT, "parts": parts, "stats": stats}
        tmp_manifest = staging / "manifest.tmp"
        tmp_manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp_manifest, staging / "manifest.json")
        if pool_dir.is_dir():
            shutil.rmtree(pool_dir)
        elif pool_dir.exists():
            pool_dir.unlink()
        os.replace(staging, pool_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return pool_dir, _info(pool_dir, data, False, perf_counter() - started)


def iter_pool(pool_dir: str | Path, *, k: int = 100) -> Iterator[pd.DataFrame]:
    """Читает блоки целых опор, при необходимости уменьшая глубину и меняя RRF."""
    pool_dir = Path(pool_dir)
    data = _manifest(pool_dir)
    k = _positive_int(k, "k", data["k"])
    for part in data["parts"]:
        frame = pd.read_parquet(_verify_part(pool_dir, part), engine="pyarrow")
        _check_schema(frame, _POOL_SCHEMA, part["name"], allow_nan=True)
        if len(frame) != part["n_rows"] or (len(frame) and (
                frame["anchor_id"].min() < part["first_anchor"] or
                frame["anchor_id"].max() > part["last_anchor"])):
            raise ValueError(f"Несогласованный блок {part['name']}")
        if k < data["k"]:
            for s in _SOURCES:
                drop = frame[f"rank_{s}"] > k
                frame.loc[drop, f"rank_{s}"] = 0
                frame.loc[drop, f"sim_{s}"] = np.nan
            ranks = frame[_RANK_COLS].to_numpy(copy=False)
            counts = np.count_nonzero(ranks, axis=1).astype(np.uint8)
            frame["n_sources"] = counts
            frame["rrf"] = _rrf(ranks)
            frame = _sort_pool(frame.loc[counts > 0])
        yield frame
        del frame


def baseline_neighbors(pool_dir: str | Path, *, k: int = 100,
                       limit: int = 100) -> pd.DataFrame:
    """Отбирает первые limit соседей; сохраняет счётчики для evaluate_pool в attrs."""
    limit = _positive_int(limit, "limit")
    pool_dir = Path(pool_dir)
    n_anchors = _manifest(pool_dir)["stats"]["n_anchors"]
    parts = []
    n_before = 0
    for block in iter_pool(pool_dir, k=k):
        n_before += len(block)
        ranks = block.groupby("anchor_id", sort=False).cumcount() + 1
        keep = ranks <= limit
        out = block.loc[keep, ["anchor_id", "item_id"]].copy()
        out["rank"] = ranks.loc[keep].to_numpy(dtype=np.int32)
        out["similarity"] = block.loc[keep, "rrf"].to_numpy(dtype=np.float32)
        if len(out):
            parts.append(out)
        del block, out, ranks, keep
    result = pd.concat(parts, ignore_index=True) if parts else _empty(_NEIGHBOR_SCHEMA)
    result.attrs.update(n_pairs_before_limit=n_before, n_anchors=n_anchors)
    return result
