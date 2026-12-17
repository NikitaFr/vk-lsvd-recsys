"""Воспроизводимая выборка пользователей и случайное разбиение оценок Дзена."""

import csv
import gzip
import hashlib
import json
import math
import platform
import tempfile
from array import array
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_VERSION = "1.0.0"
_PARTS = ("history", "train", "validation")
_ALL = (*_PARTS, "test")
_FILES = tuple(f"{p}.parquet" for p in (*_ALL, "users", "items"))
_INPUTS = ("user_ratings.gz", "item_meta.gz")
_SCHEMA = pa.schema([("user_idx", pa.int32()), ("item_id", pa.int64()),
                     ("rating", pa.int8())])


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _weights(split):
    if not isinstance(split, dict) or set(split) != set(_PARTS):
        raise ValueError("Нужны ровно три доли history, train и validation")
    try:
        ratios = [Fraction(str(split[k])) for k in _PARTS]
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Доли должны быть конечными числами") from exc
    if min(ratios) < 0 or sum(ratios) != 1:
        raise ValueError("Доли должны быть неотрицательными и в сумме давать 1")
    denominator = math.lcm(*(r.denominator for r in ratios))
    return [int(r * denominator) for r in ratios]


@contextmanager
def _rows(path, columns):
    previous = csv.field_size_limit(2**31 - 1)
    try:
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != ["", *columns]:
                raise ValueError(f"{path.name} — неверный заголовок CSV")

            def records():
                for row in reader:
                    if len(row) != len(columns) + 1:
                        raise ValueError(f"{path.name}, строка {reader.line_num} — неверное число полей")
                    yield row[1:]
            yield records()
    except (csv.Error, UnicodeError, gzip.BadGzipFile, EOFError) as exc:
        raise ValueError(f"Не удалось прочитать {path.name}") from exc
    finally:
        csv.field_size_limit(previous)


def _id(value):
    if not value.removeprefix("-").isdecimal():
        raise ValueError(f"Некорректный идентификатор {value!r}")
    number = int(value)
    if not -(2**63) <= number < 2**63:
        raise ValueError(f"Идентификатор {number} вне диапазона int64")
    return number


def _ratings(raw, uid, field):
    # По формату ключи состоят только из цифр и возможного знака минус.
    # Список пар позволяет обнаружить повторы до преобразования в словарь.
    try:
        if not raw.lstrip().startswith("{"):
            raise ValueError
        pairs = json.loads(raw.replace("'", '"'), object_pairs_hook=list)
        result = {}
        for key, rating in pairs:
            item = _id(key)
            if item in result or type(rating) is not int or rating not in (0, 1):
                raise ValueError
            result[item] = rating
        return result
    except ValueError as exc:
        raise ValueError(f"user_ratings.gz — ошибка или повтор статьи в {field}, userId={uid}") from exc


def _scan(path):
    seen, eligible, items = set(), [], set()
    total = tests = 0
    with _rows(path, ("userId", "trainRatings", "testRatings")) as rows:
        for key, raw, holdout in rows:
            uid = _id(key)
            if uid in seen:
                raise ValueError(f"user_ratings.gz — повтор userId={uid}")
            seen.add(uid)
            ratings = _ratings(raw, uid, "trainRatings")
            if ratings:
                eligible.append(uid)
                items.update(ratings)
                total += len(ratings)
            tests += len(_ratings(holdout, uid, "testRatings"))
    return np.asarray(sorted(eligible), dtype=np.int64), dict(
        users=len(eligible), items=len(items), interactions=total, test_interactions=tests
    )


def _partition(ratings, idx, seed, weights):
    parts = {name: {} for name in _PARTS}
    for rating in (0, 1):
        ids = sorted(k for k, v in ratings.items() if v == rating)
        rng = np.random.default_rng([seed, idx, rating])
        values = rng.permutation(np.asarray(ids, dtype=np.int64))
        # Целые Python исключают переполнение при длинных десятичных долях.
        qr = [divmod(len(ids) * w, sum(weights)) for w in weights]
        sizes = [q for q, _ in qr]
        priority = sorted(range(3), key=lambda i: -qr[i][1])
        for i in priority[:len(ids) - sum(sizes)]:
            sizes[i] += 1
        for name, group in zip(_PARTS, np.split(values, np.cumsum(sizes)[:2])):
            parts[name].update(dict.fromkeys(group.tolist(), rating))
    return parts


def _metadata(path, dest):
    schema = pa.schema([("item_id", pa.int64()), ("title", pa.string()), ("content", pa.string())])
    seen = set()
    batch = []
    with pq.ParquetWriter(dest, schema) as writer, _rows(path, ("itemId", "title", "content")) as rows:
        for key, title, content in rows:
            item = _id(key)
            if item in seen:
                raise ValueError(f"item_meta.gz — повтор itemId={item}")
            seen.add(item)
            batch.append((item, title, content))
            if len(batch) >= 1024:
                writer.write_table(pa.Table.from_arrays(list(zip(*batch)), schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_arrays(list(zip(*batch)), schema=schema))
    return len(seen)


def _write_parts(path, dest, chosen, seed, weights):
    indices = {int(uid): i for i, uid in enumerate(chosen)}
    # Компактные массивы содержат только выбранные строки, без текстов.
    buffers = {p: (array("i"), array("q"), array("b")) for p in _ALL}
    items = {p: set() for p in _PARTS}
    stats = {p: dict(users=0, interactions=0, zeros=0, ones=0,
                     users_without_positives=len(chosen)) for p in _PARTS}
    positive_items = set()
    with _rows(path, ("userId", "trainRatings", "testRatings")) as rows:
        for key, raw, holdout in rows:
            uid = _id(key)
            if uid not in indices:
                continue
            idx = indices.pop(uid)
            original = _ratings(raw, uid, "trainRatings")
            test = _ratings(holdout, uid, "testRatings")
            parts = _partition(original, idx, seed, weights)
            parts["test"] = test
            restored = {}
            for name, block in parts.items():
                users, articles, labels = buffers[name]
                start = len(users)
                users.extend(array("i", [idx]) * len(block))
                articles.extend(block)
                labels.extend(block.values())
                written = dict(zip(articles[start:], labels[start:], strict=True))
                if len(written) != len(block) or restored.keys() & written.keys():
                    raise ValueError(f"Повтор пары в {name}.parquet для userId={uid}")
                if name == "test":
                    if written != test:
                        raise ValueError(f"Искажены оценки test.parquet для userId={uid}")
                    continue
                restored.update(written)
                items[name].update(written)
                positives = sum(written.values())
                s = stats[name]
                s["users"] += int(bool(block))
                s["interactions"] += len(block)
                s["ones"] += positives
                s["zeros"] += len(block) - positives
                s["users_without_positives"] -= int(positives > 0)
                if name == "history":
                    positive_items.update(k for k, v in written.items() if v)
            if restored != original or not original:
                raise ValueError(f"Не восстановлен trainRatings для userId={uid}")
    if indices:
        raise ValueError("user_ratings.gz — при втором чтении потеряны пользователи")
    for name, columns in buffers.items():
        table = pa.Table.from_arrays([np.asarray(c) for c in columns], schema=_SCHEMA)
        table = table.sort_by([("user_idx", "ascending"), ("item_id", "ascending")])
        pq.write_table(table, dest / f"{name}.parquet")
    for name in _PARTS:
        stats[name]["items"] = len(items[name])
    stats["history"]["positive_items"] = len(positive_items)
    tests = len(buffers["test"][0])
    sample = dict(users=len(chosen), items=len(set.union(*items.values())),
                  interactions=sum(s["interactions"] for s in stats.values()),
                  test_interactions=tests)
    stats["test"] = {"interactions": tests}
    return sample, stats


def _save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _cached(work, expected):
    for name in ("config.json", "manifest.json", *_FILES):
        if not (work / name).is_file():
            raise ValueError(f"Неполная выборка — отсутствует {work / name}")
    try:
        config = json.loads((work / "config.json").read_text(encoding="utf-8"))
        digest = config.pop("manifest_sha256")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Повреждён config.json") from exc
    if not isinstance(config.get("source_sha256"), dict):
        raise ValueError("Повреждены контрольные суммы в config.json")
    for name, value in expected["source_sha256"].items():
        if config.get("source_sha256", {}).get(name) != value:
            raise ValueError(f"Не совпадает SHA-256 файла {name} с config.json")
    if config != expected:
        raise ValueError("Параметры отличаются от config.json. Выберите пустой work_dir")
    if _sha(work / "manifest.json") != digest:
        raise ValueError("Не совпадает SHA-256 файла manifest.json с config.json")
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    for name in _FILES:
        if _sha(work / name) != manifest["parquet_sha256"][name]:
            raise ValueError(f"Не совпадает SHA-256 файла {name} с manifest.json")
    return manifest


def prepare_data(
    source_dir: Path,
    work_dir: Path,
    *,
    n_users: int,
    seed: int,
    split: dict[str, float],
) -> dict:
    """Собирает или проверяет выборку. Возвращает содержимое manifest.json."""
    if type(n_users) is not int or not 1 <= n_users <= 2**31:
        raise ValueError("n_users должно быть положительным целым с индексами int32")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed должен быть неотрицательным целым")
    weights = _weights(split)
    source, work = Path(source_dir), Path(work_dir)
    for name in _INPUTS:
        if not (source / name).is_file():
            raise FileNotFoundError(f"Нет исходного файла {source / name}")
    config = dict(
        algorithm_version=_VERSION, N_USERS=n_users, SEED=seed,
        SPLIT={p: float(split[p]) for p in _PARTS}, weights=weights,
        selection="Непустой trainRatings, сортировка int64, default_rng(SEED).choice без повторов",
        partition="Случайно по user_idx и оценке, default_rng([SEED, user_idx, rating])",
        rounding="Наибольшие остатки, при равенстве history, train, validation",
        source_sha256={name: _sha(source / name) for name in _INPUTS},
    )
    if work.exists() and not work.is_dir():
        raise ValueError(f"{work} должен быть каталогом")
    # В пустой папке Finder может создать собственный файл .DS_Store.
    if work.exists() and any(p.name != ".DS_Store" for p in work.iterdir()):
        return _cached(work, config)

    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        dest = Path(tmp) / "work"
        dest.mkdir()
        path = source / _INPUTS[0]
        ids, before = _scan(path)
        if n_users > len(ids):
            raise ValueError(f"Запрошено {n_users} пользователей, доступны {len(ids)}")
        chosen = np.sort(np.random.default_rng(seed).choice(ids, size=n_users, replace=False))
        pq.write_table(pa.table({"user_idx": np.arange(n_users, dtype=np.int32),
                                 "user_id": chosen}), dest / "users.parquet")
        sample, stats = _write_parts(path, dest, chosen, seed, weights)
        metadata_count = _metadata(source / _INPUTS[1], dest / "items.parquet")
        for name, digest in config["source_sha256"].items():
            if _sha(source / name) != digest:
                raise ValueError(f"Во время сборки изменился {name}")
        counts = {p: s["interactions"] for p, s in stats.items()}
        counts.update(users=n_users, items=metadata_count)
        for part, count in counts.items():
            if pq.read_metadata(dest / f"{part}.parquet").num_rows != count:
                raise ValueError(f"Неверное число строк в {part}.parquet")
        manifest = dict(
            source=before, sample=sample, splits=stats, metadata_rows=metadata_count,
            checks=dict(unique_users=True, unique_pairs=True, disjoint_pairs=True,
                        train_restored=True, test_restored=True, valid_ratings=True,
                        row_counts=True, sources_unchanged=True),
            versions=dict(python=platform.python_version(), numpy=np.__version__,
                          pyarrow=pa.__version__, algorithm=_VERSION),
            user_ids_sha256=hashlib.sha256("".join(f"{v}\n" for v in chosen).encode()).hexdigest(),
            parquet_sha256={name: _sha(dest / name) for name in _FILES},
        )
        _save(dest / "manifest.json", manifest)
        config["manifest_sha256"] = _sha(dest / "manifest.json")
        _save(dest / "config.json", config)
        if (work / ".DS_Store").exists():
            # Сохраняем файл Finder. Создание ссылки не заменяет существующие
            # данные. Оба каталога находятся на одной файловой системе.
            if any(p.name != ".DS_Store" for p in work.iterdir()):
                raise FileExistsError(f"За время сборки изменилось содержимое {work}")
            created = []
            try:
                for name in (*_FILES, "manifest.json", "config.json"):
                    target = work / name
                    target.hardlink_to(dest / name)
                    created.append(target)
            except OSError:
                for target in created:
                    if target.exists() and target.samefile(dest / target.name):
                        target.unlink()
                raise
        else:
            dest.replace(work)
    return manifest
