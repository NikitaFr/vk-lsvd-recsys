"""LightGCN на CPU. Обучение и импорт PyTorch изолированы от Jupyter."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from importlib import metadata
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import numpy as np
import pandas as pd


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _key(value: Any) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _save(path: Path, data: bytes) -> None:
    """Заменяет файл одним действием вместе с контрольной суммой."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(hashlib.sha256(data).digest())
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read(path: Path) -> bytes:
    with path.open("rb") as f:
        digest, data = f.read(32), f.read()
    if hashlib.sha256(data).digest() != digest:
        raise ValueError(f"Нарушена контрольная сумма {path}")
    return data


def _integer(x: int, name: str, low: int = 1) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < low:
        raise ValueError(f"{name} должен быть целым числом ≥ {low}")
    return int(x)


def _config(work: Path, params: dict) -> dict:
    return dict(
        algorithm="lightgcn-1",
        params=params,
        data={name: _hash(work / f"{name}.parquet") for name in ("history", "users")},
        versions={
            name: metadata.version(name)
            for name in ("torch", "numpy", "pandas", "pyarrow")
        },
    )


def _graph(work: Path) -> tuple:
    """Строит разреженный граф и индекс для выборки из дополнения позитивов."""
    import torch

    users = pd.read_parquet(work / "users.parquet", engine="pyarrow")
    hist = pd.read_parquet(work / "history.parquet", engine="pyarrow")
    for frame, schema in [
        (users, {"user_idx": "int32", "user_id": "int64"}),
        (hist, {"user_idx": "int32", "item_id": "int64", "rating": "int8"}),
    ]:
        for col, dtype in schema.items():
            if col not in frame or frame[col].isna().any() or frame[col].dtype != dtype:
                raise ValueError(f"Ожидается {col} типа {dtype} без пропусков")
    n = len(users)
    if users.user_id.duplicated().any() or not np.array_equal(
        np.sort(users.user_idx), np.arange(n)
    ):
        raise ValueError("Некорректная таблица пользователей")
    if not hist.rating.isin([0, 1]).all() or not hist.user_idx.between(0, n - 1).all():
        raise ValueError("Недопустимый rating или user_idx")
    if hist.duplicated(["user_idx", "item_id"]).any():
        raise ValueError("Повтор пары пользователь–статья")
    pos = hist[hist.rating == 1].sort_values(["user_idx", "item_id"])
    if pos.empty:
        raise ValueError("Пустой граф положительных взаимодействий")
    u = pos.user_idx.to_numpy(dtype=np.int64)
    ids, i = np.unique(pos.item_id.to_numpy(), return_inverse=True)
    m = len(ids)
    degree = np.bincount(u, minlength=n)
    valid = degree[u] < m
    if not valid.any():
        raise ValueError("Нет допустимых троек для BPR")
    src, dst = np.r_[u, n + i], np.r_[n + i, u]
    deg = np.bincount(src, minlength=n + m)
    inv = np.zeros(len(deg))
    inv[deg > 0] = 1 / np.sqrt(deg[deg > 0])
    weights = (inv[src] * inv[dst]).astype(np.float32)
    s = torch.sparse_coo_tensor(
        torch.from_numpy(np.stack([src, dst])),
        torch.from_numpy(weights),
        (n + m, n + m),
        check_invariants=True,
    ).coalesce()
    stats = dict(
        n_users=n,
        n_items=m,
        n_edges=len(u),
        n_isolated_users=int((degree == 0).sum()),
        n_skipped_pairs=int((~valid).sum()),
        n_triples=int(valid.sum()),
    )
    # В плоской нумерации пар вычитаем число предшествующих позитивов.
    # Так один searchsorted восстанавливает исходные номера для всей выборки.
    gaps = u * m + i - np.arange(len(u))
    available = m - degree
    starts = np.cumsum(available) - available
    return ids, s, stats, (u[valid], i[valid] + n, gaps, available, starts, m)


def _sample(index: tuple, rng: np.random.Generator) -> np.ndarray:
    """Равномерно выбирает ранг негатива без повторных попыток."""
    users, items, gaps, available, starts, m = index
    order = rng.permutation(len(users))
    u = users[order]
    ranks = starts[u] + rng.integers(available[u])
    j = (ranks + np.searchsorted(gaps, ranks, side="right")) % m
    return np.stack([u, items[order], j + len(available)])


def _embed(s: Any, e0: Any, layers: int) -> Any:
    """Усредняет начальные векторы и результаты всех слоёв."""
    import torch

    total = current = e0
    for _ in range(layers):
        current = torch.sparse.mm(s, current)
        total = total + current
    return total / (layers + 1)


def _step(s: Any, e0: Any, opt: Any, batch: Any, layers: int, reg: float) -> np.ndarray:
    """Выполняет один шаг Adam с новым проходом по графу."""
    import torch

    u, i, j = batch
    opt.zero_grad(set_to_none=True)
    e = _embed(s, e0, layers)
    margin = (e[u] * (e[i] - e[j])).sum(dim=1)
    bpr = torch.nn.functional.softplus(-margin).mean()
    penalty = sum(e0[x].square().sum() for x in (u, i, j)) / (2 * len(u))
    loss = bpr + reg * penalty
    if not torch.isfinite(loss):
        raise FloatingPointError("Неконечный loss")
    loss.backward()
    if not torch.isfinite(e0.grad).all():
        raise FloatingPointError("Неконечный градиент")
    opt.step()
    return np.array([loss.item(), bpr.item(), penalty.item()])


def _export(
    folder: Path, config: dict, info: dict, ids: np.ndarray, vectors: np.ndarray
) -> None:
    if not np.isfinite(vectors).all():
        raise FloatingPointError("Неконечные векторы статей")
    buf = io.BytesIO()
    np.savez(
        buf, allow_pickle=False, ids=ids, vectors=vectors, meta=_json([config, info])
    )
    _save(folder / f"epoch_{info['epoch']}.bin", buf.getvalue())


def load_lightgcn(cache_dir: Path, *, run_key: str, epoch: int) -> tuple:
    """Проверяет экспорт и возвращает ID, векторы статей и статистику эпохи."""
    epoch = _integer(epoch, "epoch")
    if not isinstance(run_key, str) or not re.fullmatch("[a-f0-9]{64}", run_key):
        raise ValueError("Некорректный ключ запуска")
    path = Path(cache_dir) / "lightgcn" / run_key / f"epoch_{epoch}.bin"
    with np.load(io.BytesIO(_read(path)), allow_pickle=False) as data:
        config, info = json.loads(data["meta"].item())
        ids, vectors = data["ids"], data["vectors"]
    if (
        _key(config) != run_key
        or info["run_key"] != run_key
        or info["epoch"] != epoch
        or any(info[k] != v for k, v in config["params"].items())
        or ids.dtype != np.int64
        or ids.shape != (info["n_items"],)
        or not ids.size
        or (ids[1:] <= ids[:-1]).any()
        or vectors.dtype != np.float32
        or vectors.shape != (len(ids), info["factors"])
        or not np.isfinite(vectors).all()
    ):
        raise ValueError(f"Некорректный экспорт {path}")
    return np.ascontiguousarray(ids), np.ascontiguousarray(vectors), info


def _worker(request: dict) -> None:
    """Продолжает основной запуск и отдельно воспроизводит пропущенные ранние точки."""
    import torch

    work, cache = Path(request["work"]), Path(request["cache"])
    config = request["config"]
    p = config["params"]
    key = _key(config)
    folder = cache / "lightgcn" / key
    state_path = folder / "latest.bin"
    wanted = set(request["epochs"])
    torch.set_num_threads(p["num_threads"])
    torch.manual_seed(p["seed"])
    if _config(work, p) != config:
        raise ValueError("Данные или версии библиотек изменились")
    ids, s, stats, index = _graph(work)
    n = stats["n_users"]
    shape = (n + len(ids), p["factors"])

    def fresh() -> tuple:
        torch.manual_seed(p["seed"])
        e0 = torch.nn.Parameter(torch.empty(shape, dtype=torch.float32).normal_(0, 0.1))
        return e0, torch.optim.Adam([e0], lr=p["lr"]), []

    e0, opt, history = fresh()
    if state_path.exists():
        try:
            state = torch.load(
                io.BytesIO(_read(state_path)), map_location="cpu", weights_only=True
            )
            x = state["e0"]
            rows = state["history"]
            if (
                state["config"] != config
                or state["epoch"] != len(rows)
                or not rows
                or x.shape != shape
                or x.dtype != torch.float32
                or not torch.isfinite(x).all()
                or any(
                    r["epoch"] != k or r["run_key"] != key
                    for k, r in enumerate(rows, 1)
                )
            ):
                raise ValueError("Неверные метаданные состояния")
            with torch.no_grad():
                e0.copy_(x)
            opt.load_state_dict(state["adam"])
            for name in ("exp_avg", "exp_avg_sq"):
                moment = opt.state[e0][name]
                if moment.shape != shape or not torch.isfinite(moment).all():
                    raise ValueError("Некорректное состояние Adam")
            history = rows
            del state, x, moment
        except Exception as exc:
            print(f"Повреждено состояние, пересчёт с нуля: {exc}", flush=True)
            e0, opt, history = fresh()

    def export(epoch: int) -> None:
        with torch.no_grad():
            vectors = _embed(s, e0, p["layers"])[n:].numpy()
            _export(folder, config, history[-1], ids, vectors)

    def train(end: int, persist: bool) -> None:
        for epoch in range(len(history) + 1, end + 1):
            start = perf_counter()
            rng = np.random.default_rng([p["seed"], epoch])
            triples = torch.from_numpy(_sample(index, rng))
            sums = np.zeros(3)
            for batch in triples.split(p["batch_size"], dim=1):
                sums += batch.size(1) * _step(s, e0, opt, batch, p["layers"], p["reg"])
            loss, bpr, penalty = (sums / stats["n_triples"]).tolist()
            if not torch.isfinite(e0).all():
                raise FloatingPointError("Неконечные параметры после обновления Adam")
            seconds = perf_counter() - start
            elapsed = seconds + (history[-1]["fit_seconds"] if history else 0.0)
            history.append(
                dict(
                    **p,
                    **stats,
                    run_key=key,
                    epoch=epoch,
                    loss=loss,
                    bpr=bpr,
                    penalty=penalty,
                    epoch_seconds=seconds,
                    fit_seconds=elapsed,
                    cache_hit=False,
                )
            )
            print(f"Эпоха {epoch}: loss={loss:.7f}, {seconds:.3f} с", flush=True)
            if persist:
                buf = io.BytesIO()
                torch.save(
                    dict(
                        config=config,
                        epoch=epoch,
                        e0=e0.detach(),
                        adam=opt.state_dict(),
                        history=history,
                    ),
                    buf,
                )
                _save(state_path, buf.getvalue())
                del buf
            if epoch in wanted:
                export(epoch)

    last = len(history)
    early = [k for k in wanted if k < last]
    if last in wanted:
        export(last)
    train(max(wanted), True)
    if early:
        print("Воспроизведение ранних эпох без замены последнего состояния", flush=True)
        e0, opt, history = fresh()
        train(max(early), False)


def _launch(request: dict) -> None:
    """Передаёт общий поток вывода в журнал и в ноутбук."""
    config = request["config"]
    log = Path(request["cache"]) / "logs" / f"lightgcn_{_key(config)}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = str(config["params"]["num_threads"])
    cmd = [
        sys.executable,
        "-X",
        "faulthandler",
        "-u",
        "-m",
        "models.lightgcn",
        _json(request),
    ]
    tail = deque(maxlen=15)
    with log.open("a", encoding="utf-8") as stream:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            raise RuntimeError(f"Запуск LightGCN: {exc}, журнал {log}") from exc
        try:
            for line in proc.stdout:
                tail.append(line)
                print(line, end="", file=stream, flush=True)
                print(line, end="", flush=True)
            code = proc.wait()
        except BaseException:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
        finally:
            proc.stdout.close()
    if code:
        reason = f"сигнал {-code}" if code < 0 else f"код выхода {code}"
        raise RuntimeError(
            f"Обучение LightGCN: {reason}, журнал {log}\n{''.join(tail)}"
        )


def fit_lightgcn(
    work_dir: Path,
    cache_dir: Path,
    *,
    factors: int = 32,
    layers: int = 2,
    lr: float = 0.005,
    reg: float = 1e-4,
    checkpoints: Iterable[int] = (10, 20, 40),
    batch_size: int = 4096,
    seed: int = 42,
    num_threads: int = 1,
    force: bool = False,
) -> dict[int, dict]:
    """Возвращает статистику запрошенных эпох, обучая модель только при необходимости."""
    work, cache = Path(work_dir).resolve(), Path(cache_dir).resolve()
    params = {
        k: _integer(v, k)
        for k, v in dict(
            factors=factors,
            layers=layers,
            batch_size=batch_size,
            num_threads=num_threads,
        ).items()
    }
    params["seed"] = _integer(seed, "seed", 0)
    if params["seed"] >= 2**64 or not isinstance(force, bool):
        raise ValueError("Неверный seed или force")
    for k, v in dict(lr=lr, reg=reg).items():
        if (
            isinstance(v, bool)
            or not isinstance(v, (float, int, np.floating, np.integer))
            or not math.isfinite(v)
            or v < 0
            or (k == "lr" and v == 0)
        ):
            raise ValueError(f"Некорректный {k}")
        params[k] = float(v)
    epochs = [_integer(e, "epoch") for e in checkpoints]
    if not epochs or len(set(epochs)) != len(epochs):
        raise ValueError("Нужны уникальные положительные эпохи")
    config = _config(work, params)
    key = _key(config)
    folder = cache / "lightgcn" / key
    if force and folder.exists():
        shutil.rmtree(folder)
    result = {}
    missing = []
    for epoch in epochs:
        try:
            info = load_lightgcn(cache, run_key=key, epoch=epoch)[2]
            result[epoch] = dict(info, cache_hit=True)
        except FileNotFoundError:
            missing.append(epoch)
        except Exception as exc:
            print(f"Повреждён экспорт эпохи {epoch}, пересчёт: {exc}", flush=True)
            missing.append(epoch)
    if missing:
        _launch(dict(work=str(work), cache=str(cache), config=config, epochs=missing))
        for epoch in missing:
            result[epoch] = load_lightgcn(cache, run_key=key, epoch=epoch)[2]
    return {k: result[k] for k in epochs}


if __name__ == "__main__":
    _worker(json.loads(sys.argv[1]))
