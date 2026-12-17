"""Последовательная сетка LightGCN, оценка на validation и объединение с ALS."""

from __future__ import annotations

import json
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import lightgcn as model

_SEARCH = dict(source="lightgcn", k=100, graph_m=32, ef_construction=160, ef_search=200)
_ANN = ("build_seconds", "ann_overlap_at_k", "n_pairs", "mean_neighbors")
_TYPES = dict(
    user_idx="int32", item_id="int64", rank="int32", score="float64", n_anchors="int32"
)


def evaluate_point(
    work_dir: Path,
    cache_dir: Path,
    *,
    run_key: str,
    epoch: int,
    seed: int = 42,
    force: bool = False,
) -> tuple:
    """Восстанавливает одну выдачу без обучения и оценивает её штатным протоколом."""
    from .lightgcn import load_lightgcn
    from .i2i import build_i2i, make_candidates, evaluate_candidates

    work_dir, cache_dir = Path(work_dir), Path(cache_dir)
    ids, vectors, info = load_lightgcn(cache_dir, run_key=run_key, epoch=epoch)
    params = {name: info[name] for name in (
        "factors", "layers", "batch_size", "num_threads", "seed", "lr", "reg"
    )}
    if model._key(model._config(work_dir, params)) != run_key:
        raise ValueError("Экспорт относится к другой выборке или версии среды. Повторите run_grid.")
    neighbors, ann_info = build_i2i(
        ids, vectors, cache_dir, **_SEARCH, seed=seed, force=force
    )
    history = pd.read_parquet(work_dir / "history.parquet", engine="pyarrow")
    candidates = make_candidates(history, neighbors, m=100)
    summary, per_user = evaluate_candidates(work_dir, candidates, m=100)
    return neighbors, candidates, summary, per_user, ann_info


def winner(results: pd.DataFrame) -> dict:
    """Выбирает наибольший Recall@100, при равенстве — меньший trial."""
    if results.empty or not {"trial", "recall_at_m"}.issubset(results):
        raise ValueError("Нужна непустая таблица с trial и recall_at_m")
    metric = results["recall_at_m"]
    if (
        metric.dtype.kind not in "iuf"
        or not np.isfinite(metric.to_numpy(dtype=float, na_value=np.nan)).all()
    ):
        raise ValueError("Recall должен состоять из конечных чисел")
    return (
        results.sort_values(["recall_at_m", "trial"], ascending=[False, True])
        .head(1)
        .to_dict("records")[0]
    )


def _faiss_version() -> dict:
    """Читает версии установленных дистрибутивов без импорта FAISS."""
    versions = {}
    for package in ("faiss-cpu", "faiss", "faiss-gpu"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _metrics(work: Path, cache: Path, info: dict, force: bool) -> dict:
    """Оставляет в памяти только скалярные результаты одной оценки."""
    tables = evaluate_point(
        work,
        cache,
        run_key=info["run_key"],
        epoch=info["epoch"],
        seed=info["seed"],
        force=force,
    )
    summary, ann = tables[2], tables[4]
    values = {**summary, **{k: ann[k] for k in _ANN}}
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in values.items()}


def run_grid(
    work_dir: Path,
    cache_dir: Path,
    *,
    stage: str = "all",
    seed: int = 42,
    num_threads: int = 1,
    force: bool = False,
) -> pd.DataFrame:
    """Выполняет 7 (first), 11 (all) 17 (extended) или 20 (final) оценок. fit_seconds накоплено с начала обучения.

    elapsed_seconds — время текущего вызова для строки. Общие затраты запуска
    группы включены только в её первую строку. cache_hit означает повторное
    использование готовой оценки и экспорта.
    """
    if stage not in ("first", "all", "extended", "final"):
        raise ValueError("stage должен быть first, all, extended или final")
    seed = model._integer(seed, "seed", 0)
    num_threads = model._integer(num_threads, "num_threads")
    work, cache = Path(work_dir), Path(cache_dir)
    protocol = dict(
        version=1,
        grid=1,
        validation=model._hash(work / "validation.parquet"),
        search=_SEARCH,
        m=100,
        faiss=_faiss_version(),
    )
    rows = []

    def group(
        first: int,
        d: int,
        layers: int,
        lr: float = 0.005,
        reg: float = 0.0001,
        epochs: tuple[int, ...] = (20,),
        trial_ids: tuple[int, ...] | None = None,
    ) -> None:
        start = perf_counter()
        params = dict(
            factors=d,
            layers=layers,
            lr=lr,
            reg=reg,
            seed=seed,
            num_threads=num_threads,
            batch_size=4096,
        )
        print(f"LightGCN №{first} · d={d}, L={layers}, lr={lr:g}, λ={reg:g}, эпохи {epochs}", flush=True)
        infos = model.fit_lightgcn(work, cache, **params, checkpoints=epochs, force=force)
        for trial, epoch in zip(trial_ids or tuple(range(first, first + len(epochs))), epochs, strict=True):
            info = infos[epoch]
            identity = dict(
                protocol=protocol,
                export_hash=model._hash(cache / "lightgcn" / info["run_key"] / f"epoch_{epoch}.bin"),
                run_key=info["run_key"],
                epoch=epoch,
                trial=trial,
                params=params,
            )
            path = cache / "lightgcn" / "results" / (model._key(identity) + ".bin")
            row = None
            if info["cache_hit"] and not force and path.exists():
                try:
                    saved = json.loads(model._read(path))
                    if saved["identity"] == identity:
                        row = saved["row"]
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(
                        f"Повреждён результат {trial}, повторная оценка: {exc}",
                        flush=True,
                    )
            if row is None:
                row = dict(
                    trial=trial,
                    **{
                        k: params[k] for k in ("factors", "layers", "lr", "reg", "seed")
                    },
                    epoch=epoch,
                    run_key=info["run_key"],
                    cache_hit=False,
                    loss=info["loss"],
                    fit_seconds=info["fit_seconds"],
                )
                row.update(_metrics(work, cache, info, force))
                row["elapsed_seconds"] = perf_counter() - start
                model._save(
                    path, model._json(dict(identity=identity, row=row)).encode()
                )
            else:
                row.update(
                    cache_hit=True,
                    elapsed_seconds=perf_counter() - start,
                    fit_seconds=info["fit_seconds"],
                    loss=info["loss"],
                )
            print(f"№{trial} · Recall@100 = {row['recall_at_m']:.3%}"
                  + (" · кеш" if row["cache_hit"] else ""), flush=True)
            rows.append(row)
            start = perf_counter()

    group(1, 32, 2, epochs=(10, 20, 40))
    for trial, (d, layers) in enumerate([(16, 2), (64, 2), (32, 1), (32, 3)], 4):
        group(trial, d, layers)
    if stage in ("all", "extended", "final"):
        first = pd.DataFrame(rows)
        best = winner(first[first.trial.isin([2, 4, 5, 6, 7])])
        settings = [(0.001, 0.0001), (0.01, 0.0001), (0.005, 0.00001), (0.005, 0.001)]
        for trial, (lr, reg) in enumerate(settings, 8):
            # У точки №11 сохраняем прежний ключ. При наличии latest.bin
            # вычисляются только следующие 20 эпох того же запуска.
            epochs = (20, 30, 40) if stage in ("extended", "final") and trial == 11 else (20,)
            group(trial, best["factors"], best["layers"], lr, reg, epochs)
        if stage in ("extended", "final"):
            d, layers = best["factors"], best["layers"]
            for trial, width in enumerate((96, 128), start=14):
                if stage == "final" and trial == 15:
                    group(trial, width, layers, reg=0.001,
                          epochs=(20, 30, 40), trial_ids=(15, 18, 19))
                else:
                    group(trial, width, layers, reg=0.001)
            for trial, strength in enumerate((0.003, 0.01), start=16):
                group(trial, d, layers, reg=strength)
            if stage == "final":
                group(20, 128, layers, reg=0.003, epochs=(40,))
    return pd.DataFrame(rows).sort_values("trial", ignore_index=True)


def fuse_candidates(
    als_candidates: pd.DataFrame, lightgcn_candidates: pd.DataFrame, *, m: int = 100
) -> pd.DataFrame:
    """Объединяет два списка через RRF с константой 60.

    Максимум n_anchors даёт лишь нижнюю оценку числа уникальных опор,
    так как пересечение опор неизвестно. На порядок он не влияет.
    """
    m = model._integer(m, "m")
    keys = ["user_idx", "item_id"]
    parts = []
    for frame in (als_candidates, lightgcn_candidates):
        if frame.empty:
            continue
        if (frame[keys + ["rank", "n_anchors"]].isna().any().any()
                or (frame["n_anchors"] < 1).any()
                or not frame["rank"].between(1, 100).all()
                or frame.duplicated(["user_idx", "rank"]).any()):
            raise ValueError("Некорректные ранги или опоры в списке источника")
        if frame.duplicated(keys).any():
            raise ValueError("Дубли пары пользователь–статья внутри источника")
        part = frame[keys + ["n_anchors"]].copy()
        part["score"] = 1.0 / (60.0 + frame["rank"].astype("float64"))
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=list(_TYPES)).astype(_TYPES)
    merged = (
        pd.concat(parts, ignore_index=True)
        .groupby(keys, as_index=False, sort=False)
        .agg(score=("score", "sum"), n_anchors=("n_anchors", "max"))
        .sort_values(["user_idx", "score", "item_id"], ascending=[True, False, True])
    )
    merged["rank"] = merged.groupby("user_idx", sort=False).cumcount() + 1
    return (
        merged.loc[merged["rank"] <= m, list(_TYPES)]
        .astype(_TYPES)
        .reset_index(drop=True)
    )


def validation_table(results: pd.DataFrame) -> pd.DataFrame:
    """Форматирует копию таблицы, сохраняя точные значения для выбора модели."""
    cols = {"trial": "№", "factors": "d", "layers": "L", "lr": "lr", "reg": "λ",
            "epoch": "Эпоха", "recall_at_m": "Recall@100", "n_hits": "Попадания",
            "ann_overlap_at_k": "ANN", "fit_seconds": "Обучение, с", "cache_hit": "Кеш"}
    out = results[list(cols)].copy()
    for col, fmt in [("reg", "{:g}"), ("lr", "{:g}"), ("recall_at_m", "{:.3%}"),
                     ("ann_overlap_at_k", "{:.3%}"), ("fit_seconds", "{:.1f}")]:
        out[col] = out[col].map(fmt.format)
    out["cache_hit"] = out.cache_hit.map({True: "да", False: "нет"})
    return out.rename(columns=cols).set_index("№")


def plot_grid(results: pd.DataFrame):
    """По три оценки при изменении одного параметра, общая шкала Recall."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    data = results.set_index("trial")
    arch = winner(results[results.trial.isin([2, 4, 5, 6, 7])])["trial"]
    groups = [
        ("epoch", "Эпохи", [1, 2, 3]), ("factors", "Размерность", [4, 2, 5]),
        ("layers", "Слои", [6, 2, 7]), ("lr", "Шаг Adam", [8, arch, 9]),
        ("reg", "Регуляризация", [10, arch, 11]),
    ]
    fig = Figure(figsize=(12, 5.2), layout="constrained")
    axes = fig.subplots(2, 3, sharey=True).ravel()
    for ax, (field, title, indices) in zip(axes, groups):
        rows = data.loc[indices]
        vals = rows.recall_at_m.to_numpy()
        ax.plot(range(3), vals, color="#236292", marker="o", lw=2)
        for x, y in enumerate(vals):
            ax.annotate(f"{y:.2%}", (x, y), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9)
        ax.set_xticks(range(3), [f"{v:g}" for v in rows[field]])
        ax.set_xlim(-0.43, 2.43)
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.spines[["right", "top"]].set_visible(False)
    low, high = results.recall_at_m.agg(["min", "max"])
    pad = max(high-low, 0.001)
    axes[0].set_ylim(low-0.12*pad, high+0.30*pad)
    axes[-1].axis("off")
    row = data.loc[arch]
    axes[-1].text(0.05, 0.6, f"Recall@100 на validation\n\nДля lr и λ взята точка №{arch}\n"
                  f"d = {int(row.factors)}, L = {int(row.layers)}, 20 эпох",
                  transform=axes[-1].transAxes, va="center", color="#23405a")
    return fig


def plot_refinement(results: pd.DataFrame):
    """Изменение полноты при варьировании одного параметра относительно №11."""
    from matplotlib.figure import Figure

    rows = results.set_index("trial")
    ref = rows.at[11, "recall_at_m"]
    fig = Figure(figsize=(11, 3.5), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    groups = [("epoch", "Эпохи", [11, 12, 13]),
              ("factors", "Размерность", [11, 14, 15]),
              ("reg", "Регуляризация", [11, 16, 17])]
    for ax, (field, title, indices) in zip(axes, groups):
        part = rows.loc[indices]
        delta = 100 * (part.recall_at_m - ref)
        ax.axhline(0, color="#8896a0", linewidth=0.9)
        ax.bar(range(3), delta, width=0.52,
               color=["#147B70" if val >= 0 else "#C66743" for val in delta])
        ax.scatter([0], [0], color="#23405a", zorder=3)
        for x, val in enumerate(delta):
            ax.annotate("№11" if x == 0 else f"{val:+.3f}", (x, val),
                        xytext=(0, 5 if val >= 0 else -5), textcoords="offset points",
                        ha="center", va="bottom" if val >= 0 else "top", fontsize=9)
        ax.set_xticks(range(3), [f"{v:g}" for v in part[field]])
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    delta = 100 * (rows.loc[11:17, "recall_at_m"] - ref)
    pad = max(0.01, 0.22 * (delta.max() - delta.min()))
    axes[0].set_ylim(delta.min()-pad, delta.max()+pad)
    axes[0].set_ylabel("Δ Recall@100 к №11, п. п.")
    return fig
