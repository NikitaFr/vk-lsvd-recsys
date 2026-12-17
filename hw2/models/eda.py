"""Таблицы и графики для анализа выборки без обращения к тестовым оценкам."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def _share(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def compute_eda(work_dir: Path) -> dict[str, pd.DataFrame]:
    """Читает готовые данные, возвращает таблицы, не строит графики."""
    work = Path(work_dir)

    def read(name, columns=None):
        path = work / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Нет файла {path}")
        return pd.read_parquet(path, engine="pyarrow", columns=columns)

    users = read("users", ["user_idx"])
    metadata = read("items", ["item_id"])
    history = read("history")
    grouped = history.groupby("user_idx")["rating"]
    histories = (grouped.agg(length="size", positives="sum")
                 .reindex(users["user_idx"], fill_value=0).reset_index())
    measures = histories[["length", "positives"]]
    summary = measures.agg(["min", "median", "mean", "max"]).T
    summary["p90"] = measures.quantile(.90)
    summary["p99"] = measures.quantile(.99)
    summary = summary[["min", "median", "mean", "p90", "p99", "max"]]
    popularity = (history.groupby("item_id", as_index=False)
                  .agg(interactions=("rating", "size"), positives=("rating", "sum")))
    n = len(popularity)
    pairs = len(history.drop_duplicates(["user_idx", "item_id"]))
    top = popularity["interactions"].nlargest((n + 99) // 100).sum()
    catalog = dict(
        users=len(users), items=n, positive_items=int((popularity.positives > 0).sum()),
        sparsity=1 - _share(pairs, len(users) * n),
        metadata_coverage=_share(popularity.item_id.isin(metadata.item_id).sum(), n),
        top1pct_share=_share(top, len(history)),
    )
    counts = {"trainRatings": np.zeros(2, dtype=np.int64)}
    zeros, cold = [], []
    for part in ("history", "train", "validation"):
        frame = history if part == "history" else read(part)
        positive = frame.loc[frame.rating == 1]
        counts[part] = np.array([len(frame) - len(positive), len(positive)])
        counts["trainRatings"] += counts[part]
        zeros.append(dict(part=part, users_without_positives=len(users) - positive.user_idx.nunique()))
        if part != "history":
            unseen = int((~positive.item_id.isin(popularity.item_id)).sum())
            cold.append(dict(part=part, positives=len(positive), unseen_positives=unseen,
                             unseen_share=_share(unseen, len(positive))))
    ratings = [dict(part=part, rating=r, count=count, share=_share(count, values.sum()))
               for part, values in counts.items() for r, count in enumerate(values)]
    return {
        "ratings": pd.DataFrame(ratings),
        "histories": histories,
        "history_stats": summary.rename_axis("metric").reset_index(),
        "zero_positives": pd.DataFrame(zeros),
        "popularity": popularity.reset_index(drop=True),
        "catalog": pd.DataFrame([catalog]),
        "cold_items": pd.DataFrame(cold),
    }


def plot_ratings(tables: dict[str, pd.DataFrame]) -> Figure:
    """Сравнивает доли наблюдаемых оценок внутри каждой части."""
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.subplots()
    data = tables["ratings"].pivot(index="part", columns="rating", values="share")
    data = data.loc[["trainRatings", "history", "train", "validation"]]
    x = np.arange(len(data))
    for r, color in enumerate(("#38679B", "#DC7838")):
        ax.bar(x + (r - .5) * .38, data[r], width=.38, color=color, label=f"Оценка {r}")
    ax.set_xticks(x, data.index)
    ax.set(title="Распределение оценок выбранных пользователей", xlabel="Часть trainRatings",
           ylabel="Доля взаимодействий, %", ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(.5, -.16))
    return fig


def plot_histories(tables: dict[str, pd.DataFrame]) -> Figure:
    """Показывает распределения числа оценок и единиц на пользователя."""
    fig = Figure(figsize=(10, 4.3), layout="constrained")
    fig.suptitle("Истории выбранных пользователей · history")
    for ax, column, label, color in zip(fig.subplots(1, 2), ("length", "positives"),
                                        ("Всего оценок", "Оценок 1"), ("#38679B", "#DC7838")):
        data = tables["histories"][column]
        bins = min(50, int(data.max() - data.min()) + 1)
        ax.hist(data, bins=bins, range=(data.min() - .5, data.max() + .5), color=color)
        ax.set(xlabel=f"{label} на пользователя, шт.", ylabel="Число пользователей")
    return fig


def plot_popularity(tables: dict[str, pd.DataFrame]) -> Figure:
    """Ранжирует статьи независимо по всем оценкам и по единицам."""
    fig = Figure(figsize=(9, 4.6), layout="constrained")
    ax = fig.subplots()
    pop = tables["popularity"]
    for column, label, color in (("interactions", "Все оценки", "#38679B"),
                                 ("positives", "Только единицы", "#DC7838")):
        values = np.sort(pop[column].to_numpy())[::-1]
        ax.plot(np.arange(1, len(values) + 1), values, color=color, label=label,
                marker="o" if len(values) < 15 else None)
    ax.set(xscale="log", yscale="symlog", title="Популярность статей · history",
           xlabel="Ранг статьи (логарифмическая шкала)",
           ylabel="Число оценок (линейно до 2, далее логарифмически)")
    ax.set_xlim(1, max(2, len(pop)))
    ax.set_ylim(bottom=0, top=max(1, pop.interactions.max() * 1.15))
    ax.legend(title="Исключено нулей — 0")
    return fig
