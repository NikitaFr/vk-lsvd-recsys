"""Запуск и визуализация экспериментов с iALS. Настройки задаёт ноутбук."""
from time import perf_counter

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .als import fit_als
from .i2i import build_i2i, make_candidates, evaluate_candidates


def run_trial(work, cache, history, *, trial, factors, reg, confidence, iterations,
              k=100, m=100, seed=42, force=False):
    """Сохраняем только статистику запуска. Следующий запуск освободит память под списки."""
    start = perf_counter()
    print(f"[{trial:02d}] d={factors}, λ={reg:g}, c={confidence}, итераций {iterations}",
          end="  ", flush=True)
    ids, vectors, als = fit_als(
        work, cache, factors=factors, regularization=reg, iterations=iterations,
        positive_confidence=confidence, seed=seed, num_threads=4, force=force,
    )
    neighbors, ann = build_i2i(
        ids, vectors, cache, source="als", k=k, graph_m=32,
        ef_construction=160, ef_search=200, seed=seed, force=force,
    )
    candidates = make_candidates(history, neighbors, m=m)
    metrics, _ = evaluate_candidates(work, candidates, m=m)
    elapsed = perf_counter() - start
    print(f"Recall@{m} = {metrics['recall_at_m']:.3%}  ·  {elapsed:.1f} с", flush=True)
    return dict(
        trial=trial, factors=factors, reg=reg, confidence=confidence, iterations=iterations,
        **metrics, fit_s=als["fit_seconds"], build_s=ann["build_seconds"],
        elapsed_s=elapsed, als_cached=als["cache_hit"], i2i_cached=ann["cache_hit"],
        overlap=ann["ann_overlap_at_k"], threshold=ann["ann_threshold_at_k"],
        n_exact=ann["n_exact_fallback"], pairs=ann["n_pairs"], anchors=ann["n_anchors"],
        mean_neighbors=ann["mean_neighbors"], nnz=als["nnz"],
    )


def winner(frame):
    """Сравнение без предварительного округления Recall."""
    if not frame["recall_at_m"].notna().all():
        raise ValueError("Валидация не содержит положительных целей")
    return frame.sort_values(["recall_at_m", "factors", "iterations", "trial"],
                             ascending=[False, True, True, True]).iloc[0]


def report(frame):
    """Форматирование для вывода. Для выбора модели используем исходные значения."""
    cols = ["trial", "factors", "reg", "confidence", "iterations", "recall_at_m",
            "n_hits", "overlap", "fit_s", "build_s", "elapsed_s"]
    view = frame[cols].copy().set_index("trial")
    view.index.name = "№"
    for col in ("recall_at_m", "overlap"):
        view[col] = view[col].map("{:.3%}".format)
    view.columns = ["d", "λ", "c", "Итерации", f"Recall@{frame.m.iloc[0]}", "Попадания",
                    "ANN", "ALS, с", "Индекс и поиск, с", "Вызов, с"]
    return view.round(2)


def plot_effects(frame):
    """Сопоставимые срезы по одному параметру без смешения конфигураций."""
    base = frame.loc[frame.trial == 2].iloc[0]
    best = winner(frame.loc[frame.trial <= 10])
    groups = [
        ("factors", "Размерность", [1, 2, 3], f"λ = {base.reg:g}    c = {base.confidence}"),
        ("confidence", "Вес положительной пары", [4, 2, 5], f"d = {base.factors}    λ = {base.reg:g}"),
        ("reg", "Регуляризация", [6, 2], f"d = {base.factors}    c = {base.confidence}"),
        ("iterations", "Число итераций", [11, best.trial, 12],
         f"d = {best.factors}    λ = {best.reg:g}    c = {best.confidence}"),
    ]
    fig = Figure(figsize=(10, 6.5), layout="constrained")
    low, high = frame.recall_at_m.min(), frame.recall_at_m.max()
    pad = max((high - low) * .24, .001)
    for ax, (col, label, rows, note) in zip(fig.subplots(2, 2).flat, groups):
        part = frame.set_index("trial").loc[rows].sort_values(col)
        x, y = part[col], part.recall_at_m
        color = "#B65821" if col == "iterations" else "#205D87"
        ax.plot(x, y, marker="o", color=color, linewidth=2, linestyle="-" if len(rows)>2 else "none")
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.margins(x=.15)
        ax.set_ylim(max(0, low-pad), high+pad)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.set_title(label, loc="left", fontsize=12, weight="bold", pad=11)
        ax.set_xlabel(note, color="#465766")
        ax.set_ylabel(f"Recall@{frame.m.iloc[0]}")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["right", "top"]].set_visible(False)
        for xp, yp in zip(x, y):
            ax.annotate(f"{yp:.2%}", (xp, yp), xytext=(0, 8), textcoords="offset points",
                        ha="center", color=color, fontsize=9)
    return fig
