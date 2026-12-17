"""Последовательные дочерние процессы для тяжёлых этапов iALS в Jupyter."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

_ROOT = Path(__file__).resolve().parent.parent
_LABEL = {"fit": "iALS", "search": "FAISS / HNSW",
          "collect": "Сборка кандидатов", "evaluate": "Recall на validation"}


def _env(threads=1):
    # Ограничения действуют только внутри дочернего интерпретатора.
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "ARROW_NUM_THREADS"):
        env[name] = "1"
    env["OMP_NUM_THREADS"] = env["OMP_THREAD_LIMIT"] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _launch(folder, step, args):
    payload = {"args": args, "step": step}
    (folder / "request.json").write_text(json.dumps(payload), encoding="utf8")
    log = _ROOT / "data" / "cache" / "logs" / f"als_{step}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    label = _LABEL[step]
    print(f"→ {label}…", flush=True)
    start = perf_counter()
    with log.open("wb") as out:
        result = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-u", "-m", "models.als_runtime", str(folder)],
            cwd=_ROOT, env=_env(args.get("num_threads", 1)),
            stdout=out, stderr=subprocess.STDOUT, check=False,
        )
    rc = result.returncode
    if rc or not (folder / "result.json").is_file():
        tail = log.read_text(encoding="utf8", errors="replace")[-2400:]
        code = f"код {rc}"
        if rc < 0:
            try:
                code = signal.Signals(-rc).name
            except ValueError:
                pass
        raise RuntimeError(f"Этап «{label}» завершился аварийно ({code}). Журнал {log}\n{tail}")
    info = json.loads((folder / "result.json").read_text(encoding="utf8"))
    cached = " · кеш" if info.get("cache_hit") else ""
    print(f"  ✓ {label} · {perf_counter()-start:.1f} с{cached}", flush=True)
    return info


def isolated(step, args, **inputs):
    """Передаёт таблицы через локальные файлы. Расчёт идёт в новом интерпретаторе."""
    import numpy as np
    import pandas as pd

    start = perf_counter()
    with TemporaryDirectory(prefix="zen-als-") as tmp:
        folder = Path(tmp)
        for name, value in inputs.items():
            if isinstance(value, np.ndarray):
                np.save(folder / f"{name}.npy", value, allow_pickle=False)
            else:
                value.to_parquet(folder / f"{name}.parquet", index=False, engine="pyarrow")
        info = _launch(folder, step, args)
        if step == "fit":
            ids = np.load(folder / "ids.npy", allow_pickle=False)
            vectors = np.load(folder / "vectors.npy", allow_pickle=False)
            info["call_seconds"] = perf_counter() - start
            return ids, vectors, info
        frame = pd.read_parquet(folder / "out.parquet", engine="pyarrow", use_threads=False)
        if step == "search":
            info["call_seconds"] = perf_counter() - start
            return frame, info
        if step == "collect":
            return frame
        return info, frame


def _worker(folder):
    import platform
    from importlib.metadata import PackageNotFoundError, version
    print(sys.executable, platform.machine(), sys.version, flush=True)
    request = json.loads((folder / "request.json").read_text(encoding="utf8"))
    step, args = request["step"], request["args"]
    print("Этап", step, args, flush=True)
    for package in ("numpy", "pandas", "pyarrow", "scipy", "implicit", "faiss-cpu"):
        try:
            print(package, version(package))
        except PackageNotFoundError:
            print(package, "нет информации о версии")
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for key in ("work_dir", "cache_dir"):
        if key in args:
            args[key] = Path(args[key])

    def read_frame(name):
        return pd.read_parquet(folder / f"{name}.parquet", engine="pyarrow", use_threads=False)

    if step == "fit":
        from .als import _fit_als
        print("Обучение или чтение факторов", flush=True)
        ids, vectors, info = _fit_als(**args)
        np.save(folder / "ids.npy", ids, allow_pickle=False)
        np.save(folder / "vectors.npy", vectors, allow_pickle=False)
    else:
        from . import i2i
        if step == "search":
            ids = np.load(folder / "ids.npy", allow_pickle=False)
            x = np.load(folder / "vectors.npy", allow_pickle=False)
            print("Построение или чтение i2i", x.shape, flush=True)
            frame, info = i2i._build_i2i(ids, x, **args)
        elif step == "collect":
            frame = i2i._make_candidates(read_frame("history"), read_frame("neighbors"), **args)
            info = {}
        elif step == "evaluate":
            info, frame = i2i._evaluate_candidates(candidates=read_frame("candidates"), **args)
        else:
            raise ValueError(step)
        frame.to_parquet(folder / "out.parquet", index=False, engine="pyarrow")
    (folder / "result.json").write_text(json.dumps(info), encoding="utf8")
    print("Готово", flush=True)


if __name__ == "__main__":
    _worker(Path(sys.argv[1]))
