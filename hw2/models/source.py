"""Однократный импорт двух файлов из архива Дзена."""
import csv
import gzip
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory

from .config import SOURCE

SHA256 = {
    "user_ratings.gz": "8afabc963b71a85efc91381a6986a444e2ca7f084aeb63902a07784da87a62e7",
    "item_meta.gz": "de7e4f7461105221c85ffcbfef3c54a1cfa5b2677a7b5d25bc01faea0865cfa7",
}


def _verify(path: Path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256[path.name]:
            raise ValueError(f"Контрольная сумма {path.name} отличается от версии ДЗ2. "
                             "Проверьте источник и целостность данных.")


def prepare_sources(folder: Path = SOURCE) -> dict[str, Path]:
    """Вернуть проверенные пути. Существующие файлы не перезаписываются."""
    folder.mkdir(parents=True, exist_ok=True)
    files = {name: folder / name for name in SHA256}
    for path in files.values():
        if path.exists():
            _verify(path)
    missing = {name for name, path in files.items() if not path.exists()}
    if not missing:
        print("Используем ранее подготовленные файлы. Контрольные суммы совпадают.")
        return files

    archives = [folder / filename for filename in ("zen_dataset.tar.gz", "zen_dataset.tar")]
    archive = next((path for path in archives if path.is_file()), None)
    if archive is None:
        raise FileNotFoundError(
            f"Поместите zen_dataset.tar.gz или zen_dataset.tar в {folder}, "
            "либо исходные user_ratings.gz и item_meta.gz."
        )
    print("Извлекаем данные и проверяем SHA-256…", flush=True)
    with TemporaryDirectory(dir=folder) as tmp:
        with tarfile.open(archive, "r|*", bufsize=1024 * 1024) as tar:
            for entry in tar:
                name = Path(entry.name).name
                # Принимаем только два ожидаемых файла внутри архива.
                parts = PurePosixPath(entry.name).parts
                if name not in missing or parts not in ((name,), ("zen_dataset", name)) or not entry.isfile():
                    continue
                target = Path(tmp) / name
                with tar.extractfile(entry) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                _verify(target)
        for name in missing:
            if not (Path(tmp) / name).is_file():
                raise ValueError(f"В архиве отсутствует zen_dataset/{name}")
        for name in missing:
            (Path(tmp) / name).rename(files[name])
    print("Оба файла готовы. Контрольные суммы совпадают.")
    return files


def describe_sources(files: dict[str, Path]):
    for name, path in files.items():
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            columns = [col for col in next(csv.reader(stream)) if col]
        print(f"{name} · {path.stat().st_size / 1e6:.1f} МБ · {', '.join(columns)}")
