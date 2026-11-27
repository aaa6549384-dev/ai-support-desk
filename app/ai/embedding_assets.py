from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from app.core.config import get_embedding_model_directory

MODEL_REPOSITORY = "Xenova/multilingual-e5-small"
MODEL_REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
EMBEDDING_MODEL_ID = f"{MODEL_REPOSITORY}@{MODEL_REVISION[:7]}"
EMBEDDING_DIMENSIONS = 384
ONNX_FILENAME = "model_int8.onnx"
TOKENIZER_FILENAME = "tokenizer.json"
MODEL_ASSETS = {
    ONNX_FILENAME: (
        f"onnx/{ONNX_FILENAME}",
        "4d24e2bc01a447951524466ef533e52944bf48509e6552810bcee1a2711cb02c",
    ),
    TOKENIZER_FILENAME: (
        TOKENIZER_FILENAME,
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
}


def matches_checksum(path: Path, checksum: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest() == checksum


def download_model() -> None:
    directory = get_embedding_model_directory()
    directory.mkdir(parents=True, exist_ok=True)

    for filename, (remote_path, checksum) in MODEL_ASSETS.items():
        target = directory / filename
        if matches_checksum(target, checksum):
            continue

        url = f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/{remote_path}"
        download_path: Path | None = None
        try:
            with NamedTemporaryFile(dir=directory, delete=False) as download:
                download_path = Path(download.name)
                with urlopen(url, timeout=60) as source:
                    copyfileobj(source, download, length=1024 * 1024)
            if not matches_checksum(download_path, checksum):
                raise RuntimeError(f"Checksum did not match for {filename}")
            download_path.replace(target)
        finally:
            if download_path is not None:
                download_path.unlink(missing_ok=True)


if __name__ == "__main__":
    download_model()
    print(f"Embedding model files verified in {get_embedding_model_directory()}")
