import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen


DATA = Path(__file__).parent / "data" / "multihiertt"


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(name, file_id, protocol, key):
    target = DATA / name
    expected = json.loads((DATA / protocol).read_text(encoding="utf-8"))[key]
    if target.exists():
        if checksum(target) != expected:
            raise SystemExit(f"{target} differs from the original. Move it before downloading.")
        return

    print(f"Downloading {name}...", flush=True)
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    with TemporaryDirectory(dir=DATA, prefix=".download-") as directory:
        temp = Path(directory) / name
        with urlopen(url, timeout=90) as response, temp.open("wb") as file:
            copyfileobj(response, file)
        if checksum(temp) != expected:
            raise SystemExit(f"SHA-256 mismatch for {name}")
        temp.rename(target)


if __name__ == "__main__":
    download("train.json", "1KeqB92MyvL8FDC-ODguOTJfXQeQ2NFSp", "validation.json", "source_sha256")
    download("dev.json", "1OTTlhysgvqp0yWsPkSjIlEBqnRUcVjpO", "comparison.json", "dev_sha256")
