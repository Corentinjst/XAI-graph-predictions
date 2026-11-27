"""Télécharge HI-Small (transactions et motifs) depuis la source publique, avec SHA-256."""

import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
            "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/")
# Fichier, début attendu du contenu, manifeste d'empreinte.
SOURCES = [
    ("HI-Small_Trans.csv", b"Timestamp,From Bank,Account,", "download.json"),
    ("HI-Small_Patterns.txt", b"BEGIN LAUNDERING ATTEMPT", "patterns_download.json"),
]


def download(name, expected_prefix, manifest_name, folder):
    target = folder / name
    manifest = folder / manifest_name
    if target.exists() and manifest.exists():
        expected = json.loads(manifest.read_text())["sha256"]
        with target.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{name} ne correspond plus à son empreinte.")
        print(f"Fichier déjà présent et vérifié : {name}", flush=True)
        return
    url = BASE_URL + name
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    size = 0
    last = time.monotonic()
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as f:
        prefix = response.read(1024)
        if not prefix.startswith(expected_prefix):
            raise ValueError(f"La réponse n'est pas le fichier IBM attendu : {name}.")
        f.write(prefix)
        digest.update(prefix)
        size += len(prefix)
        while chunk := response.read(1024 * 1024):
            f.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if time.monotonic() - last > 10:
                print(f"{name} : {size / 1_000_000:.0f} Mo", flush=True)
                last = time.monotonic()
    partial.replace(target)
    manifest.write_text(json.dumps({
        "source": url, "file": name, "bytes": size,
        "sha256": digest.hexdigest(),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")
    print(f"Téléchargement terminé : {name}, {size / 1_000_000:.1f} Mo ; SHA-256 enregistré.")


def main():
    folder = ROOT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    for name, prefix, manifest in SOURCES:
        download(name, prefix, manifest, folder)


if __name__ == "__main__":
    main()
