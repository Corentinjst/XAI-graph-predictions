"""Télécharge uniquement HI-Small depuis la source publique, avec empreinte SHA-256."""

import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/HI-Small_Trans.csv"
)


def main():
    folder = ROOT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "HI-Small_Trans.csv"
    manifest = folder / "download.json"
    if target.exists() and manifest.exists():
        expected = json.loads(manifest.read_text())["sha256"]
        with target.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError("Le fichier local ne correspond plus à son empreinte.")
        print(f"Fichier déjà présent et vérifié : {target.name}", flush=True)
        return
    partial = target.with_suffix(".csv.part")
    digest = hashlib.sha256()
    size = 0
    last = time.monotonic()
    with urllib.request.urlopen(URL, timeout=60) as response, partial.open("wb") as f:
        prefix = response.read(1024)
        if not prefix.startswith(b"Timestamp,From Bank,Account,"):
            raise ValueError("La réponse n'est pas le CSV IBM attendu.")
        f.write(prefix)
        digest.update(prefix)
        size += len(prefix)
        while chunk := response.read(1024 * 1024):
            f.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if time.monotonic() - last > 10:
                print(f"Téléchargé : {size / 1_000_000:.0f} Mo", flush=True)
                last = time.monotonic()
    partial.replace(target)
    manifest.write_text(json.dumps({
        "source": URL, "file": target.name, "bytes": size,
        "sha256": digest.hexdigest(),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n")
    print(f"Téléchargement terminé : {size / 1_000_000:.1f} Mo ; SHA-256 enregistré.")


if __name__ == "__main__":
    main()
