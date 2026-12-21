"""Fetch the six UCI files and validate the extracted bytes before installation."""
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

BASE = "https://archive.ics.uci.edu/static/public/"
SOURCES = {"wdbc.data":"17/breast+cancer+wisconsin+diagnostic.zip",
           "ckd.csv":"336/data.csv","parkinsons.data":"174/parkinsons.zip",
           "processed.cleveland.data":"45/heart+disease.zip",
           "new-thyroid.data":"102/thyroid+disease.zip","dermatology.data":"33/dermatology.zip"}

if __name__ == "__main__":
    for line in Path("data/SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        path = Path(name)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==expected:
            continue
        source = SOURCES[path.name]
        with urlopen(BASE+source, timeout=90) as response:
            payload = response.read()
        if source.endswith(".zip"):
            payload = ZipFile(BytesIO(payload)).read(path.name)
        if hashlib.sha256(payload).hexdigest()!=expected:
            raise ValueError(f"Checksum mismatch: {name}")
        path.write_bytes(payload)
