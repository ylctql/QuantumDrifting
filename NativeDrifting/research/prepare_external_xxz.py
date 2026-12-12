"""Extract only the 76 exact four-spin states from the versioned TFQ archive."""
import hashlib
import io
import re
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "runs/NATIVE-007/sources/xxz4.npy"
URL = ("https://storage.googleapis.com/download.tensorflow.org/data/quantum/spin_systems/"
       "XXZ_chain.zip?generation=1596836932614327")
SIZE = 184449737
ETAG = '"c78b3121fba1f38c3c46ffda74376514"'


def segment(start, end):
    req = Request(URL, headers={"Range": f"bytes={start}-{end}", "If-Match": ETAG})
    with urlopen(req, timeout=45) as response:
        if response.headers["Content-Range"] != f"bytes {start}-{end}/{SIZE}":
            raise ValueError("Unexpected TFQ archive range")
        data = response.read()
    if len(data) != end-start+1:
        raise ValueError("Incomplete TFQ archive segment")
    return data


def main():
    tail = SIZE - 500000
    print("Reading official XXZ archive index", flush=True)
    with tempfile.TemporaryFile() as tmp:
        tmp.seek(tail)
        tmp.write(segment(tail, SIZE-1))
        with ZipFile(tmp) as archive:
            infos = archive.infolist()
            members = [(float(m[1]), i) for i, info in enumerate(infos)
                       if (m := re.fullmatch(r"XXZ_chain/closed/4/([0-9.]+)/groundstate\.npy", info.filename))]
            members.sort()
            np.testing.assert_allclose([g for g, _ in members], np.arange(30, 181, 2)/100)
            begin = min(infos[i].header_offset for _, i in members)
            end = max(infos[i+1].header_offset for _, i in members)
            print(f"Reading {end-begin:,} bytes for 76 states", flush=True)
            tmp.seek(begin)
            tmp.write(segment(begin, end-1))
            states = np.stack([np.load(io.BytesIO(archive.read(infos[i])), allow_pickle=False).reshape(16)
                               for _, i in members])
    np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1, atol=1e-7)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        np.testing.assert_array_equal(np.load(OUT, allow_pickle=False), states)
    else:
        with tempfile.NamedTemporaryFile(dir=OUT.parent, delete=False) as f:
            path = Path(f.name)
        try:
            with path.open("wb") as f:
                np.save(f, states, allow_pickle=False)
            path.replace(OUT)
        finally:
            path.unlink(missing_ok=True)
    print("Verified 76/76", OUT, hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
