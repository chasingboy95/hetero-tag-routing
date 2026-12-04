"""Install bundled HGB DBLP raw files without Google Drive."""
import hashlib
from pathlib import Path
import zipfile

REPO = Path(__file__).resolve().parents[1]
BLOB_SHA = "1016ed1ad5df004ba4abb4aaa8044308f41d65c7"
REQUIRED = ("info.dat", "node.dat", "link.dat", "label.dat", "label.dat.test")

def install_dblp(root):
    root = Path(root)
    dest = root / "dblp" / "raw" / "DBLP"
    bundle = REPO / "data" / "offline" / "DBLP.zip"
    raw = bundle.read_bytes()
    sha = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()
    if sha != BLOB_SHA:
        raise RuntimeError("Bundled DBLP ZIP integrity check failed")
    with zipfile.ZipFile(bundle) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f"Corrupt ZIP entry: {bad}")
        payload = {}
        for name in REQUIRED:
            candidates = [i for i in z.infolist() if not i.is_dir()
                          and Path(i.filename).name == name
                          and "__MACOSX" not in i.filename]
            if len(candidates) != 1:
                raise RuntimeError(f"Expected exactly one {name} in archive")
            payload[name] = z.read(candidates[0])
        for name, content in payload.items():
            path = dest / name
            if path.exists() and path.read_bytes() != content:
                raise RuntimeError(f"Conflicting existing raw file {path}; preserve or move it before retrying")
        dest.mkdir(parents=True, exist_ok=True)
        for name, content in payload.items():
            path = dest / name
            if not path.exists():
                path.write_bytes(content)
    print(f"Verified offline HGB DBLP raw files: {dest}", flush=True)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/hgb")
    install_dblp(p.parse_args().root)
