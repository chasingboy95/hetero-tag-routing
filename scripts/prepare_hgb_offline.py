"""Install bundled HGB raw files without Google Drive."""
import io
import hashlib
from pathlib import Path
import zipfile

REPO = Path(__file__).resolve().parents[1]
BLOB_SHAS = {"DBLP": "1016ed1ad5df004ba4abb4aaa8044308f41d65c7", "IMDB": "324daa693ed2acaa5731303e8b53ff5e43a0637c", "ACM": "a949ccaa41f0f147c72ec1fa444ab5ccae128217"}
REQUIRED = ("info.dat", "node.dat", "link.dat", "label.dat", "label.dat.test")

def install_hgb(root, name):
    name = name.upper()
    if name not in BLOB_SHAS:
        raise ValueError(f"Unsupported offline dataset: {name}")
    root = Path(root)
    dest = root / name.lower() / "raw" / name
    bundle = REPO / "data" / "offline" / f"{name}.zip"
    if bundle.exists():
        raw = bundle.read_bytes()
    elif name == "ACM":
        raw = b"".join(bundle.with_name(f"{bundle.name}.part{i:02d}").read_bytes() for i in range(6))
    else:
        raise FileNotFoundError(bundle)
    sha = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw).hexdigest()
    if sha != BLOB_SHAS[name]:
        raise RuntimeError(f"Bundled {name} ZIP integrity check failed")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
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
    print(f"Verified offline HGB {name} raw files: {dest}", flush=True)

def install_dblp(root):
    return install_hgb(root, "DBLP")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/hgb")
    p.add_argument("--dataset", choices=list(BLOB_SHAS), default="DBLP")
    a = p.parse_args()
    install_hgb(a.root, a.dataset)
