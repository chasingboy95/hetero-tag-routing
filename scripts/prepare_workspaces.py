"""Materialize synthetic corpora for official GraphRAG CLI. No API calls."""
import argparse,json
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus",default="data/controlled/corpus.json")
    p.add_argument("--root",default="workspaces")
    a=p.parse_args()
    c=json.loads(Path(a.corpus).read_text())
    root=Path(a.root)
    sets={"all":c["docs"],**{r:[d for d in c["docs"] if r in d["acl"]] for r in c["roles"]}}
    # Identical public corpus is the paired world for staff.
    for name,docs in sets.items():
        dest=root/name/"input"
        dest.mkdir(parents=True,exist_ok=True)
        expected={d["id"]+".txt" for d in docs}
        if any(p.name not in expected for p in dest.iterdir()):
            raise RuntimeError(f"Unexpected input in {dest}; use fresh workspace")
        for d in docs:
            file=dest/(d["id"]+".txt")
            if file.exists() and file.read_text()!=d["text"]+"\n":
                raise RuntimeError(f"Input mismatch: {file}")
            file.write_text(d["text"]+"\n")
        print(name,len(docs),dest)
if __name__=="__main__":main()
