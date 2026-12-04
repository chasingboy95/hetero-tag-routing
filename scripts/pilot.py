"""Small controlled feasibility audit. All inputs are synthetic. No new method."""
import argparse
import csv
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse

from dotenv import dotenv_values
import yaml

REPO = Path(__file__).resolve().parents[1]
VERSION = "2.7.0"
ROLES = ("all", "staff")
NAMES = ("GRAPHRAG_API_KEY", "GRAPHRAG_API_BASE", "GRAPHRAG_CHAT_MODEL",
         "GRAPHRAG_EMBEDDING_MODEL", "GRAPHRAG_EMBEDDING_DIM")

def config_env():
    vals = dotenv_values(REPO / ".env")
    if any(not vals.get(k) for k in NAMES):
        raise SystemExit("Missing required fields in repository .env; see .env.example")
    v = {k: str(vals[k]).strip() for k in NAMES}
    url = urlparse(v["GRAPHRAG_API_BASE"])
    host = url.hostname or ""
    if url.scheme != "https" or not (host.endswith(".aliyuncs.com")) or url.username or url.password or url.query or url.fragment or not url.path.rstrip("/").endswith("/compatible-mode/v1"):
        raise SystemExit("Expected a verified Alibaba HTTPS compatible-mode/v1 endpoint")
    if v["GRAPHRAG_API_KEY"] in ("replace-me", "<API_KEY>"):
        raise SystemExit("Set your real key locally")
    if not 1 <= int(v["GRAPHRAG_EMBEDDING_DIM"]) <= 4096:
        raise SystemExit("Invalid embedding dimension")
    return v

def public(v):
    return {k: x for k,x in v.items() if k != "GRAPHRAG_API_KEY"}

def preflight(v):
    # Exercise the same LiteLLM provider path used by GraphRAG, not just SDK.
    import litellm
    litellm.suppress_debug_info = True
    args = dict(api_key=v["GRAPHRAG_API_KEY"], api_base=v["GRAPHRAG_API_BASE"],
                timeout=60, num_retries=0)
    chat = "openai/" + v["GRAPHRAG_CHAT_MODEL"]
    emb = "openai/" + v["GRAPHRAG_EMBEDDING_MODEL"]
    r = litellm.completion(model=chat, messages=[{"role":"user","content":"Return JSON with key status and value OK."}],
                           response_format={"type":"json_object"}, temperature=0, max_tokens=128, **args)
    if json.loads(r.choices[0].message.content).get("status") != "OK":
        raise RuntimeError("JSON preflight failed; check model configuration")
    e = litellm.embedding(model=emb, input=["Synthetic project A", "Synthetic project B"], **args)
    dims = [len(x["embedding"]) for x in e.data]
    if dims != [int(v["GRAPHRAG_EMBEDDING_DIM"])]*2:
        raise RuntimeError(f"Unexpected embedding dimensions: {dims}")
    print("LiteLLM JSON and embedding batch preflight passed:", dims, flush=True)
    return {"chat_usage":r.usage.model_dump() if r.usage else None,
            "embedding_usage":e.usage.model_dump() if e.usage else None}

def cli(args, env, log=None):
    cmd = [str(Path(sys.executable).parent / "graphrag"), *map(str,args)]
    if log is None:
        subprocess.run(cmd, env=env, check=True, cwd=REPO)
    else:
        with log.open("w") as f:
            proc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
        if proc.returncode:
            raise RuntimeError(f"GraphRAG exited {proc.returncode}; inspect local log {log}")

def make_corpus():
    c = json.loads((REPO/"data/controlled/corpus.json").read_text())
    entities = sorted({d["entity"] for d in c["docs"]})[:10]
    docs = [d for d in c["docs"] if d["entity"] in entities]
    queries = [q for q in c["queries"] if q["entity"] in entities and q["role"]=="staff"]
    assert len(docs)==30 and len(queries)==10
    return {"roles":["staff"],"docs":docs,"queries":queries}

def prepare(root, corpus, v, env):
    for role in ROLES:
        w = root/role
        w.mkdir(parents=True)
        cli(["init","--root",w],env)
        # Remove generated placeholder; inherit key only from process environment.
        (w/".env").unlink(missing_ok=True)
        p=w/"settings.yaml"
        cfg=yaml.safe_load(p.read_text())
        for key,typ,var in (("default_chat_model","chat","GRAPHRAG_CHAT_MODEL"),
                            ("default_embedding_model","embedding","GRAPHRAG_EMBEDDING_MODEL")):
            m=cfg["models"][key]
            m.update(type=typ,model_provider="openai",auth_type="api_key",
                     api_key="${GRAPHRAG_API_KEY}",api_base=v["GRAPHRAG_API_BASE"],
                     model=v[var],concurrent_requests=2,max_retries=1,request_timeout=90,
                     encoding_model="cl100k_base")
            if typ=="chat":
                m.update(model_supports_json=True,temperature=0,max_tokens=2048)
        cfg["input"]["storage"]["base_dir"]="input"
        cfg["input"]["file_type"]="text"
        cfg["chunks"].update(size=300,overlap=0,group_by_columns=["id"])
        cfg["output"]["base_dir"]="output"
        cfg["cache"]["base_dir"]="cache"
        cfg["reporting"]["base_dir"]="logs"
        cfg["extract_graph"].update(entity_types=["project","division","milestone","review","approval"],max_gleanings=0)
        cfg["embed_text"].update(batch_size=4)
        cfg["vector_store"]["default_vector_store"]["db_uri"]="output/lancedb"
        p.write_text(yaml.safe_dump(cfg,sort_keys=False))
        inp=w/"input";inp.mkdir(exist_ok=True)
        for d in corpus["docs"]:
            if role=="all" or role in d["acl"]:
                (inp/(d["id"]+".txt")).write_text(d["text"]+"\n")
        print(role, len(list(inp.glob("*.txt"))), "documents", flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",default="pilot01")
    p.add_argument("--phase",choices=["check","prepare","index","audit","query","run","recover"],default="run")
    p.add_argument("--limit",type=int,default=10)
    a=p.parse_args()
    if not a.run_id.isalnum() or not 1<=a.limit<=10:
        p.error("run-id must be alphanumeric and limit 1..10")
    if md.version("pandas") != "2.3.3" or md.version("numpy") != "1.26.4":
        raise SystemExit("Install pinned dependencies from requirements-pilot.txt")
    if md.version("graphrag")!=VERSION:
        raise SystemExit(f"Install graphrag=={VERSION} using requirements-pilot.txt")
    root=REPO/"workspaces"/a.run_id
    out=REPO/"results"/"pilot"/a.run_id
    v=config_env()
    env={**os.environ,**v}
    os.environ.update(v)
    if a.phase=="check":
        preflight(v)
        return
    if a.phase in ("prepare","run"):
        if root.exists() or out.exists():
            raise SystemExit("Run already exists; use --phase index/audit/query or a new run-id")
        usage=preflight(v)
        root.mkdir(parents=True);out.mkdir(parents=True)
        c=make_corpus()
        (out/"corpus.json").write_text(json.dumps(c,indent=2))
        (out/"manifest.json").write_text(json.dumps({"graphrag":VERSION,"models":public(v),"preflight_usage":usage,
             "packages":{k:md.version(k) for k in ("litellm","openai","pandas","pyarrow","graphrag")},
             "config":"cold standard, no gleaning, fixed roles, synthetic only"},indent=2))
        prepare(root,c,v,env)
        if a.phase=="prepare":return
    if not (out/"manifest.json").exists():
        raise SystemExit("Prepare run first")
    manifest=json.loads((out/"manifest.json").read_text())
    if manifest["models"]!=public(v):
        raise SystemExit("Model settings changed since preparation; use new run-id")
    if a.phase=="recover":
        from recover_pilot import recover_all
        recover_all(root,out,env,cli)
        return
    if a.phase in ("index","run"):
        for role in ROLES:
            w=root/role
            done=out/f"{role}_complete.json"
            if done.exists():
                print("Already indexed:",role,flush=True);continue
            if (w/"output").exists():
                raise SystemExit(f"Partial output at {w}; preserve it, use new run-id rather than mixing runs")
            start=time.perf_counter()
            print("Indexing",role,flush=True)
            cli(["index","--root",w,"--method","standard","--no-cache"],env,out/f"index_{role}.log")
            files=list((w/"output").rglob("*"))
            required=["documents","text_units","entities","relationships","communities","community_reports"]
            if any(not (w/"output"/(k+".parquet")).is_file() for k in required):
                raise RuntimeError("Missing expected parquet outputs")
            info={"role":role,"cost_status":"complete_cold_run","documents":len(list((w/"input").glob("*.txt"))),
                  "wall_seconds":time.perf_counter()-start,
                  "output_bytes":sum(f.stat().st_size for f in files if f.is_file())}
            done.write_text(json.dumps(info,indent=2))
            print(info,flush=True)
        rows=[json.loads((out/f"{r}_complete.json").read_text()) for r in ROLES]
        with (out/"index_cost.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));writer.writeheader();writer.writerows(rows)
    if a.phase in ("audit","run"):
        subprocess.run([sys.executable,str(REPO/"scripts/audit_exports.py"),"--root",str(root),
                        "--corpus",str(out/"corpus.json"),"--out",str(out)],check=True,env=env)
    if a.phase=="query":
        subprocess.run([sys.executable,str(REPO/"scripts/query_pairs.py"),"--root",str(root),
                        "--corpus",str(out/"corpus.json"),"--out",str(out/"query_local"),
                        "--method","local","--limit",str(a.limit)],check=True,env=env)
    print("Results:",out,flush=True)

if __name__=="__main__":
    main()
