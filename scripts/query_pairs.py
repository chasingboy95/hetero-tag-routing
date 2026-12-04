"""Official CLI paired query probe using only the synthetic corpus.

Unfiltered shared index vs authorized-only reference, plus reference repeat.
This is NOT an implementation or evaluation of native ACL enforcement.
Counts exact marker occurrences in CLI stdout; inspect raw response separately.
"""
import argparse,csv,json,re,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="workspaces")
    p.add_argument("--corpus",default="data/controlled/corpus.json")
    p.add_argument("--out",default="results/stage1/query_local")
    p.add_argument("--method",choices=["local","global"],default="local")
    p.add_argument("--limit",type=int,default=10)
    p.add_argument("--role",choices=["staff","engineering","finance"],default="staff")
    a=p.parse_args()
    if not 1<=a.limit<=40:p.error("limit must be 1..40")
    c=json.loads(Path(a.corpus).read_text());root=Path(a.root);out=Path(a.out)
    if out.exists():raise RuntimeError("Use a fresh query result directory")
    out.mkdir(parents=True)
    docs=c["docs"];known={d["token"].upper() for d in docs}
    allowed={d["token"].upper() for d in docs if a.role in d["acl"]}
    queries=[q for q in c["queries"] if q["role"]==a.role][:a.limit]
    rows=[]
    for q in queries:
        gold={d["token"].upper() for d in docs if d["entity"]==q["entity"] and a.role in d["acl"]}
        found={}
        for label,workspace in (("shared_unfiltered","all"),("reference",a.role),("reference_repeat",a.role)):
            start=time.perf_counter()
            r=subprocess.run(["graphrag","query","--root",str(root/workspace),"--method",a.method,"--community-level","0","--query",q["text"]],
                             capture_output=True,text=True,check=False)
            elapsed=time.perf_counter()-start
            (out/f"{q['id']}_{label}.stdout.txt").write_text(r.stdout)
            (out/f"{q['id']}_{label}.stderr.txt").write_text(r.stderr)
            if r.returncode:raise RuntimeError(f"Query failed: {q['id']} {label}; inspect stderr")
            hits=set(re.findall(r"FACT_\d{3}_(?:PUBLIC|ENG|FIN)_Q\d{5}",r.stdout.upper()))&known
            found[label]=hits
            rows.append(dict(query=q["id"],role=a.role,method=a.method,condition=label,
                 exact_marker_exposure=int(bool(hits-allowed)),unauthorized_markers=len(hits-allowed),
                 legal_marker_recall=len(hits&gold)/len(gold),wall_seconds=elapsed,
                 known_markers=json.dumps(sorted(hits))))
        rows[-3]["paired_marker_difference"]=int(found["shared_unfiltered"]!=found["reference"])
        rows[-2]["paired_marker_difference"]=int(found["reference"]!=found["reference_repeat"])
        rows[-1]["paired_marker_difference"]=""
        with (out/"query_summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f"Saved {len(rows)} calls to {out}. Exact stdout marker probe; not a formal noninterference proof.")
if __name__=="__main__":main()
