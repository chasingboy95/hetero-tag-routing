"""Audit actual GraphRAG parquet exports; no inference of undocumented provenance.

Measures exact synthetic marker exposure in derived artifacts, not answer leakage.
Unknown provenance fails closed for both ACL policies; report unknown counts.
"""
import argparse,json,re,time
from pathlib import Path
import pandas as pd

def strings(x):
    if x is None:return []
    if isinstance(x,str):return [x]
    if hasattr(x,"tolist"):x=x.tolist()
    if isinstance(x,(list,tuple)):return [str(v) for v in x]
    return [] if pd.isna(x) else [str(x)]

def load(root,name):
    p=root/(name+".parquet")
    if not p.exists():raise FileNotFoundError(p)
    return pd.read_parquet(p).to_dict("records")

def audit(root,docs,expected_ids):
    doc_by_id={d["id"]:d for d in docs}
    known={d["token"].upper():d["id"] for d in docs}
    entities=load(root,"entities")
    relations=load(root,"relationships")
    reports=load(root,"community_reports")
    communities=load(root,"communities")
    documents=load(root,"documents")
    units=load(root,"text_units")
    mapping={}
    for row in documents:
        # Official document title normally includes filename; fail closed otherwise.
        title=Path(str(row.get("title",""))).stem
        mapping[str(row["id"])]=title if title in doc_by_id else None
    if len(mapping)!=len(expected_ids) or set(mapping.values())!=set(expected_ids):
        raise RuntimeError(f"Index input mismatch at {root}: expected {len(expected_ids)}, mapped {len(mapping)}, unresolved {sum(x is None for x in mapping.values())}")
    source={}
    for row in units:
        ids=strings(row.get("document_ids")) or strings(row.get("document_id"))
        resolved=[mapping.get(i) for i in ids]
        source[str(row["id"])]=set(resolved) if resolved and all(resolved) else None
    if not source or all(v is None for v in source.values()):
        raise RuntimeError(f"No usable text-unit provenance in {root}; check schema")
    def resolve(ids):
        parts=[source.get(i) for i in strings(ids)]
        return set().union(*parts) if parts and all(p is not None for p in parts) else None
    cm={str(r.get("community")):r for r in communities}
    artifacts=[]
    for typ,rows in (("entity",entities),("relationship",relations),("report",reports)):
        for r in rows:
            ids=r.get("text_unit_ids")
            if typ=="report":ids=cm.get(str(r.get("community")),{}).get("text_unit_ids")
            src=resolve(ids)
            text=" ".join(str(r.get(k,"")) for k in ("title","description","summary","full_content","source","target"))
            markers=set(re.findall(r"FACT_\d{3}_(?:PUBLIC|ENG|FIN)_Q\d{5}",text.upper()))
            artifacts.append(dict(kind=typ,id=str(r.get("id")),sources=None if src is None else sorted(src),
                 tokens=sorted(markers & known.keys()),unknown_markers=sorted(markers-known.keys())))
    return artifacts,dict(documents=len(documents),units=len(units),artifacts=len(artifacts),
                          unresolved_documents=sum(x is None for x in mapping.values()),
                          unresolved_units=sum(x is None for x in source.values()),
                          unresolved_artifacts=sum(x["sources"] is None for x in artifacts))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="workspaces")
    p.add_argument("--corpus",default="data/controlled/corpus.json")
    p.add_argument("--out",default="results/stage1")
    a=p.parse_args()
    c=json.loads(Path(a.corpus).read_text());docs=c["docs"]
    root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();all_art,diag=audit(root/"all"/"output",docs,{d["id"] for d in docs})
    if diag["unresolved_documents"]:raise RuntimeError(f"Cannot map all original documents: {diag}")
    results=[];details={}
    for role in c["roles"]:
        allowed={d["id"] for d in docs if role in d["acl"]}
        tokens={d["token"].upper() for d in docs if d["id"] in allowed}
        ref,rd=audit(root/role/"output",docs,allowed)
        if rd["unresolved_documents"]:raise RuntimeError(f"Reference mapping failure: {role} {rd}")
        def exposed(rows):return set(t for r in rows for t in r["tokens"])
        gold=exposed(ref)&tokens
        for kind in ("entity","relationship","report","all"):
            pick=lambda rows:[r for r in rows if kind=="all" or r["kind"]==kind]
            pool=pick(all_art);reference=pick(ref);g=exposed(reference)&tokens
            policies={"document_acl_only":pool,
                "any_source":[r for r in pool if r["sources"] is not None and set(r["sources"])&allowed],
                "all_sources":[r for r in pool if r["sources"] is not None and set(r["sources"])<=allowed],
                "role_partition":reference}
            for name,rows in policies.items():
                found=exposed(rows)
                results.append(dict(role=role,kind=kind,policy=name,artifacts=len(rows),
                    unresolved_artifacts=sum(r["sources"] is None for r in rows),
                    unauthorized_artifacts=sum(bool(set(r["tokens"])-tokens) for r in rows),
                    unauthorized_unique_markers=len(found-tokens),reference_markers=len(g),
                    reference_marker_recall=len(found&g)/len(g) if g else None,
                    corpus_marker_recall=len(found&tokens)/len(tokens)))
        details[role]={"reference_diagnostics":rd,"reference_artifacts":ref}
    (out/"artifact_details.json").write_text(json.dumps({"global_diagnostics":diag,"global_artifacts":all_art,"roles":details},indent=2))
    pd.DataFrame(results).to_csv(out/"artifact_summary.csv",index=False)
    (out/"audit_meta.json").write_text(json.dumps({"audit_seconds":time.perf_counter()-start,"global_diagnostics":diag,"scope":"artifact marker exposure, not query leakage"},indent=2))
    print(pd.DataFrame(results).to_string(index=False))
if __name__=="__main__":main()
