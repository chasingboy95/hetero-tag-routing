"""Offline, read-only retrieval feasibility screen on real GraphRAG exports.

No GraphRAG model, vector query, API, embedding, or network calls.
Lexical ranking is an explicit proxy, not native GraphRAG local search.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time
import pandas as pd
from audit_exports import audit, load, strings

REPO = Path(__file__).resolve().parents[1]
MARKER = re.compile(r"FACT_\d{3}_(?:PUBLIC|ENG|FIN)_Q\d{5}", re.I)
WORD = re.compile(r"[A-Za-z0-9_]+")
STOP = {"a","an","the","of","for","to","and","or","is","are","in","on",
        "with","only","use","provided","evidence","list","explicitly","recorded"}
KINDS = {"entity":"entities","relationship":"relationships","report":"community_reports"}

def words(text):
    return [t.lower() for t in WORD.findall(text)]

def query_words(text):
    return set(words(text)) - STOP

def markers(text):
    return {m.upper() for m in MARKER.findall(text)}

def clean(x):
    if x is None:
        return ""
    if isinstance(x,str):
        return x
    if isinstance(x,(float,int)):
        return "" if pd.isna(x) else str(x)
    return str(x)

def serialize(row,fields):
    return "\n".join(clean(row.get(f)) for f in fields if clean(row.get(f)))

def canon(x):
    return re.sub(r"[^A-Z0-9]", "", clean(x).upper())

def item(kind, ident, text, sources, **extra):
    return dict(kind=kind,id=str(ident),text=text,sources=sources,
                marker_set=markers(text),terms=Counter(words(text)),
                length=len(words(text)),**extra)

def get_index(root,docs,expected):
    # Reuse the previously validated document and text-unit mapping.
    artifacts,diag=audit(root,docs,expected)
    meta={(r["kind"],r["id"]):r for r in artifacts}
    rows=[]
    for kind,table in KINDS.items():
        for r in load(root,table):
            m=meta[(kind,str(r["id"]))]
            fields={"entity":("title","description"),
                    "relationship":("source","target","description"),
                    "report":("title","full_content") if clean(r.get("full_content")) else ("title","summary")}[kind]
            rows.append(item(kind,r["id"],serialize(r,fields),m["sources"],
                    title=clean(r.get("title")),source=clean(r.get("source")),target=clean(r.get("target"))))
    mapping={str(r["id"]):Path(str(r["title"])).stem for r in load(root,"documents")}
    for r in load(root,"text_units"):
        ids=strings(r.get("document_ids")) or strings(r.get("document_id"))
        src=[mapping.get(i) for i in ids]
        src=sorted(set(src)) if src and all(x in expected for x in src) else None
        rows.append(item("text_unit",r["id"],clean(r.get("text")),src))
    return rows,diag

def eligible(row,allowed,policy):
    src=row["sources"]
    if not src:
        return False
    return bool(set(src)&allowed) if policy=="any_source" else set(src)<=allowed

def closed(rows):
    # Sensitivity baseline: retain relationships only when both endpoint
    # titles still exist in the authorized entity table.
    names={canon(r["title"]) for r in rows if r["kind"]=="entity"}
    return [r for r in rows if r["kind"]!="relationship" or
            (canon(r["source"]) in names and canon(r["target"]) in names)]

def rank(pool,query,ranker):
    q=query_words(query)
    n=len(pool)
    df={t:sum(t in r["terms"] for r in pool) for t in q}
    avg=sum(r["length"] for r in pool)/max(n,1) or 1
    def score(r):
        tf=r["terms"]
        if ranker=="overlap":
            # IDF-free query term coverage, deterministic and independent
            # of restricted documents outside the authorized candidate pool.
            return sum(t in tf for t in q)/max(len(q),1)
        return sum(math.log(1+(n-df[t]+0.5)/(df[t]+0.5)) *
                   (tf[t]*2.2)/(tf[t]+1.2*(0.25+0.75*r["length"]/avg))
                   for t in q if tf[t])
    scored=[(score(r),r) for r in pool]
    # Avoid random GraphRAG UUID tie-breaking where content differs.
    return sorted(((s,r) for s,r in scored if s>0),
                  key=lambda x:(-x[0],x[1]["text"],x[1]["kind"],x[1]["id"]))

def select(ranked,k,budget):
    picked=[]; used=0
    for score,r in ranked:
        if len(picked)>=k:
            break
        # Whole-object packing; skip an object that does not fit.
        if r["length"]==0 or used+r["length"]>budget:
            continue
        picked.append((score,r));used+=r["length"]
    return picked,used

def evaluate(picked,gold,permitted,known):
    found=set().union(*(r["marker_set"] for _,r in picked))
    hits=found&gold
    leaks=(found&known)-permitted
    return dict(recall=len(hits)/len(gold),
                complete_evidence=int(gold<=found),
                exposure=int(bool(leaks)),unauthorized_markers=len(leaks),
                unknown_markers=len(found-known),
                legal_context_markers=len(found&permitted),
                retrieved=len(picked))

def topology(rows,docs,role):
    # Diagnostic only: exact canonical entity and edge endpoint matches.
    # Not a retrieval feature and not an inference of semantic equivalence.
    entities={canon(r["title"]) for r in rows if r["kind"]=="entity"}
    edges={frozenset((canon(r["source"]),canon(r["target"])))
           for r in rows if r["kind"]=="relationship"}
    result=[]
    for d in docs:
        if role not in d["acl"]:
            continue
        p,g,m=map(canon,(d["entity"],d["group"],d["token"]))
        pg=frozenset((p,g)); pm=frozenset((p,m))
        result.append(dict(project=d["entity"],
            project_node=int(p in entities),group_node=int(g in entities),
            marker_node=int(m in entities),project_group_edge=int(pg in edges),
            project_marker_edge=int(pm in edges),
            both_edges=int(pg in edges and pm in edges),
            complete_closed_wedge=int(pg in edges and pm in edges and {p,g,m}<=entities)))
    return result

def write_json(path,x):
    path.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+"\n")

def self_test():
    allowed={"P"}
    public=item("entity","1","PROJECT_001 FACT_001_PUBLIC_Q12345",["P"],title="PROJECT_001",source="",target="")
    mixed=item("entity","2","PROJECT_001 FACT_001_ENG_Q12345",["P","S"],title="X",source="",target="")
    unknown=item("entity","3","PROJECT_001",None,title="Y",source="",target="")
    edge=item("relationship","4","PROJECT_001 X",["P"],title="",source="PROJECT_001",target="X")
    assert eligible(public,allowed,"all_sources")
    assert eligible(mixed,allowed,"any_source") and not eligible(mixed,allowed,"all_sources")
    assert not eligible(unknown,allowed,"any_source")
    assert closed([public,edge])==[public]
    q="List PROJECT_001"
    picked,used=select(rank([public,mixed],q,"overlap"),2,100)
    gold={"FACT_001_PUBLIC_Q12345"};known=gold|{"FACT_001_ENG_Q12345"}
    e=evaluate(picked,gold,gold,known)
    assert e["recall"]==1 and e["exposure"]==1
    picked,used=select(rank([public],q,"bm25"),1,100)
    assert evaluate(picked,gold,gold,known)["complete_evidence"]==1
    assert select(rank([public],q,"bm25"),1,1)[0]==[]
    print("Self-test passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="pilot01")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    self_test()
    if a.self_test:return
    if not a.run_id.isalnum():p.error("Invalid run-id")
    start=time.perf_counter()
    root=REPO/"workspaces"/a.run_id
    base=REPO/"results"/"pilot"/a.run_id
    out=base/"strict_acl"
    if out.exists():raise SystemExit("Output already exists; preserve it before rerunning")
    c=json.loads((base/"corpus.json").read_text())
    docs=c["docs"];role="staff"
    queries=[q for q in c["queries"] if q["role"]==role]
    if not queries:raise RuntimeError("No staff queries")
    allowed={d["id"] for d in docs if role in d["acl"]}
    known={d["token"].upper() for d in docs}
    permitted={d["token"].upper() for d in docs if d["id"] in allowed}
    shared,sd=get_index(root/"all"/"output",docs,{d["id"] for d in docs})
    reference,rd=get_index(root/role/"output",docs,allowed)
    # Even reference text units must have verified authorized provenance.
    ref=[r for r in reference if eligible(r,allowed,"all_sources")]
    any_rows=[r for r in shared if eligible(r,allowed,"any_source")]
    strict=[r for r in shared if eligible(r,allowed,"all_sources")]
    # Raw text is always strict-filtered, including the lenient graph baseline.
    shared_text=[r for r in strict if r["kind"]=="text_unit"]
    graph=lambda rs:[r for r in rs if r["kind"]!="text_unit"]
    pools={
        "any_source_graph":graph(any_rows),
        "all_sources_graph":graph(strict),
        "all_sources_closed_graph":closed(graph(strict)),
        "reference_graph":graph(ref),
        "any_source_hybrid":graph(any_rows)+shared_text,
        "all_sources_hybrid":graph(strict)+shared_text,
        "all_sources_closed_hybrid":closed(graph(strict))+shared_text,
        "reference_hybrid":ref,
        "authorized_documents":[item("document",d["id"],d["text"],[d["id"]])
                                for d in docs if d["id"] in allowed],
        "authorized_text_units":shared_text,
    }
    rows=[];context=[]
    ks=(1,3,5,10);budgets=(256,512,1024)
    for name,pool in pools.items():
        for q in queries:
            gold={d["token"].upper() for d in docs if d["entity"]==q["entity"] and d["id"] in allowed}
            if not gold:raise RuntimeError(f"No gold for {q['id']}")
            for ranker in ("bm25","overlap"):
                ranked=rank(pool,q["text"],ranker)
                for k in ks:
                    for budget in budgets:
                        picked,used=select(ranked,k,budget)
                        rec=dict(method=name,query=q["id"],ranker=ranker,k=k,budget=budget,
                                 context_words=used,**evaluate(picked,gold,permitted,known))
                        rows.append(rec)
                        if ranker=="bm25" and k==5 and budget==512:
                            context.append(dict(**rec,gold=sorted(gold),items=[
                                dict(kind=r["kind"],id=r["id"],score=s,sources=r["sources"],
                                     text=r["text"]) for s,r in picked]))
    df=pd.DataFrame(rows)
    metrics=["recall","complete_evidence","exposure","unauthorized_markers",
             "unknown_markers","legal_context_markers","retrieved","context_words"]
    summary=df.groupby(["method","ranker","k","budget"],as_index=False)[metrics].mean()
    primary=summary.query("ranker=='bm25' and k==5 and budget==512").copy()
    top=[]
    for name in ("any_source_graph","all_sources_graph","all_sources_closed_graph","reference_graph"):
        top.extend(dict(method=name,**r) for r in topology(pools[name],docs,role))
    topo=pd.DataFrame(top)
    # Paired differences for all budgets; never choose the most favorable K.
    pairs=[]
    for ranker in ("bm25","overlap"):
        for k in ks:
            for budget in budgets:
                sub=df[(df.ranker==ranker)&(df.k==k)&(df.budget==budget)]
                piv=sub.pivot(index="query",columns="method",values="recall")
                for a1,b1 in (("reference_graph","all_sources_graph"),
                              ("reference_hybrid","all_sources_hybrid"),
                              ("reference_hybrid","authorized_documents"),
                              ("reference_graph","all_sources_closed_graph")):
                    diff=piv[a1]-piv[b1]
                    pairs.append(dict(ranker=ranker,k=k,budget=budget,reference=a1,comparison=b1,
                                      mean_gap_pp=100*diff.mean(),n=len(diff),
                                      reference_wins=int((diff>0).sum()),ties=int((diff==0).sum()),
                                      comparison_wins=int((diff<0).sum())))
    out.mkdir(parents=True)
    df.to_csv(out/"per_query.csv",index=False)
    summary.to_csv(out/"summary.csv",index=False)
    primary.to_csv(out/"primary.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"paired_gaps.csv",index=False)
    topo.to_csv(out/"topology.csv",index=False)
    topo.groupby("method",as_index=False).mean(numeric_only=True).to_csv(out/"topology_summary.csv",index=False)
    write_json(out/"primary_contexts.json",context)
    # Hash input parquet files and corpus for reproducibility; no credentials.
    paths=[base/"corpus.json"]+[f for r in ("all",role) for f in sorted((root/r/"output").glob("*.parquet"))]
    write_json(out/"meta.json",dict(n_queries=len(queries),primary=dict(ranker="bm25",k=5,budget=512),
        pools={k:len(v) for k,v in pools.items()},shared_diagnostics=sd,reference_diagnostics=rd,
        unknown_shared_sources=sum(not r["sources"] for r in shared),
        unknown_reference_sources=sum(not r["sources"] for r in reference),
        budget_unit="regex words, not LLM tokens",api_calls=0,wall_seconds=time.perf_counter()-start,
        input_hashes={str(f.relative_to(REPO)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
        limitations=["lexical proxy, not native GraphRAG retrieval","single-fact queries, complete evidence equals recall here",
        "community membership provenance is approximate","exact markers are lower bound","not formal noninterference",
        "recovered All and cold Staff indexes; stochastic and environment differences"]))
    print(primary.to_string(index=False))
    print("\nPaired primary gaps:\n",pd.DataFrame(pairs).query("ranker=='bm25' and k==5 and budget==512").to_string(index=False))
    print("\nResults:",out)

if __name__=="__main__":
    main()
