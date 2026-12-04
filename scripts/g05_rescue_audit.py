"""CPU-only rescue audit; no fitting or test-label tuning."""
import argparse, ast, csv, json, itertools
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",default="results/g05_full/DBLP/screen")
    p.add_argument("--out",default="results/g05_rescue/DBLP")
    a=p.parse_args(); root=Path(a.input); out=Path(a.out)
    meta=json.loads((root/"meta.json").read_text()); seeds=meta["seeds"]
    full=tuple(range(len(meta["groups"]))); masks=[tuple(i for i in full if i!=r) for r in full]
    ids=y=None; errors=[]; rescues=[]; details=[]; summary=[]; pairs=[]
    for masked in (0,1):
        E=[]; R=[]
        for s in seeds:
            with np.load(root/f"coupled_{masked}_{s}.npz",allow_pickle=False) as f:
                order=np.argsort(f["test_ids"]); ii=f["test_ids"][order]; yy=f["y"][order]
                if ids is None: ids,y=ii,yy
                if not(np.array_equal(ids,ii) and np.array_equal(y,yy)) or len(np.unique(ii))!=len(ii): raise ValueError("ID/label mismatch")
                m=[tuple(ast.literal_eval(str(v))) for v in f["masks"]]; z=f["logits"][:,order]
                if not np.isfinite(z).all(): raise ValueError("Nonfinite logits")
                c=(z.argmax(-1)==y) if y.ndim==1 else ((z>=0)==y).all(-1)
                e=~c[m.index(full)]; r=np.stack([e&c[m.index(k)] for k in masks])
                E.append(e); R.append(r)
                for j,v in enumerate(ids): details.append(dict(masked=masked,seed=s,node=int(v),error=int(e[j]),rescue=int(r[:,j].any()),relations=";".join(map(str,np.flatnonzero(r[:,j])))))
        E=np.stack(E); R=np.stack(R); U=R.any(1); errors.extend(E); rescues.extend(R)
        for i,j in itertools.combinations(range(len(seeds)),2):
            for name,B in [("full_error",E),("any_loro_rescue",U)]:
                union=(B[i]|B[j]).sum(); pairs.append(dict(masked=masked,kind=name,seed_a=seeds[i],seed_b=seeds[j],intersection=int((B[i]&B[j]).sum()),union=int(union),jaccard=float((B[i]&B[j]).sum()/union) if union else None))
        stable_e=E.all(0); stable_u=U.all(0); same_r=R.all(0).any(0)
        summary.append(dict(masked=masked,error_sizes=E.sum(1).tolist(),rescue_sizes=U.sum(1).tolist(),stable_errors=int(stable_e.sum()),stable_any_rescue=int(stable_u.sum()),stable_same_relation=int(same_r.sum()),stable_rescue_without_common_relation=int((stable_u&~same_r).sum()),rescue_support_hist=np.bincount(U.sum(0),minlength=len(seeds)+1).tolist(),error_support_hist=np.bincount(E.sum(0),minlength=len(seeds)+1).tolist(),stable_error_rescue_fraction=float(stable_u.sum()/stable_e.sum()) if stable_e.any() else None))
    E=np.stack(errors); R=np.stack(rescues); U=R.any(1)
    summary.append(dict(masked="both",stable_errors=int(E.all(0).sum()),stable_any_rescue=int(U.all(0).sum()),stable_same_relation=int(R.all(0).any(0).sum()),stable_rescue_without_common_relation=int((U.all(0)&~R.all(0).any(0)).sum())))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [("nodes",details),("pairs",pairs)]:
        with (out/(name+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
