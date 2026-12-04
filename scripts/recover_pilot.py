"""Resume the observed failure after create_communities, without repeating extraction.

Use original partial output as immutable backup. Recovery time is NOT cold cost.
"""
import json
from pathlib import Path
import shutil
import time
import pandas as pd
import yaml

REQUIRED = {
    "documents": {"id","title","text"},
    "text_units": {"id","text","document_ids","n_tokens"},
    "entities": {"id","title","description","text_unit_ids"},
    "relationships": {"id","source","target","description","text_unit_ids"},
    "communities": {"id","community","text_unit_ids"},
}
TAIL = ["create_final_text_units","create_community_reports","generate_text_embeddings"]

def recover_all(root,out,env,cli):
    w=root/"all"
    output=w/"output"
    backup=w/"output_before_recovery"
    done=out/"all_complete.json"
    if done.exists():
        raise SystemExit("All already complete; run --phase index")
    if backup.exists():
        raise SystemExit("Previous recovery attempted; inspect logs and preserved backup before retrying")
    log=out/"index_all.log"
    if not log.is_file():
        raise SystemExit("Original index log missing")
    content=log.read_text()
    if "Workflow complete: create_communities" not in content or "Starting workflow: create_final_text_units" not in content or "Workflow complete: create_final_text_units" in content:
        raise SystemExit("Failure does not match supported recovery boundary")
    if (output/"community_reports.parquet").exists() or (output/"lancedb").exists():
        raise SystemExit("Unexpected later artifacts; inspect manually")
    for name,cols in REQUIRED.items():
        table=pd.read_parquet(output/(name+".parquet"))
        if not cols.issubset(table.columns) or table.empty:
            raise RuntimeError(f"Invalid prerequisite: {name}; columns={list(table.columns)} rows={len(table)}")
        print(name,len(table),flush=True)
    shutil.copytree(output,backup)
    cfg=yaml.safe_load((w/"settings.yaml").read_text())
    cfg["workflows"]=TAIL
    recovery=w/"settings_recovery.yaml"
    recovery.write_text(yaml.safe_dump(cfg,sort_keys=False))
    start=time.perf_counter()
    cli(["index","--root",w,"--config",recovery,"--method","standard","--no-cache"],env,out/"recover_all.log")
    for name in [*REQUIRED,"community_reports"]:
        table=pd.read_parquet(output/(name+".parquet"))
        if table.empty:
            raise RuntimeError(f"Empty recovered table: {name}")
    units=pd.read_parquet(output/"text_units.parquet")
    if not {"entity_ids","relationship_ids","covariate_ids"}.issubset(units.columns):
        raise RuntimeError("Final text unit columns missing")
    if not (output/"lancedb").is_dir():
        raise RuntimeError("Vector store missing")
    info={"role":"all","cost_status":"recovered_partial_not_cold",
          "documents":len(list((w/"input").glob("*.txt"))),
          "wall_seconds":None,"recovery_seconds":time.perf_counter()-start,
          "output_bytes":sum(f.stat().st_size for f in output.rglob("*") if f.is_file())}
    done.write_text(json.dumps(info,indent=2))
    print(info,flush=True)
    print("Recovery complete. Run --phase index, then --phase audit. Full cold cost unknown.",flush=True)
