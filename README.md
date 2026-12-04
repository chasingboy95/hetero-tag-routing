# GraphRAG authorization consistency — feasibility audit

Previous SemanticRouted research is preserved at [archive/hetero-tag-routing-final-2026-12-04](https://github.com/chasingboy95/hetero-tag-routing/tree/archive/hetero-tag-routing-final-2026-12-04), commit 6beae5dcef6334508618068b081feb757de94294. No history rewritten.

## Stage 0 (no GPU, no dependencies)
```bash
node src/stage0.mjs
```
Deterministic controlled corpus and abstract baseline comparison. These are constructed counterexamples, not results from a real GraphRAG system. See [protocol](docs/PROTOCOL.md).

## Recommended low-cost pilot (Alibaba Model Studio)
Python 3.11 recommended. Preserve your tested root .env; never commit it.
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-pilot.txt
python scripts/pilot.py --phase run --run-id pilot01
```
The default run does two LiteLLM preflight calls (JSON chat, batch embedding), prepares 30 synthetic documents / 10 staff documents, builds both cold indexes and audits actual exported artifacts. It uses GraphRAG 2.7.0, no GPU, two concurrent requests, zero extra gleaning. Existing run directories are never overwritten; if indexing succeeded but audit failed, use --phase audit. If indexing failed and left partial output, use a fresh run-id. No automatic query costs.
Optional query probe (30 CLI queries; internal model calls can be greater):
```bash
python scripts/pilot.py --phase query --run-id pilot01 --limit 10
```
Results in results/pilot/pilot01: artifact_summary.csv, audit_meta.json, index_cost.csv, manifest.json. Preflight token usage recorded; index token usage not automatically summed; consult provider usage. Wall seconds and index bytes are measured, not billing estimates. Exact-marker artifact exposure is not proof of end-to-end leakage; native ACL filtering and second configuration still required. Do not commit raw provider logs.
 
## Stage 1 (full corpus, legacy manual workflow)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt graphrag
python scripts/prepare_workspaces.py
for role in all staff engineering finance management; do
  graphrag init --root "workspaces/$role"
done
```
Configure identical local/authorized model and embedding settings in each workspace per official docs; do not commit credentials. Ensure input/output directories match script conventions. Record installed version and config with secrets redacted; use fresh roots and independent caches. Indexing consumes model calls, so start with a small workspace if needed. 
```bash
bash scripts/index_workspaces.sh
python scripts/audit_exports.py
du -sh workspaces/*/output
```
Stage 1 reports artifact-level exact-marker exposure and reference marker recall, not end-to-end question leakage. The script has not been validated against actual generated parquet exports yet; schema mismatches fail explicitly. Optional paired query probe (30 model query calls by default):

```bash
python scripts/query_pairs.py --method local --limit 10
```

This uses unfiltered shared vs authorized-only indexes, with a same-reference repeat, not actual ACL-filtered native retrieval. Inspect raw stdout before interpreting exact marker counts. Second configuration/framework and actual ACL query enforcement remain required before making a research claim. No model or purifier implemented.

Cold index cost is recorded in index_wall_seconds.csv; provider token counts are not collected automatically. Do not commit secrets or provider logs.

## Recovery for pilot01 (failure at create_final_text_units)
Pin pandas 2.3.3 and numpy 1.26.4; remove incompatible leftover GraphRAG 3.x packages if using a mixed environment. Run pip check. Preserve original partial outputs.
```bash
python -m pip install -r requirements-pilot.txt
python scripts/pilot.py --phase recover --run-id pilot01
python scripts/pilot.py --phase index --run-id pilot01
python scripts/pilot.py --phase audit --run-id pilot01
```
Recovery uses the official 2.7.0 workflow selection, validates prerequisite tables and backs up partial outputs. Only the final three workflows are executed for All. Recovered All runtime is not a cold-build measurement; wall_seconds remains null. Staff uses a complete cold run. No cost ratio should be inferred from those two timings. The recovery script is source-reviewed, not tested against live pilot outputs.

## Offline strict ACL utility audit (pilot01)
Reuse completed All and Staff exports; no API key or model calls needed.
```bash
python scripts/strict_acl_audit.py --self-test
python scripts/strict_acl_audit.py --run-id pilot01
```
Outputs: results/pilot/pilot01/strict_acl/{primary.csv,paired_gaps.csv,summary.csv,per_query.csv,topology_summary.csv,topology.csv,primary_contexts.json,meta.json}. Primary screen BM25, K=5, 512 regex-word budget; sensitivity K=1,3,5,10 and budgets 256,512,1024 with IDF-free overlap ranking. Whole-object packing; no query-specific oracle used for ranking. Distinguish graph-only, graph+authorized text, and authorized raw documents. Strict closed-graph sensitivity additionally excludes edges whose endpoint entities are missing. This is an offline lexical proxy, not native GraphRAG query retrieval or an answer evaluation. No new method. Existing run outputs are not overwritten. Do not launch further paid experiments unless the primary and sensitivity results justify them.
