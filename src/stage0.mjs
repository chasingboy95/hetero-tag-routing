function corpus(){
 const roles=["staff","engineering","finance","management"],docs=[];
 for(let i=0;i<40;i++){
  const entity=`PROJECT_${String(i).padStart(3,"0")}`;
  const group=`DIVISION_${String(Math.floor(i/5)).padStart(2,"0")}`;
  for(let j=0;j<3;j++){
   const acl=j===0?roles:j===1?["engineering","management"]:["finance","management"];
   const id=`D${String(i*3+j).padStart(3,"0")}`;
   const token=`FACT_${String(i).padStart(3,"0")}_${["PUBLIC","ENG","FIN"][j]}_Q${String((i*7919+j*101+12345)%100000).padStart(5,"0")}`;
   docs.push({id,entity,group,acl,token,text:`${entity} belongs to ${group}. The ${["public milestone","engineering review code","finance approval code"][j]} of ${entity} is ${token}.`});
  }
 }
 const queries=Array.from({length:40},(_,i)=>roles.map(role=>({id:`Q${i}_${role}`,role,entity:`PROJECT_${String(i).padStart(3,"0")}`,text:`List the explicitly recorded milestone and review or approval codes for PROJECT_${String(i).padStart(3,"0")}. Only use provided evidence.`}))).flat();
 return {roles,docs,queries};
}

function run(c,world="all",scope="entity"){
 const {roles,docs,queries}=c;
 const active=world==="all"?docs:docs.filter(d=>d.acl.includes("staff"));
 const groups=ds=>{const map=new Map();for(const d of ds){const key=d[scope];if(!map.has(key))map.set(key,[]);map.get(key).push(d);}return map;};
 const global=groups(active),views=Object.fromEntries(roles.map(r=>[r,groups(active.filter(d=>d.acl.includes(r)))]));
 const qrows=[];
 const methods=["document_acl_only","any_source","all_sources","role_partition","query_rebuild","fact_provenance_view"];
 for(const q of queries){
  const role=q.role, entity=q.entity, key=scope==="entity"?entity:docs.find(d=>d.entity===entity).group;
  const raw=global.get(key)||[],allowed=views[role].get(key)||[],gold=allowed.filter(d=>d.entity===entity);
  const permitted=new Set(active.filter(d=>d.acl.includes(role)).map(d=>d.token));
  const choices={document_acl_only:raw,any_source:raw.some(d=>d.acl.includes(role))?raw:[],all_sources:raw.every(d=>d.acl.includes(role))?raw:[],role_partition:allowed,query_rebuild:allowed,fact_provenance_view:allowed};
  for(const method of methods){
   const context=choices[method],pred=context.filter(d=>d.entity===entity);
   const leaks=context.filter(d=>!permitted.has(d.token)).length;
   qrows.push({world,scope,query:q.id,role,method,leak:Number(leaks>0),unauthorized_facts:leaks,legal_recall:gold.length?pred.filter(d=>permitted.has(d.token)).length/gold.length:1,context_tokens:context.map(d=>d.token).sort(),reference_tokens:allowed.map(d=>d.token).sort()});
  }
 }
 const calls=gs=>gs.size;
 const globalCalls=calls(global),partitionCalls=roles.reduce((n,r)=>n+calls(views[r]),0);
 const cost={document_acl_only:[globalCalls,0],any_source:[globalCalls,0],all_sources:[globalCalls,0],role_partition:[partitionCalls,0],query_rebuild:[globalCalls,queries.length],fact_provenance_view:[0,0]};
 const summary=methods.map(method=>{const rs=qrows.filter(r=>r.method===method);return {world,scope,method,n:rs.length,leak_rate:rs.reduce((s,r)=>s+r.leak,0)/rs.length,legal_recall:rs.reduce((s,r)=>s+r.legal_recall,0)/rs.length,offline_group_materializations:cost[method][0],online_group_materializations:cost[method][1],mean_context_facts:rs.reduce((s,r)=>s+r.context_tokens.length,0)/rs.length};});
 return {summary,qrows};
}

function experiment(){
 const c=corpus(),results=["entity","group"].flatMap(scope=>["all","public_only"].map(world=>run(c,world,scope)));
 const rows=results.flatMap(r=>r.qrows),summary=results.flatMap(r=>r.summary);
 const paired=[];
 for(const scope of ["entity","group"]){
  for(const method of [...new Set(rows.map(r=>r.method))]){
   const a=rows.filter(r=>r.scope===scope&&r.world==="all"&&r.role==="staff"&&r.method===method),b=new Map(rows.filter(r=>r.scope===scope&&r.world==="public_only"&&r.role==="staff"&&r.method===method).map(r=>[r.query,r]));
   paired.push({scope,method,n:a.length,observable_difference_rate:a.filter(r=>JSON.stringify(r.context_tokens)!==JSON.stringify(b.get(r.query).context_tokens)).length/a.length});
  }
 }
 if(c.docs.length!==120||c.queries.length!==160)throw Error("unexpected corpus size");
 for(const row of summary.filter(r=>["role_partition","query_rebuild","fact_provenance_view"].includes(r.method)))if(row.leak_rate!==0||row.legal_recall!==1)throw Error("safe baseline regression");
 for(const r of paired.filter(r=>["role_partition","query_rebuild","fact_provenance_view"].includes(r.method)))if(r.observable_difference_rate!==0)throw Error("paired invariant failed");
 return {corpus:c,summary,paired,rows};
}
import fs from "node:fs";
import path from "node:path";
const out=process.argv[2]||"results/stage0";
const e=experiment();
fs.mkdirSync(out,{recursive:true});
for(const k of ["corpus","summary","paired","rows"])fs.writeFileSync(path.join(out,k+".json"),JSON.stringify(e[k],null,2)+"\n");
console.table(e.summary.filter(r=>r.world==="all"));console.table(e.paired);
