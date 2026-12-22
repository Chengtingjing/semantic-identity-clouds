"""Resumable E08 native RPG score/graph factorial and beam-budget matrix.

The --design-only mode is pure CPU and does not import torch or start a model.
Actual evaluation is authorized/started by the parent orchestration process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
# CLI-only BLAS limits are set before importing NumPy.  The evaluation protocol
# and GPU scorer are unchanged; resource limits are recorded per invocation.
if __name__ == "__main__":
    _thread_parser=argparse.ArgumentParser(add_help=False)
    _thread_parser.add_argument("--cpu-threads",type=int,default=3)
    _thread_args,_=_thread_parser.parse_known_args()
    for _name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[_name]=str(max(1,_thread_args.cpu_threads))
import numpy as np

from common import ROOT, CATEGORIES, SEEDS, sha256, write_json, progress, utc

EXPERIMENT = "E08"
POLICIES = ("transition", "context", "global", "support")
CONTROLS = POLICIES[1:]
PATHS = ("static", "score_only", "graph_only", "full")
SCALES = (0.5, 1.0, 2.0)
METRICS = ("ndcg@10", "recall@10")
PRIMARY_FAMILY = 56  # 4 categories * 2 metrics * (4 interactions + 3 full residuals)
MAX_LOOKS = 3
PHYSICAL_PER_CATEGORY = len(SCALES) * (1 + len(POLICIES) * 3)
TOTAL_CELLS = len(CATEGORIES) * PHYSICAL_PER_CATEGORY


def array_hash(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def label_scale(scale):
    return "b" + f"{scale:g}".replace(".","p")


def cell_name(scale, policy, path):
    return f"{label_scale(scale)}_{'shared' if path=='static' else policy}_{path}"


def physical_cells():
    cells=[]
    for scale in SCALES:
        cells.append((scale,"shared","static"))
    for policy in POLICIES:
        for scale in SCALES:
            for path in PATHS[1:]:
                cells.append((scale,policy,path))
    assert len(cells)==PHYSICAL_PER_CATEGORY
    return cells


def path_flags(path):
    return {"static":(False,False),"score_only":(True,False),
            "graph_only":(False,True),"full":(True,True)}[path]


def source_hashes():
    source=Path(__file__).resolve()
    return {p.name:sha256(p) for p in (source,source.with_name("rpg_audit.py"),source.with_name("common.py"))}


def freeze_check(expected):
    if source_hashes()!=expected:
        raise RuntimeError("E08 or shared source changed during execution; stop before mixing evidence versions")


def read_complete(folder, name, identity=None, verify_hash=True):
    meta_path=folder/(name+".json");raw_path=folder/(name+".npz")
    if not meta_path.exists() or not raw_path.exists():
        return None
    meta=json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("complete",False):
        return None
    if identity is not None and meta["identity"]!=identity:
        raise ValueError(f"Existing E08 cell provenance mismatch: {meta_path}")
    if verify_hash and sha256(raw_path)!=meta["npz_sha256"]:
        raise ValueError(f"Existing E08 cell raw hash mismatch: {raw_path}")
    return meta


def validate_vectors(vectors,n_items):
    users=np.asarray(vectors["user_id"]);targets=np.asarray(vectors["target_id"])
    pred=np.asarray(vectors["predictions"])
    if users.ndim!=1 or targets.shape!=users.shape or pred.shape!=(len(users),10):
        raise ValueError("Raw user/target/prediction shape mismatch")
    if ((targets<=0)|(targets>=n_items)).any() or ((pred<=0)|(pred>=n_items)).any():
        raise ValueError("Illegal target or predicted item ID")
    if np.any(np.diff(np.sort(pred,axis=1),axis=1)==0):
        raise ValueError("Duplicate output item within top10")
    hit=pred==targets[:,None]
    recomputed={"recall@10":hit.any(1).astype(float),
                "ndcg@10":(hit/np.log2(np.arange(1,11)+1)).sum(1)}
    for metric in METRICS:
        if not np.array_equal(np.asarray(vectors[metric]),recomputed[metric]):
            raise ValueError(f"Metric does not agree with prediction: {metric}")
    for key in ("visited","coordinate_evaluations","alternate_winning_top10_count"):
        a=np.asarray(vectors[key])
        if a.shape!=users.shape or (a<0).any() or not np.isfinite(a).all():
            raise ValueError(f"Illegal counter {key}")
    return dict(passed=True,prediction_metrics_recomputed=True,unique_output_items=True,
                users=int(len(users)),unique_users=int(np.unique(users).size),legal_item_ids=True)


def save_cell(folder,name,vectors,summary,identity,n_items):
    check=validate_vectors(vectors,n_items)
    folder.mkdir(parents=True,exist_ok=True)
    raw=folder/(name+".npz");part=folder/(name+".partial.npz")
    np.savez_compressed(part,**vectors);part.replace(raw)
    meta=dict(complete=True,identity=identity,summary=summary,raw_validation=check,
              npz_sha256=sha256(raw),created_utc=utc())
    write_json(folder/(name+".json"),meta)
    return meta


def scan_matrix(seed_root,frozen,verify_hash=False):
    rows=[];lookup={}
    for category in CATEGORIES:
        folder=seed_root/category
        for scale,policy,path in physical_cells():
            name=cell_name(scale,policy,path)
            meta=read_complete(folder,name,verify_hash=verify_hash)
            if meta is None:continue
            ident=meta["identity"]
            if ident.get("e08_source_hashes")!=frozen or ident.get("experiment")!=EXPERIMENT:
                raise ValueError(f"Existing matrix uses another source version: {folder/name}")
            if ident["category"]!=category or ident["beam_scale"]!=scale or ident["path"]!=path or ident["policy"]!=policy:
                raise ValueError(f"Cell label does not agree with identity: {folder/name}")
            row=dict(category=category,policy=policy,path=path,beam_scale=scale,
                     beam=ident["beam"],edges=ident["edges"],steps=ident["steps"],return_k=10,
                     cell=name,raw=str(folder/(name+".npz")),raw_sha256=meta["npz_sha256"],
                     **meta["summary"])
            rows.append(row);lookup[(category,scale,policy,path)]=row
    conceptual=[]
    for category in CATEGORIES:
        for scale in SCALES:
            for policy in POLICIES:
                for path in PATHS:
                    key=(category,scale,"shared" if path=="static" else policy,path)
                    if key in lookup:
                        conceptual.append(dict(**{**lookup[key],"policy":policy},shared_static=(path=="static")))
    matrix=dict(experiment=EXPERIMENT,physical_rows=rows,conceptual_rows=conceptual,
                completed_cells=len(rows),total_cells=TOTAL_CELLS,
                completed_conceptual_rows=len(conceptual),total_conceptual_rows=len(CATEGORIES)*len(SCALES)*len(POLICIES)*len(PATHS),
                percent=round(100*len(rows)/TOTAL_CELLS,3),complete=len(rows)==TOTAL_CELLS,
                static_reuse="one exact shared static physical cell per category/budget; explicitly referenced for all four policies",
                graph_and_logits_preparation_excluded_from_cell_percentage=True)
    write_json(seed_root/"matrix.json",matrix)
    return matrix


def update_progress(seed_root,frozen,phase,**extra):
    matrix=scan_matrix(seed_root,frozen)
    progress(EXPERIMENT,phase,matrix["completed_cells"],TOTAL_CELLS,
             seed=int(seed_root.name.replace("seed","")),matrix_percent=matrix["percent"],
             percentage_scope="completed validated evaluation cells; inference/preparation are separate phases",**extra)
    return matrix


def graph_for(audit,cloud,mask,frozen,torch,tag):
    """Reuse exact graph identities, not similarly named or approximate graphs."""
    freeze_check(frozen)
    cloud_hash=hashlib.sha256(cloud.tobytes()+mask.tobytes()).hexdigest()
    identity=dict(cloud_sha256=cloud_hash,checkpoint_sha256=audit.identity["checkpoint_sha256"],
                  edges=audit.cfg["edges"],reduction="max over valid coordinate pairs",algorithm="one-position exact factorization")
    folder=ROOT/"program/cache/graphs"/audit.category/f"seed{audit.seed}"
    key=None
    if folder.exists():
        for path in sorted(folder.glob("*.json")):
            try:record=json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError,UnicodeError):continue
            if record==identity and path.with_suffix(".npy").exists():
                key=path.stem;break
    reused=key is not None
    key=key or f"e08_{tag}_{cloud_hash[:16]}"
    graph=audit.graph(cloud,mask,key,EXPERIMENT+"/prepare/"+audit.category+"/"+tag)
    raw=folder/(key+".npy");meta=folder/(key+".json")
    check=np.load(raw,mmap_mode="r")
    if check.shape!=(audit.n,audit.cfg["edges"]) or not np.issubdtype(check.dtype,np.integer):
        raise ValueError("Cached graph shape/dtype mismatch")
    if np.any(check<0) or np.any(check>=audit.n):raise ValueError("Cached graph contains illegal IDs")
    receipt=dict(path=str(raw),sha256=sha256(raw),metadata_sha256=sha256(meta),
                 graph_cloud_mask_sha256=cloud_hash,exact_existing_cache_reused=reused)
    return graph,receipt


def load_analysis_vectors(folder,name):
    keys=("user_id","target_id",*METRICS,"visited","coordinate_evaluations")
    with np.load(folder/(name+".npz"),allow_pickle=False) as z:
        return {k:z[k] for k in keys}


def align(paths):
    ref=paths["static"]
    for path in PATHS[1:]:
        if not np.array_equal(ref["user_id"],paths[path]["user_id"]) or not np.array_equal(ref["target_id"],paths[path]["target_id"]):
            raise ValueError("Factorial cell user/target order mismatch")
    return ref["user_id"],ref["target_id"]


def interaction(paths,metric):
    return paths["full"][metric]-paths["score_only"][metric]-paths["graph_only"][metric]+paths["static"][metric]


def classify(ci):
    return "positive_separated" if ci[0]>0 else ("negative_separated" if ci[1]<0 else "directional_or_unresolved")


def paired_bootstrap(diff,users,samples,technical_id,primary):
    # Actual sampling unit is user; repeated queries, if introduced, stay clustered.
    unique,inv=np.unique(users,return_inverse=True)
    grouped=np.bincount(inv,weights=diff)/np.bincount(inv)
    values,counts=np.unique(grouped,return_counts=True)
    digest=hashlib.sha256(technical_id.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(digest[:8],"little"))
    distribution=np.empty(samples)
    batch=max(16,min(1000,6000000//max(1,len(values))))
    for start in range(0,samples,batch):
        end=min(samples,start+batch)
        weights=rng.multinomial(len(grouped),counts/len(grouped),size=end-start)
        distribution[start:end]=weights@values/len(grouped)
    ci95=np.quantile(distribution,[.025,.975]).tolist()
    alpha=.05/(PRIMARY_FAMILY*MAX_LOOKS)
    family_ci=np.quantile(distribution,[alpha/2,1-alpha/2]).tolist() if primary else None
    return dict(mean=float(grouped.mean()),users=int(len(unique)),queries=int(len(diff)),ci95=ci95,
                claim95=classify(ci95),primary_family=bool(primary),primary_family_ci=family_ci,
                claim_primary=classify(family_ci) if primary else "exploratory_no_primary_upgrade",
                bootstrap_samples=samples,technical_rng_id=technical_id,
                adjusted_alpha=alpha if primary else None,
                expected_bootstrap_draws_beyond_each_adjusted_bound=samples*alpha/2 if primary else None,
                conditional_on_checkpoint_seed=True)


def analyze_category(seed_root,category,seed,frozen,samples):
    folder=seed_root/category
    stats_folder=folder/"analysis";stats_folder.mkdir(parents=True,exist_ok=True)
    cells={cell_name(s,p,t):read_complete(folder,cell_name(s,p,t)) for s,p,t in physical_cells()}
    if any(meta is None for meta in cells.values()):
        return dict(category=category,complete=False,reason="missing evaluation cells")
    analysis_id=dict(source_hashes=frozen,seed=seed,category=category,bootstrap_samples=samples,
                     input_cell_sha256={name:meta["npz_sha256"] for name,meta in cells.items()},
                     primary_family_size=PRIMARY_FAMILY,maximum_looks=MAX_LOOKS)
    final=stats_folder/"summary.json"
    if final.exists():
        old=json.loads(final.read_text(encoding="utf-8"))
        if old["identity"]!=analysis_id:raise ValueError("Existing E08 analysis version/input mismatch")
        if old.get("complete"):
            for name,digest in old["artifact_sha256"].items():
                if sha256(stats_folder/name)!=digest:raise ValueError("Existing E08 derived artifact hash mismatch")
            return old
    contrast_rows=[];artifact_hashes={}
    for scale in SCALES:
        base=load_analysis_vectors(folder,cell_name(scale,"shared","static"))
        policy_paths={}
        for policy in POLICIES:
            paths={"static":base,**{p:load_analysis_vectors(folder,cell_name(scale,policy,p)) for p in PATHS[1:]}}
            users,targets=align(paths);policy_paths[policy]=paths
            raw={"user_id":users,"target_id":targets}
            rows=[]
            for metric in (*METRICS,"visited","coordinate_evaluations"):
                raw["interaction_"+metric]=interaction(paths,metric)
                for path in PATHS:raw[path+"_"+metric]=paths[path][metric]
                if metric in METRICS:
                    primary=scale==1.0
                    technical=f"E08|{seed}|{category}|{scale:g}|{policy}|interaction|{metric}"
                    row=dict(category=category,beam_scale=scale,policy=policy,kind="interaction",metric=metric,
                             **paired_bootstrap(raw["interaction_"+metric],users,samples,technical,primary))
                    rows.append(row);contrast_rows.append(row)
            name=f"interaction_{label_scale(scale)}_{policy}"
            np.savez_compressed(stats_folder/(name+".npz"),**raw)
            write_json(stats_folder/(name+".json"),dict(identity=analysis_id,contrasts=rows,formula="U11-U10-U01+U00"))
            for suffix in (".npz",".json"):artifact_hashes[name+suffix]=sha256(stats_folder/(name+suffix))
        signal=policy_paths["transition"]
        for null in CONTROLS:
            paths=policy_paths[null]
            users,targets=align(paths)
            if not np.array_equal(users,signal["static"]["user_id"]):raise ValueError("Policy user pairing mismatch")
            raw={"user_id":users,"target_id":targets};rows=[]
            for metric in (*METRICS,"visited","coordinate_evaluations"):
                for path in PATHS:
                    diff=signal[path][metric]-paths[path][metric]
                    raw[path+"_residual_"+metric]=diff
                    if metric in METRICS:
                        primary=(scale==1.0 and path=="full")
                        technical=f"E08|{seed}|{category}|{scale:g}|transition_minus_{null}|{path}|{metric}"
                        row=dict(category=category,beam_scale=scale,policy="transition",null=null,path=path,
                                 kind="matched_policy_residual",metric=metric,
                                 **paired_bootstrap(diff,users,samples,technical,primary))
                        rows.append(row);contrast_rows.append(row)
                raw["interaction_residual_"+metric]=interaction(signal,metric)-interaction(paths,metric)
                if metric in METRICS:
                    technical=f"E08|{seed}|{category}|{scale:g}|transition_minus_{null}|interaction|{metric}"
                    row=dict(category=category,beam_scale=scale,policy="transition",null=null,
                             kind="interaction_residual",metric=metric,
                             **paired_bootstrap(raw["interaction_residual_"+metric],users,samples,technical,False))
                    rows.append(row);contrast_rows.append(row)
            name=f"residual_{label_scale(scale)}_{null}"
            np.savez_compressed(stats_folder/(name+".npz"),**raw)
            write_json(stats_folder/(name+".json"),dict(identity=analysis_id,contrasts=rows,
                                                       comparison="transition minus predeclared null; all signs retained"))
            for suffix in (".npz",".json"):artifact_hashes[name+suffix]=sha256(stats_folder/(name+suffix))
    result=dict(identity=analysis_id,complete=True,contrasts=contrast_rows,artifact_sha256=artifact_hashes,
                formula="interaction = full-score_only-graph_only+static",
                primary_contrasts=sum(row["primary_family"] for row in contrast_rows),
                inference="paired users conditional on one frozen checkpoint seed; does not estimate training uncertainty",
                multiple_comparisons="native-budget interaction and full residual family: 56 cells globally, Bonferroni times at most 3 seed looks; other contrasts exploratory 95%",
                limitations=["bootstrap percentile family coverage approximate, finite tail Monte Carlo error",
                             "score-only uses static adjacency but score-dependent traversal may change candidate visits",
                             "interaction is outcome-scale nonadditivity, not a semantic/popularity causal percentage",
                             "beam scales change compute/visited work; top10 output stays fixed"])
    write_json(final,result)
    return result


def run(seed=2024,categories=None,bootstrap_samples=100000,cpu_threads=3):
    import torch
    from rpg_audit import FrozenRPG,evaluate_graph
    if cpu_threads<1:raise ValueError("CPU threads must be positive")
    torch.set_num_threads(cpu_threads);torch.backends.cuda.matmul.allow_tf32=False
    if bootstrap_samples<100000:raise ValueError("Require >=100000 resamples for prespecified primary adjusted tails")
    categories=categories or list(CATEGORIES)
    if len(set(categories))!=len(categories) or any(c not in CATEGORIES for c in categories):raise ValueError("Invalid categories")
    seed_root=ROOT/"results/E08"/f"seed{seed}";seed_root.mkdir(parents=True,exist_ok=True)
    frozen=source_hashes()
    snapshot=seed_root/"source_snapshot.py"
    if snapshot.exists() and sha256(snapshot)!=frozen[Path(__file__).name]:
        raise ValueError("Existing E08 source snapshot differs; preserve prior evidence instead of overwriting")
    if not snapshot.exists():shutil.copy2(__file__,snapshot)
    write_json(seed_root/"config.json",dict(seed=seed,categories_requested=categories,all_categories=list(CATEGORIES),
               policies=list(POLICIES),paths=list(PATHS),beam_scales=list(SCALES),maximum_coordinates=2,
               return_k=10,cpu_threads=cpu_threads,bootstrap_samples=bootstrap_samples,source_hashes=frozen,
               actual_training_seeds=[seed],maximum_seeds=3,no_test_tuning=True,
               physical_cells=TOTAL_CELLS,primary_family=PRIMARY_FAMILY,maximum_looks=MAX_LOOKS))
    update_progress(seed_root,frozen,"resuming")
    for category in categories:
        freeze_check(frozen)
        audit=FrozenRPG(category,seed)
        folder=seed_root/category;folder.mkdir(parents=True,exist_ok=True)
        update_progress(seed_root,frozen,"query_cache",category=category)
        logits,users,targets=audit.cache_logits("test",EXPERIMENT+"/prepare/"+category+"/logits")
        logits_path=ROOT/"program/cache/logits"/category/f"seed{seed}"/"test/token_logits.npy"
        input_hashes=dict(query_logits_sha256=sha256(logits_path),users_sha256=array_hash(users),targets_sha256=array_hash(targets))
        clouds,mask,build=audit.cloud_families(maximum=2)
        canonical=audit.base[:,None,:].copy();canonical_mask=np.ones((audit.n,1),bool);canonical_mask[0]=False
        cloud_record=dict(checkpoint_identity=audit.identity,source_hashes=frozen,construction=build,
                          array_sha256={**{p:array_hash(c) for p,c in clouds.items()},"mask":array_hash(mask)})
        old_cloud_meta=folder/"construction.json"
        if old_cloud_meta.exists():
            old=json.loads(old_cloud_meta.read_text(encoding="utf-8"))
            if old["array_sha256"]!=cloud_record["array_sha256"] or old["source_hashes"]!=frozen:
                raise ValueError("Existing E08 construction changed")
        else:
            np.savez_compressed(folder/"clouds.npz",base=audit.base,mask=mask,**clouds)
            write_json(old_cloud_meta,cloud_record)
        static_graph,static_receipt=graph_for(audit,canonical,canonical_mask,frozen,torch,"static")
        def evaluate_cell(scale,policy,path,score_cloud,score_mask,graph,graph_receipt):
            freeze_check(frozen)
            beam=max(10,int(audit.cfg["beams"]*scale))
            score_flag,graph_flag=path_flags(path)
            identity={**audit.identity,"experiment":EXPERIMENT,"policy":policy,"path":path,"beam_scale":scale,
                      "beam":beam,"edges":audit.cfg["edges"],"steps":audit.cfg["steps"],"return_k":10,
                      "score_cloud_enabled":score_flag,"cloud_graph_enabled":graph_flag,
                      "score_cloud_mask_sha256":hashlib.sha256(score_cloud.tobytes()+score_mask.tobytes()).hexdigest(),
                      "graph":{k:v for k,v in graph_receipt.items() if k!="exact_existing_cache_reused"},
                      "e08_source_hashes":frozen,**input_hashes,"no_test_tuning":True,
                      "random_initial_nodes_seed":seed,"scoring_mode":"max","penalty":0.0}
            name=cell_name(scale,policy,path)
            found=read_complete(folder,name,identity)
            if found is not None:
                print(f"E08 RESUME validated {category} {name}",flush=True)
                update_progress(seed_root,frozen,"matrix",category=category,last_cell=name,reused=True)
                return
            child=EXPERIMENT+"/cells/"+category+"/"+name
            update_progress(seed_root,frozen,"evaluation",category=category,current_cell=name,
                            current_cell_progress=str(ROOT/"results"/child/"progress.json"))
            torch.cuda.reset_peak_memory_stats()
            vectors,summary=evaluate_graph(audit,logits,users,targets,score_cloud,score_mask,graph,
                         mode="max",penalty=0.,experiment=child,label=name,seeds=seed,beam_scale=scale)
            summary.update(dict(budget_scope="beam-controlled native traversal; same edges/steps and top10 output; actual visited/coordinate work reported",
                                latency_scope="offline cached-query retrieval batches; excludes encoder, graph build and deployment serving",
                                torch_cpu_threads=cpu_threads,
                                score_only_candidate_note="static adjacency with score-dependent traversal" if path=="score_only" else None))
            save_cell(folder,name,vectors,summary,identity,audit.n)
            matrix=update_progress(seed_root,frozen,"matrix",category=category,last_cell=name,reused=False)
            print(f"E08 MATRIX {matrix['completed_cells']}/{TOTAL_CELLS} {matrix['percent']:.3f}% {category} {name}",flush=True)
        for scale in SCALES:
            evaluate_cell(scale,"shared","static",canonical,canonical_mask,static_graph,static_receipt)
        for policy in POLICIES:
            graph,receipt=graph_for(audit,clouds[policy],mask,frozen,torch,policy)
            for scale in SCALES:
                for path in PATHS[1:]:
                    score_flag,graph_flag=path_flags(path)
                    evaluate_cell(scale,policy,path,clouds[policy] if score_flag else canonical,
                                  mask if score_flag else canonical_mask,
                                  graph if graph_flag else static_graph,receipt if graph_flag else static_receipt)
            del graph;torch.cuda.empty_cache()
        del static_graph,audit,logits;torch.cuda.empty_cache()
        update_progress(seed_root,frozen,"paired_inference",category=category)
        analysis=analyze_category(seed_root,category,seed,frozen,bootstrap_samples)
        write_json(folder/"verification.json",dict(category=category,evaluation_cells=PHYSICAL_PER_CATEGORY,
                   evaluation_complete=True,analysis_complete=analysis["complete"],seed=seed,
                   no_test_tuning=True,training_uncertainty="conditional on one fixed checkpoint; not a training-seed CI"))
    matrix=scan_matrix(seed_root,frozen,verify_hash=True)
    analyses={c:json.loads((seed_root/c/"analysis/summary.json").read_text(encoding="utf-8"))
              for c in CATEGORIES if (seed_root/c/"analysis/summary.json").exists()}
    complete=matrix["complete"] and len(analyses)==len(CATEGORIES) and all(a["complete"] for a in analyses.values())
    verification=dict(experiment=EXPERIMENT,study_complete=complete,evaluation_matrix_complete=matrix["complete"],
                      completed_cells=matrix["completed_cells"],total_cells=TOTAL_CELLS,
                      complete_analysis_categories=list(analyses),seed=seed,random_seeds_used=[seed],maximum_seeds=3,
                      no_test_tuning=True,source_frozen=True,source_hashes=frozen,
                      primary_family_size=PRIMARY_FAMILY,maximum_looks=MAX_LOOKS,
                      acceptance="all four categories, all156 unique physical cells plus all paired analyses, valid raw/hash/identity receipts; signs are retained",
                      hypothesis_support="determined by actual paired residuals/interaction, not by matrix completion",
                      early_stop="on complete valid first-seed matrix, not on the first favorable cell",
                      created_utc=utc())
    write_json(seed_root/"verification.json",verification)
    lines=["# E08 Audit Summary","",
           f" {matrix['completed_cells']}/{TOTAL_CELLS} cell / {complete} seed={seed} ",
           " transition/context/global/support static cell 192 ",
           "interaction=full−score-only−graph-only+static ",
           " scale=0.5/1/2 beam edges/steps top10 compute ",
           "native 56 3 seed look / 95%CI ",
           " bootstrap checkpoint score-only ","",
           "| Category | Budget | Policy | Path | NDCG@10 | Recall@10 | Visited | Coordinate work |",
           "|---|---:|---|---|---:|---:|---:|---:|"]
    for row in matrix["physical_rows"]:
        lines.append(f"| {row['category']} | {row['beam_scale']:g} | {row['policy']} | {row['path']} | {row['ndcg@10']:.7f} | {row['recall@10']:.7f} | {row['mean_visited']:.2f} | {row['mean_coordinate_evaluations']:.2f} |")
    lines += [""," visited/work hash cell npz/json interaction matched residual /CI analysis "]
    (seed_root/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    update_progress(seed_root,frozen,"complete" if complete else "partial_categories",study_complete=complete)
    print(json.dumps(verification,ensure_ascii=False),flush=True)
    return verification


def numerical_fixture():
    # Independent arithmetic checks of the intended factor/interaction contract.
    u00=np.array([.1,.2,.0,.4]);u10=np.array([.3,.1,.0,.5]);u01=np.array([.2,.3,.1,.2]);u11=np.array([.7,.1,.0,.3])
    paths={p:{"ndcg@10":u} for p,u in zip(PATHS,(u00,u10,u01,u11))}
    actual=interaction(paths,"ndcg@10")
    assert np.allclose(actual,np.array([.3,-.1,-.1,.0]))
    assert path_flags("score_only")== (True,False) and path_flags("graph_only")== (False,True)
    assert len(set(cell_name(s,p,t) for s,p,t in physical_cells()))==39
    assert max(10,int(CATEGORIES['Beauty']['beams']*.5))==10
    assert max(10,int(CATEGORIES['Toys_and_Games']['beams']*.5))==100
    assert len(CATEGORIES)*len(SCALES)*len(POLICIES)*len(PATHS)==192 and TOTAL_CELLS==156
    # User clustering: four rows with two users must stay two independent units.
    report=paired_bootstrap(np.array([1.,-1.,.5,.5]),np.array(['a','a','b','b']),20000,"E08-implementation-fixture",False)
    assert report['users']==2 and report['queries']==4 and np.isclose(report['mean'],.25)
    predictions=np.tile(np.arange(1,11),(4,1));targets=np.array([3,11,8,1])
    hit=predictions==targets[:,None]
    raw=dict(user_id=np.array(['a','b','c','d']),target_id=targets,predictions=predictions,
             **{'ndcg@10':(hit/np.log2(np.arange(1,11)+1)).sum(1),'recall@10':hit.any(1).astype(float)},
             visited=np.full(4,20),coordinate_evaluations=np.full(4,40),alternate_winning_top10_count=np.zeros(4,dtype=int))
    assert validate_vectors(raw,12)['passed']
    corrupted={**raw,'ndcg@10':raw['ndcg@10']+.1}
    try:
        validate_vectors(corrupted,12)
    except ValueError:
        pass
    else:
        raise AssertionError('Metric corruption was accepted')
    return dict(passed=True,evidence_type="implementation fixture only; not measured RPG results",
                factorial_flags=True,negative_interaction_retained=True,user_clustering=True,
                prediction_metric_validation=True,corrupted_metric_rejected=True,
                unique_physical_cells=156,conceptual_path_rows=192,
                half_budget_beams=dict(Beauty=10,Toys_and_Games=100))


def write_design():
    design=dict(experiment=EXPERIMENT,status="runner_prepared_fixture_verified_not_started",
                performance_experiment_complete=False,ready=True,executable_fixture_verified=True,source_sha256=sha256(__file__),
                cli="python e08_paths.py --seed 2024 --cpu-threads 3 [--category Beauty ...]; omit --category for all four",
                categories=CATEGORIES,policies=list(POLICIES),maximum_coordinates=2,beam_scales=list(SCALES),
                paths={p:dict(score_cloud=s,graph_cloud=g) for p,(s,g) in ((p,path_flags(p)) for p in PATHS)},
                physical_cells=TOTAL_CELLS,conceptual_rows=192,return_k=10,cpu_threads_default=3,
                preparation="reuse exact frozen query-logit and canonical/cloud graph cache identities; never approximate a hash mismatch",
                concurrency="parent must avoid another active writer of the same category/seed logits or graph cache; completed caches can be read/reused",
                resume="each npz/json cell is atomic and complete only after raw prediction/metric checks; validate source/input/npz hashes before skipping",
                outputs="results/E08/seed{seed}/{category}/{cell}.npz/json; clouds/construction; analysis interaction and residual npz/json; global matrix/verification/results",
                primary_family=dict(size=PRIMARY_FAMILY,maximum_looks=3,alpha=.05,
                                    membership="native scale1: four policy interactions plus transition-vs-three-nulls full residuals, for four categories/two metrics",
                                    other_contrasts="exploratory95 CI; all signs retained; no test tuning"),
                interpretation="fixed-checkpoint path intervention; score-only fixes adjacency but selection/traversal can change; interaction is outcome nonadditivity, not semantic percentages",
                progress="global percentage = accepted physical evaluation cells /156; nested per-cell and preparation progress separate; full acceptance also requires all paired inference artifacts",
                acceptance="four categories complete39 cells each plus valid paired analyses; one completed seed can stop; no early favorable-cell cherry picking",
                fixture=numerical_fixture())
    write_json(ROOT/"results/E08/design.json",design)
    return design


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=SEEDS,default=2024)
    p.add_argument("--category",choices=list(CATEGORIES),action="append")
    p.add_argument("--bootstrap-samples",type=int,default=100000)
    p.add_argument("--cpu-threads",type=int,default=3)
    p.add_argument("--design-only",action="store_true")
    a=p.parse_args()
    if a.design_only:
        print(json.dumps(write_design(),ensure_ascii=False))
    else:
        run(a.seed,a.category,a.bootstrap_samples,a.cpu_threads)
