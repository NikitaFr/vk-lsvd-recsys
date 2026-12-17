"""Этап 8: сравнение фиксированных рекомендаций только на validation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .attractiveness import _manifest, _sha
from .attractiveness_experiment import load_ranked_neighbors
from .candidate_pool import baseline_neighbors
from .i2i import make_candidates
from .final_ranker import (
    _KEYS, _check, _catalog, _ratings, _disjoint, _files, _validate_candidates,
    _stage, _read_stage, _relative, _final_inside, _pool_ids, _parquet, _frame_hash, _check_scores, _run, _info,
)

_METHODS = ("popularity", "lightgcn", "rrf_unfiltered", "rrf_filtered",
            "relevance", "attractiveness", "final_catboost")
_REC = ["user_idx", "item_id", "rank", "score"]


def _popularity(users: np.ndarray, items: np.ndarray, h: pd.DataFrame) -> pd.DataFrame:
    p = h.loc[h.rating==1].groupby("item_id").size().reindex(items, fill_value=0).to_numpy()
    order = np.lexsort((items, -p))
    catalog, counts = items[order], p[order]
    watched = {u: g.item_id.to_numpy(copy=False) for u,g in h.groupby("user_idx", sort=False)}
    uid, iid, rank, scores = [], [], [], []
    for u in users:
        excluded = watched.get(u, np.empty(0, dtype=np.int64))
        # Достаточно первых 100+|history_u| позиций, дальше ни одна не войдёт в топ.
        bound = min(len(catalog), 100+len(excluded))
        good = ~np.isin(catalog[:bound], excluded)
        idx = np.flatnonzero(good)[:100]
        uid.append(np.full(len(idx),u,dtype=np.int32))
        iid.append(catalog[idx])
        rank.append(np.arange(1,len(idx)+1,dtype=np.int32))
        scores.append(counts[idx].astype(np.float64))
    if not len(users):
        return pd.DataFrame({k: pd.Series(dtype=t) for k,t in zip(_REC,("int32","int64","int32","float64"))})
    return pd.DataFrame(dict(user_idx=np.concatenate(uid),item_id=np.concatenate(iid),
                             rank=np.concatenate(rank),score=np.concatenate(scores)))


def _metrics(rec: pd.DataFrame, users: np.ndarray, items: np.ndarray,
             targets: pd.DataFrame, cold_items: np.ndarray, method: str) -> tuple[dict, pd.DataFrame]:
    # Сами ранги не меняются: неоценённая статья на позиции 1 занимает позицию 1.
    n = len(users)
    nt = np.bincount(targets.user_idx.to_numpy(), minlength=n)
    top = rec.loc[rec["rank"]<=10]
    sizes = np.bincount(top.user_idx.to_numpy(), minlength=n)
    hits = rec.merge(targets[_KEYS], on=_KEYS, how="inner", validate="one_to_one")
    hit10 = hits.loc[hits["rank"]<=10]
    nh = np.bincount(hit10.user_idx.to_numpy(), minlength=n)
    nh100 = np.bincount(hits.user_idx.to_numpy(), minlength=n)
    dcg = np.bincount(hit10.user_idx.to_numpy(), weights=1/np.log2(hit10["rank"].to_numpy()+1),
                      minlength=n)
    ideal = np.r_[0., np.cumsum(1/np.log2(np.arange(2,12,dtype=np.float64)))]
    idcg = ideal[np.minimum(10,nt)]
    def divide(x, y):
        return np.divide(x, y, out=np.full(n,np.nan), where=y>0)
    recall, ndcg, recall100 = divide(nh,nt), divide(dcg,idcg), divide(nh100,nt)
    cold_targets = int(targets.item_id.isin(cold_items).sum())
    cold_hits = int(hit10.item_id.isin(cold_items).sum())
    valid = nt > 0
    def mean_eval(x):
        return float(x[valid].mean()) if valid.any() else np.nan
    summary = dict(method=method, n_users=n, n_users_eval=int(valid.sum()),
        n_users_excluded=int((~valid).sum()), n_targets=int(nt.sum()), n_hits_10=int(nh.sum()),
        recall_at_10=mean_eval(recall), ndcg_at_10=mean_eval(ndcg),
        recall_at_100=mean_eval(recall100), mean_size_10=float(sizes.mean()) if n else np.nan,
        n_empty=int((sizes==0).sum()), n_short_10=int((sizes<10).sum()),
        catalog_coverage_10=float(top.item_id.nunique()/len(items)) if len(items) else np.nan,
        n_cold_targets=cold_targets, n_cold_hits_10=cold_hits,
        cold_hit_rate_10=cold_hits/cold_targets if cold_targets else np.nan)
    per = pd.DataFrame(dict(method=method,user_idx=users,n_targets=nt,n_recommended_10=sizes,
        n_hits_10=nh,n_hits_100=nh100,recall_at_10=recall,ndcg_at_10=ndcg,recall_at_100=recall100))
    return summary, per


def _compare(work_dir: Path, cache_dir: Path, pool_dir: Path, scores_dir: Path,
             prepared_dir: Path, ranked_dir: Path, gcn_path: Path, threads: int,
             force: bool) -> tuple[Path, dict]:
    import time
    start = time.monotonic()
    work, cache = work_dir, cache_dir
    shas = _files(work, ("users","items","history","train"))
    users, items = _catalog(work)
    h = _ratings(work,"history",users,items)
    t = _ratings(work,"train",users,items)
    _disjoint(h,t,"history/train")
    prepared = _read_stage(cache,prepared_dir,"prepare")
    _check(prepared["identity"]["shas"] == shas, "prepare устарел")
    cd = _final_inside(cache, prepared["info"]["candidates_dir"])
    cm = _read_stage(cache,cd,"candidates")
    _check(cm["key"] == prepared["identity"]["candidates_key"], "Несовместимый фиксированный набор")
    ranked = _read_stage(cache, ranked_dir, "score")
    _check(ranked["identity"]["prepare_key"] == prepared["key"], "score не соответствует prepare")
    scores = _manifest(scores_dir, "scores")
    _check_scores(scores, ranked["info"]["source_identity"])
    _check(scores["key"] == ranked["identity"]["scores_key"] and
           scores["blocks"] == ranked["identity"]["score_blocks"], "Изменились scores: повторите score_final")
    # Пул раздела 8 уже проверяется штатным baseline_neighbors; дополнительная
    # привязка к источнику раздела 9 — по identity сохранённых пар.
    # prepare содержит только ключ пар; score хранит source_identity. Для проверки
    # физического пула сохраняем его собственный манифест и сравниваем с fit.
    # pool_identity ожидает словарь pairs_manifest с identity.
    pool_identity = prepared["info"].get("pool_identity")
    _check(pool_identity is not None, "В prepare нет идентичности пула; повторите prepare")
    pool_key,pool_sha = _pool_ids(pool_dir, {"identity":pool_identity})
    _check(pool_key == pool_identity["pool_key"] and pool_sha == pool_identity["pool_manifest_sha"],
           "Несовместимый пул для RRF")
    gcn = pd.read_parquet(gcn_path)
    gcn = _validate_candidates(gcn,users,items,h)
    common = {k:shas[k] for k in ("users","items","history")}
    ids = {
        "popularity": {},
        "lightgcn": {"gcn_sha":_frame_hash(gcn[_REC])},
        "rrf_unfiltered":{"pool_key":pool_key,"pool_sha":pool_sha},
        "rrf_filtered":{"candidates_key":cm["key"],"sha":cm["files"]["candidates.parquet"]},
        "relevance":{"scores_key":scores["key"],"blocks":scores["blocks"]},
        "attractiveness":{"scores_key":scores["key"],"blocks":scores["blocks"]},
        "final_catboost":{"ranked_key":ranked["key"],"sha":ranked["files"]["ranked.parquet"]},
    }
    refs = {}
    hits_cache = {}
    for method in _METHODS:
        def build(d: Path):
            if method == "popularity":
                rec = _popularity(users,items,h)
            elif method == "lightgcn":
                rec = gcn
            elif method == "rrf_filtered":
                rec = pd.read_parquet(cd/"candidates.parquet")
            elif method == "final_catboost":
                rec = pd.read_parquet(ranked_dir/"ranked.parquet")
            else:
                neighbors = (baseline_neighbors(pool_dir,k=100,limit=100) if method=="rrf_unfiltered"
                             else load_ranked_neighbors(scores_dir,order=method))
                rec = make_candidates(h,neighbors,m=100)
                del neighbors
            rec = _validate_candidates(rec,users,items,h)[_REC]
            _parquet(d/"recommendations.parquet",rec)
            return ["recommendations.parquet"],{"n_pairs":len(rec)}
        d,m,hit = _stage(cache,"recommendations",dict(common,method=method,**ids[method]),force,build)
        refs[method] = {"directory":_relative(cache,d),"key":m["key"],
                        "sha":m["files"]["recommendations.parquet"]}
        hits_cache[method] = hit
    # Только здесь открываем validation. Все семь выдач уже зафиксированы.
    validation_sha = _files(work,("validation",))["validation"]
    identity = {"recommendations":refs,"validation_sha":validation_sha,
                "history_sha":shas["history"],"train_sha":shas["train"],
                "users_sha":shas["users"],"items_sha":shas["items"],"k":10,"m":100}
    def metrics_build(d: Path):
        v = _ratings(work,"validation",users,items)
        _disjoint(h,v,"history/validation")
        _disjoint(t,v,"train/validation")
        targets = v.loc[v.rating==1,_KEYS]
        positive = h.loc[h.rating==1,"item_id"].unique()
        cold = np.setdiff1d(items,positive)
        records, frames = [],[]
        fixed = final = None
        for method in _METHODS:
            rec = pd.read_parquet(_final_inside(cache,refs[method]["directory"])/"recommendations.parquet")
            s,p = _metrics(rec,users,items,targets,cold,method)
            records.append(s)
            frames.append(p)
            if method == "rrf_filtered":
                fixed = rec[_KEYS].sort_values(_KEYS).reset_index(drop=True)
            elif method == "final_catboost":
                final = rec[_KEYS].sort_values(_KEYS).reset_index(drop=True)
        _check(fixed.equals(final), "Состав top-100 изменился для final_catboost")
        per = pd.concat(frames,ignore_index=True)
        h0 = per.loc[per.method=="rrf_filtered","n_hits_100"].to_numpy()
        h1 = per.loc[per.method=="final_catboost","n_hits_100"].to_numpy()
        _check(np.array_equal(h0,h1), "Изменились попадания в top-100")
        summary = pd.DataFrame(records)
        base = summary.loc[summary.method=="rrf_filtered"].iloc[0]
        summary["delta_ndcg_vs_rrf_filtered"] = summary.ndcg_at_10-base.ndcg_at_10
        summary["delta_recall_pp_vs_rrf_filtered"] = (summary.recall_at_10-base.recall_at_10)*100
        _parquet(d/"summary.parquet",summary)
        _parquet(d/"per_user.parquet",per)
        return ["summary.parquet","per_user.parquet"],{"n_users":len(users),"n_targets":len(targets),
            "n_methods":len(_METHODS),"recommendations":refs}
    d,m,hit = _stage(cache,"comparison",identity,force,metrics_build)
    return d,dict(_info(m,hit,start),recommendation_cache_hits=hits_cache)


def compare_final(work_dir: Path, cache_dir: Path, pool_dir: Path, scores_dir: Path,
                  prepared_dir: Path, ranked_dir: Path, gcn_candidates: pd.DataFrame, *,
                  threads: int=2, force: bool=False) -> tuple[pd.DataFrame,pd.DataFrame,Path]:
    """Сохранить семь выдач, затем оценить их по всем положительным целям validation."""
    args = {k:v for k,v in locals().items() if k!="gcn_candidates"}
    d,_ = _run("compare",args,gcn_candidates)
    return pd.read_parquet(d/"summary.parquet",use_threads=False),pd.read_parquet(d/"per_user.parquet",use_threads=False),d


def _comparison(comparison_dir: Path, *, verify_metrics: bool = True) -> tuple[Path,dict]:
    d = Path(comparison_dir).resolve()
    # CACHE/final_ranker/comparison/<key>
    _check(d.parent.name=="comparison" and d.parent.parent.name=="final_ranker",
           "Ожидается каталог comparison, возвращённый compare_final")
    cache = d.parents[2]
    return cache,_read_stage(cache,d,"comparison",verify_files=verify_metrics)


def load_recommendations(comparison_dir: Path, *, method: str) -> pd.DataFrame:
    """Прочитать зафиксированную выдачу выбранного метода без чтения оценок."""
    _check(method in _METHODS, f"Неизвестный метод {method!r}; допустимы {_METHODS}")
    cache,m = _comparison(comparison_dir,verify_metrics=False)
    ref = m["identity"]["recommendations"][method]
    d = _final_inside(cache,ref["directory"])
    rm = _read_stage(cache,d,"recommendations")
    _check(rm["key"]==ref["key"] and rm["files"]["recommendations.parquet"]==ref["sha"],
           "Выдача не соответствует сравнению")
    rec = pd.read_parquet(d/"recommendations.parquet")
    return rec[_REC]


def final_examples(work_dir: Path, comparison_dir: Path, *, n_users: int=3,
                   seed: int=42) -> pd.DataFrame:
    """Показать одинаковых пользователей до/после ранжирования: улучшение, равенство, ухудшение."""
    _check(isinstance(n_users,int) and n_users>=0,"n_users должен быть неотрицательным целым")
    work = Path(work_dir)
    _,m = _comparison(comparison_dir)
    for name in ("users","items","history","train","validation"):
        _check(_sha(work/f"{name}.parquet")==m["identity"][f"{name}_sha"],
               f"Изменился {name}: сначала повторите compare_final")
    users,items = _catalog(work)
    v = _ratings(work,"validation",users,items)
    targets = v.loc[v.rating==1,_KEYS].assign(hit=True)
    pu = pd.read_parquet(Path(comparison_dir)/"per_user.parquet")
    methods = ["rrf_filtered","final_catboost"]
    wide = pu.loc[pu.method.isin(methods)].pivot(index="user_idx",columns="method",values="ndcg_at_10").dropna()
    diff = wide.final_catboost-wide.rrf_filtered
    rng = np.random.default_rng(seed)
    chosen = []
    for condition in (diff>1e-12,diff.abs()<=1e-12,diff< -1e-12):
        arr = diff.index[condition].to_numpy()
        if len(arr) and len(chosen)<n_users:
            chosen.append(int(rng.choice(arr)))
    remaining = np.setdiff1d(diff.index.to_numpy(),np.asarray(chosen,dtype=np.int64))
    if len(chosen)<n_users and len(remaining):
        chosen.extend(rng.choice(remaining,size=min(len(remaining),n_users-len(chosen)),replace=False).tolist())
    title = pd.read_parquet(work/"items.parquet",columns=["item_id","title"])
    frames = []
    for method in methods:
        rec = load_recommendations(comparison_dir,method=method)
        rec = rec.loc[rec.user_idx.isin(chosen)&(rec["rank"]<=10)].copy()
        rec = rec.merge(title,on="item_id",how="left",validate="many_to_one")
        rec = rec.merge(targets,on=_KEYS,how="left",validate="one_to_one")
        rec["hit"] = rec["hit"].eq(True)
        rec["method"] = method
        rec = rec.merge(pu.loc[pu.method==method,["user_idx","ndcg_at_10"]],on="user_idx",how="left")
        # Пустые списки сохраняются как явная строка без ID и ранга.
        missing = [u for u in chosen if u not in set(rec.user_idx)]
        rec["item_id"] = rec.item_id.astype("Int64")
        rec["rank"] = rec["rank"].astype("Int32")
        if missing:
            extra = pd.DataFrame({"user_idx":np.asarray(missing,dtype=np.int32),"method":method,
                "item_id":pd.array([pd.NA]*len(missing),dtype="Int64"),
                "rank":pd.array([pd.NA]*len(missing),dtype="Int32"),
                "title":None,"score":np.nan,"hit":False,"ndcg_at_10":0.0})
            rec = pd.concat([rec,extra],ignore_index=True)
        frames.append(rec)
    result = pd.concat(frames,ignore_index=True)
    result["delta_ndcg"] = result.user_idx.map(diff)
    return result[["user_idx","method","rank","item_id","title","score","hit","ndcg_at_10","delta_ndcg"]].sort_values(
        ["user_idx","method","rank"],kind="stable").reset_index(drop=True)
