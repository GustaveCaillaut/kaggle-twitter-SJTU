#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_final_extra7_blends.py
À mettre à la racine du projet. Crée les blends 16-22 dans final_extra7/.
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd

SOURCE_SPECS = {
    "CAMU": {"label":"CAM_USER_Y11BAL_l256", "paths":[
        "user_transformer_campaign_v1/runs/CAM_USER_Y11BAL_l256/probabilities.csv",
        "laurent_user_pipeline_csv_v1/res_transormers/CAM_USER_Y11BAL_l256/probabilities.csv",
        "laurent_user_pipeline_csv_v1/res_transformers/CAM_USER_Y11BAL_l256/probabilities.csv"], "run_names":["CAM_USER_Y11BAL_l256"]},
    "TX11": {"label":"TXLMR_USER_Y11BAL_l256", "paths":["user_transformer_campaign_v1/runs/TXLMR_USER_Y11BAL_l256/probabilities.csv"], "run_names":["TXLMR_USER_Y11BAL_l256"]},
    "TX26": {"label":"TXLMR_USER_Y26_l256", "paths":["user_transformer_campaign_v1/runs/TXLMR_USER_Y26_l256/probabilities.csv"], "run_names":["TXLMR_USER_Y26_l256"]},
    "C12": {"label":"C12_catboost_stack_text", "paths":["campagne_laurent/downloaded_runs/C12_catboost_stack_text/probabilities.csv"], "run_names":["C12_catboost_stack_text"]},
    "C15": {"label":"C15_mlp_svd100", "paths":["campagne_laurent/downloaded_runs/C15_mlp_svd100/probabilities.csv"], "run_names":["C15_mlp_svd100"]},
}

BLENDS = [
    (16, "CAMU60_C12_20_C15_10_TX11_10", {"CAMU":0.60,"C12":0.20,"C15":0.10,"TX11":0.10}),
    (17, "CAMU65_C12_15_C15_10_TX11_10", {"CAMU":0.65,"C12":0.15,"C15":0.10,"TX11":0.10}),
    (18, "CAMU70_C12_15_C15_10_TX11_05", {"CAMU":0.70,"C12":0.15,"C15":0.10,"TX11":0.05}),
    (19, "CAMU65_C12_20_C15_10_TX26_05", {"CAMU":0.65,"C12":0.20,"C15":0.10,"TX26":0.05}),
    (20, "CAMU60_C12_20_C15_10_TX11_05_TX26_05", {"CAMU":0.60,"C12":0.20,"C15":0.10,"TX11":0.05,"TX26":0.05}),
    (21, "CAMU65_C12_25_C15_05_TX11_05", {"CAMU":0.65,"C12":0.25,"C15":0.05,"TX11":0.05}),
    (22, "CAMU60_C12_25_C15_10_TX11_05", {"CAMU":0.60,"C12":0.25,"C15":0.10,"TX11":0.05}),
]

PROBA_TEST = ["proba_final_deploy","proba_smooth","proba_blend","proba_influencer","proba_1","proba","probability","pred_proba","score","proba_raw"]
PROBA_OOF  = ["proba_final_deploy","proba_final_deploy_mean","proba_smooth","proba_user","proba_blend","proba_oof","oof_proba","proba","proba_1","proba_raw","pred_proba","score"]
Y_COLS = ["y_true","target","label","Label","y","Y"]

def ensure(p:Path): p.mkdir(parents=True, exist_ok=True); return p

def safe(s): return ''.join(c if c.isalnum() or c in '._-' else '_' for c in str(s))

def read_json(p:Path):
    try: return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    except Exception: return {}

def write_json(p:Path,obj): ensure(p.parent); p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')

def find_threshold(obj):
    if isinstance(obj,dict):
        for k in ["threshold","calibrated_threshold","deploy_threshold","threshold_smooth","best_threshold"]:
            if k in obj:
                try: return float(obj[k])
                except Exception: pass
        for v in obj.values():
            r=find_threshold(v)
            if r is not None: return r
    if isinstance(obj,list):
        for v in obj:
            r=find_threshold(v)
            if r is not None: return r
    return None

def choose_col(df, priority, role, path):
    for c in priority:
        if c in df.columns: return c
    nums=[c for c in df.columns if c not in {"ID","challenge_id","Prediction","Prediction_05","index","fold","user_key","row_key"} and pd.api.types.is_numeric_dtype(df[c])]
    if len(nums)==1: return nums[0]
    raise ValueError(f"Impossible de trouver colonne {role} dans {path}\nColonnes={list(df.columns)}\nNum={nums}")

def id_col(df,path):
    for c in ["ID","challenge_id","id"]:
        if c in df.columns: return c
    raise ValueError(f"Aucune colonne ID/challenge_id dans {path}")

def y_col(df):
    for c in Y_COLS:
        if c in df.columns: return c
    return None

def scan_probs(root,out_dir):
    res=[]
    for p in root.rglob('probabilities.csv'):
        if out_dir.resolve() in p.resolve().parents: continue
        if any(part in {'.git','__pycache__','.ipynb_checkpoints'} for part in p.parts): continue
        res.append(p)
    return sorted(res, key=lambda x:str(x))

def find_prob(root,out_dir,spec):
    for rel in spec.get('paths',[]):
        p=root/rel
        if p.exists(): return p
    probs=scan_probs(root,out_dir)
    for rn in spec.get('run_names',[]):
        hits=[p for p in probs if p.parent.name==rn]
        if hits: return sorted(hits,key=lambda x:len(str(x)))[0]
    for rn in spec.get('run_names',[]):
        hits=[p for p in probs if rn in str(p)]
        if hits: return sorted(hits,key=lambda x:len(str(x)))[0]
    raise FileNotFoundError(f"probabilities.csv introuvable pour {spec}")

def infer_threshold(prob_path,df):
    if 'threshold' in df.columns and df['threshold'].notna().any():
        try: return float(df['threshold'].dropna().iloc[0])
        except Exception: pass
    for name in ['result.json','blend_config.json','fusion_config.json','bundle.json','cv_results.json']:
        t=find_threshold(read_json(prob_path.parent/name))
        if t is not None: return t
    return 0.5

def find_oof(prob_path):
    for n in ['oof_predictions.csv','oof_user_predictions.csv','stack_oof_predictions.csv']:
        p=prob_path.parent/n
        if p.exists(): return p
    return None

def load_test(root,out_dir,key,spec):
    p=find_prob(root,out_dir,spec)
    df=pd.read_csv(p)
    ic=id_col(df,p); pc=choose_col(df,PROBA_TEST,'proba test',p)
    th=infer_threshold(p,df)
    out=pd.DataFrame({'ID_original':df[ic], 'ID_key':df[ic].astype(str), key:pd.to_numeric(df[pc],errors='raise').astype(float)})
    if out.ID_key.duplicated().any(): raise ValueError(f"IDs dupliqués dans {p}")
    info={'key':key,'label':spec.get('label',key),'probabilities_path':str(p),'id_col':ic,'proba_col':pc,'threshold':float(th),'n_test':int(len(out)),'proba_mean':float(out[key].mean()),'proba_min':float(out[key].min()),'proba_max':float(out[key].max())}
    return out, info

def load_oof(key,prob_path_str):
    prob_path=Path(prob_path_str); op=find_oof(prob_path)
    info={'key':key,'oof_available':False,'oof_path':None}
    if op is None: return None,{**info,'reason':'not_found'}
    try:
        df=pd.read_csv(op)
        yc=y_col(df)
        if yc is None: return None,{**info,'oof_path':str(op),'reason':'no_y_col'}
        pc=choose_col(df,PROBA_OOF,'proba OOF',op)
        if 'user_key' in df.columns:
            tmp=pd.DataFrame({'row_key':df['user_key'].astype(str),'y_true':df[yc].astype(float),key:pd.to_numeric(df[pc],errors='raise').astype(float)})
            out=tmp.groupby('row_key',sort=False).agg({'y_true':'mean',key:'mean'}).reset_index()
            out['y_true']=(out['y_true']>=0.5).astype(int); level='user_key'
        else:
            rk=df['index'].astype(str) if 'index' in df.columns else pd.Series(np.arange(len(df)).astype(str))
            out=pd.DataFrame({'row_key':rk,'y_true':df[yc].astype(int),key:pd.to_numeric(df[pc],errors='raise').astype(float)})
            level='row'
        if out.row_key.duplicated().any(): return None,{**info,'oof_path':str(op),'reason':'duplicate_row_key'}
        return out,{**info,'oof_available':True,'oof_path':str(op),'oof_level':level,'oof_y_col':yc,'oof_proba_col':pc,'n_oof':int(len(out)),'oof_mean':float(out[key].mean())}
    except Exception as e:
        return None,{**info,'oof_path':str(op),'reason':repr(e)}

def best_threshold(y,p):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    grid=np.unique(np.concatenate([np.linspace(0.30,0.70,801), np.quantile(p,np.linspace(0.001,0.999,400))]))
    bt=0.5; ba=float(((p>0.5).astype(int)==y).mean())
    for t in grid:
        a=float(((p>t).astype(int)==y).mean())
        if a>ba: ba=a; bt=float(t)
    return bt,ba

def make_blend(order,name,weights,test_sources,source_infos,oof_sources,out_dir):
    total=sum(weights.values()); weights={k:float(v)/total for k,v in weights.items()}
    first=next(iter(weights))
    test=test_sources[first][['ID_original','ID_key',first]].copy()
    for k in weights:
        if k==first: continue
        test=test.merge(test_sources[k][['ID_key',k]],on='ID_key',how='left',validate='one_to_one')
        if test[k].isna().any(): raise ValueError(f"{name}: proba manquante pour {k}")
    ptest=np.zeros(len(test),dtype=float)
    for k,w in weights.items(): ptest += w*test[k].to_numpy(float)
    th=float(sum(weights[k]*source_infos[k]['threshold'] for k in weights)); method='weighted_source_threshold'; oacc=None; oacc05=None; noof=None
    if all(oof_sources.get(k) is not None for k in weights):
        base=oof_sources[first][['row_key','y_true',first]].copy(); ok=True
        for k in weights:
            if k==first: continue
            base=base.merge(oof_sources[k][['row_key','y_true',k]],on='row_key',how='inner',suffixes=('',f'__{k}'))
            yc=f'y_true__{k}'
            if yc in base.columns:
                if not (base['y_true']==base[yc]).all(): ok=False; break
                base=base.drop(columns=[yc])
        if ok and len(base)>0:
            poof=np.zeros(len(base),dtype=float)
            for k,w in weights.items(): poof += w*base[k].to_numpy(float)
            th,oacc=best_threshold(base.y_true.to_numpy(int),poof)
            oacc05=float(((poof>0.5).astype(int)==base.y_true.to_numpy(int)).mean())
            noof=int(len(base)); method='oof_user_calibrated_blend'
    pred=(ptest>th).astype(int)
    run_name=f'{order:02d}_{name}'; run_dir=ensure(out_dir/'runs'/run_name)
    prob=pd.DataFrame({'ID':test['ID_original'],'proba_blend':ptest,'threshold':th,'Prediction':pred})
    for k,w in weights.items():
        prob[f'src__{k}']=test[k].to_numpy(float); prob[f'weight__{k}']=w
    prob.to_csv(run_dir/'probabilities.csv',index=False)
    prob[['ID','Prediction']].to_csv(run_dir/'submission.csv',index=False)
    cfg={'order':order,'run_name':run_name,'blend_name':name,'weights':weights,'threshold':float(th),'threshold_method':method,'oof_acc':oacc,'oof_acc_05':oacc05,'n_oof':noof,'test_positive_rate':float(pred.mean()),'test_proba_mean':float(ptest.mean()),'test_proba_min':float(ptest.min()),'test_proba_max':float(ptest.max()),'sources':{k:source_infos[k] for k in weights}}
    write_json(run_dir/'blend_config.json',cfg)
    return {'order':order,'run_name':run_name,'blend_name':name,'run_dir':str(run_dir),'submission':str(run_dir/'submission.csv'),'weights':json.dumps(weights,ensure_ascii=False),'threshold':float(th),'threshold_method':method,'oof_acc':oacc,'oof_acc_05':oacc05,'n_oof':noof,'test_positive_rate':float(pred.mean()),'test_proba_mean':float(ptest.mean())}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); ap.add_argument('--out-dir',default='final_extra7'); ap.add_argument('--clean',action='store_true'); args=ap.parse_args()
    root=Path(args.root).resolve(); out_dir=(root/args.out_dir).resolve()
    if args.clean and out_dir.exists(): shutil.rmtree(out_dir)
    ensure(out_dir); ensure(out_dir/'inputs')
    needed=sorted({k for _,_,w in BLENDS for k in w})
    print('='*100); print('[make_final_extra7_blends]'); print('root   =',root); print('out_dir=',out_dir); print('needed =',needed); print('='*100)
    test_sources={}; source_infos={}; oof_sources={}; oof_infos={}
    for k in needed:
        spec=SOURCE_SPECS[k]
        print(f'\n[source] {k} ({spec["label"]})')
        tdf,info=load_test(root,out_dir,k,spec); test_sources[k]=tdf; source_infos[k]=info
        pp=Path(info['probabilities_path']); dst=out_dir/'inputs'/f'{k}__{safe(info["label"])}__probabilities.csv'; shutil.copy2(pp,dst); info['copied_probabilities_to']=str(dst)
        odf,oi=load_oof(k,info['probabilities_path']); oof_sources[k]=odf; oof_infos[k]=oi
        if oi.get('oof_available'):
            do=out_dir/'inputs'/f'{k}__{safe(info["label"])}__oof_predictions.csv'; shutil.copy2(Path(oi['oof_path']),do); oi['copied_oof_to']=str(do)
        print('  probas   :',info['probabilities_path']); print('  proba_col:',info['proba_col']); print(f'  threshold: {info["threshold"]:.6f}'); print(f'  mean     : {info["proba_mean"]:.6f}')
        if oi.get('oof_available'): print(f'  oof      : {oi["oof_path"]} / {oi["oof_proba_col"]} / level={oi["oof_level"]} / n={oi["n_oof"]}')
        else: print(f'  oof      : unavailable ({oi.get("reason")})')
    ref=needed[0]; ref_ids=set(test_sources[ref].ID_key)
    for k in needed:
        ids=set(test_sources[k].ID_key)
        if ids!=ref_ids: raise ValueError(f'IDs test non alignés pour {k}: missing={len(ref_ids-ids)}, extra={len(ids-ref_ids)}')
    write_json(out_dir/'source_manifest.json',{'sources':source_infos,'oof':oof_infos})
    rows=[]
    for order,name,weights in BLENDS:
        print(f'\n[make] {order:02d} {name}: {weights}')
        row=make_blend(order,name,weights,test_sources,source_infos,oof_sources,out_dir); rows.append(row)
        print(f'  threshold={row["threshold"]:.6f} ({row["threshold_method"]})'); print(f'  pos_rate ={row["test_positive_rate"]:.6f}')
        if row['oof_acc'] is not None: print(f'  oof_acc  ={row["oof_acc"]:.6f} / oof@0.5={row["oof_acc_05"]:.6f}')
    plan=pd.DataFrame(rows).sort_values('order'); plan.to_csv(out_dir/'submission_plan.csv',index=False)
    print('\n'+'='*100); print('Done:',out_dir/'submission_plan.csv')
    for _,r in plan.iterrows(): print(f'{int(r.order):02d}. {r.run_name} -> {r.submission}')
    print('='*100)
if __name__=='__main__': main()
