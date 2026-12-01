"""Bounded, reproducible agentic EDA: computes evidence and writes findings."""
import argparse, json, os, pandas as pd, numpy as np
import matplotlib.pyplot as plt
def profile(path, kind):
    df=pd.read_csv(path); findings=[]
    miss=df.isna().mean().sort_values(ascending=False)
    for col,rate in miss[miss>.05].items(): findings.append({'severity':'medium' if rate<.3 else 'high','finding':f'{col} has {rate:.1%} missing values','recommendation':'impute inside a pipeline or drop only with domain justification'})
    for col in df.select_dtypes('number').columns:
        s=df[col].dropna();
        if len(s)>10:
            q1,q3=s.quantile([.25,.75]); rate=((s<q1-1.5*(q3-q1))|(s>q3+1.5*(q3-q1))).mean()
            if rate>.01: findings.append({'severity':'medium','finding':f'{col} has {rate:.1%} IQR outliers','recommendation':'inspect domain validity before robust clipping'})
    if kind=='timeseries':
        date_col='date' if 'date' in df.columns else df.columns[0]; d=pd.to_datetime(df[date_col],errors='coerce').dropna().sort_values(); gaps=d.diff().dt.days.dropna(); findings.append({'severity':'info','finding':f'date span is {d.min().date()} to {d.max().date()}','recommendation':'use chronological validation'})
        if len(gaps) and gaps.max()>1: findings.append({'severity':'high','finding':f'maximum date gap is {int(gaps.max())} days','recommendation':'resample or explicitly model missing dates'})
        os.makedirs('artifacts/agentic_eda', exist_ok=True)
        fig, ax = plt.subplots(figsize=(11, 4)); ax.plot(d, df.loc[d.index if hasattr(d, 'index') else df.index, df.columns[1]] if False else pd.to_numeric(df.iloc[:, 1], errors='coerce')); ax.set_title('Agentic EDA: time-series overview'); ax.set_xlabel('date'); ax.set_ylabel(df.columns[1]); fig.tight_layout(); fig.savefig('artifacts/agentic_eda/timeseries_overview.png', dpi=160); plt.close(fig)
    else:
        os.makedirs('artifacts/agentic_eda', exist_ok=True)
        top=miss[miss>0].head(12).sort_values()
        fig, ax = plt.subplots(figsize=(9, 4)); top.mul(100).plot.barh(ax=ax); ax.set_title('Agentic EDA: missingness by column'); ax.set_xlabel('missing values (%)'); fig.tight_layout(); fig.savefig('artifacts/agentic_eda/tabular_missingness.png', dpi=160); plt.close(fig)
    return {'kind':kind,'shape':list(df.shape),'dtypes':df.dtypes.astype(str).to_dict(),'findings':findings}
def run(tabular_path,timeseries_path):
    os.makedirs('reports',exist_ok=True); out={'tabular':profile(tabular_path,'tabular'),'timeseries':profile(timeseries_path,'timeseries')}
    with open('reports/agentic_eda_findings.json','w') as f: json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2)); return out
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--tabular-path',required=True); p.add_argument('--timeseries-path',required=True); a=p.parse_args(); run(a.tabular_path,a.timeseries_path)
