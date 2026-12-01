"""Daily Climate Part 1 workflow. Run with --data-path DailyDelhiClimateTrain.csv."""
import argparse, os, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans

def run(path):
    os.makedirs('reports',exist_ok=True); os.makedirs('artifacts/climate',exist_ok=True); df=pd.read_csv(path); raw={'rows':len(df),'columns':df.shape[1],'missing':df.isna().sum().to_dict()}
    date_col='date' if 'date' in df.columns else df.columns[0]; df[date_col]=pd.to_datetime(df[date_col]); df=df.sort_values(date_col).drop_duplicates(date_col).set_index(date_col)
    numeric=df.select_dtypes('number').columns.tolist(); df[numeric]=df[numeric].interpolate(limit_direction='both')
    sns.set_theme(style='whitegrid')
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    df['meantemp'].plot(ax=axes[0], title='Daily mean temperature')
    df['meantemp'].rolling(30).mean().plot(ax=axes[1], title='30-day rolling mean')
    fig.tight_layout(); fig.savefig('artifacts/climate/climate_trend.png', dpi=160); plt.close(fig)
    target='meantemp'; df['lag_1']=df[target].shift(1); df['lag_7']=df[target].shift(7); df['rolling_7']=df[target].shift(1).rolling(7).mean(); df['rolling_30']=df[target].shift(1).rolling(30).mean(); df=df.dropna()
    X=df.drop(columns=[target]); y=df[target]; cut=int(len(df)*.8); Xtr,Xte,ytr,yte=X.iloc[:cut],X.iloc[cut:],y.iloc[:cut],y.iloc[cut:]
    models={'ridge':Ridge(alpha=1),'random_forest':RandomForestRegressor(n_estimators=150,random_state=42,n_jobs=-1)}; scores={}
    for name,m in models.items():
        pipe=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m); pipe.fit(Xtr,ytr); p=pipe.predict(Xte); scores[name]={'MAE':float(mean_absolute_error(yte,p)),'RMSE':float(mean_squared_error(yte,p)**.5),'R2':float(r2_score(yte,p))}
    z=StandardScaler().fit_transform(df[[target,'rolling_7','rolling_30']]); labels=KMeans(n_clusters=3,n_init=10,random_state=42).fit_predict(z); outliers=IsolationForest(contamination=.01,random_state=42).fit_predict(z)
    fig, ax = plt.subplots(figsize=(10, 5)); ax.scatter(df.index, df[target], c=(outliers == -1), s=8, cmap='coolwarm'); ax.set_title('Temporal anomaly candidates'); ax.set_ylabel('Mean temperature'); fig.tight_layout(); fig.savefig('artifacts/climate/climate_anomalies.png', dpi=160); plt.close(fig)
    summary={'raw':raw,'clean_rows':len(df),'date_start':str(df.index.min().date()),'date_end':str(df.index.max().date()),'models':scores,'regime_clusters':3,'anomaly_rows':int((outliers==-1).sum())}
    with open('reports/climate_summary.json','w') as f: json.dump(summary,f,indent=2)
    print(json.dumps(summary,indent=2)); return summary
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data-path',required=True); a=p.parse_args(); run(a.data_path)
