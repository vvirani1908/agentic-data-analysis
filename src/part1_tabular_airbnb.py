"""NYC Airbnb Part 1 workflow. Run with --data-path AB_NYC_2019.csv."""
import argparse, os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans

def run(path, out='artifacts/airbnb'):
    os.makedirs(out, exist_ok=True); os.makedirs('reports', exist_ok=True)
    df = pd.read_csv(path)
    raw = {'rows': int(len(df)), 'columns': int(df.shape[1]), 'duplicates': int(df.duplicated().sum()), 'missing': df.isna().sum().to_dict()}
    df = df.drop_duplicates().copy()
    df = df[df['price'].gt(0)].copy()
    for c in ['minimum_nights','number_of_reviews','calculated_host_listings_count','availability_365']:
        if c in df: df[c] = df[c].clip(lower=0)
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
    df['name_missing'] = df['name'].isna().astype(int)
    df['host_name_missing'] = df['host_name'].isna().astype(int)
    q1,q3 = df['price'].quantile([.25,.75]); iqr=q3-q1
    df = df[df['price'].between(q1-1.5*iqr, q3+1.5*iqr)].copy()
    sns.set_theme(style='whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df['price'], bins=60, ax=axes[0])
    axes[0].set_xlim(0, 500); axes[0].set_title('Cleaned price distribution')
    sns.countplot(data=df, x='room_type', ax=axes[1])
    axes[1].tick_params(axis='x', rotation=25); axes[1].set_title('Listings by room type')
    sample = df.sample(min(10000, len(df)), random_state=42)
    sns.scatterplot(data=sample, x='longitude', y='latitude', hue='neighbourhood_group', s=10, alpha=.35, ax=axes[2], legend=False)
    axes[2].set_title('Listing geography')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'airbnb_eda_overview.png'), dpi=160); plt.close(fig)
    num = ['latitude','longitude','minimum_nights','number_of_reviews','reviews_per_month','calculated_host_listings_count','availability_365','name_missing','host_name_missing']
    cat = ['neighbourhood_group','room_type']
    X=df[num+cat]; y=np.log1p(df['price'])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore'))]),cat)])
    models={'ridge':Ridge(alpha=10),'random_forest':RandomForestRegressor(n_estimators=120,random_state=42,n_jobs=-1)}
    results={}
    for name,est in models.items():
        pipe=Pipeline([('prep',prep),('select',SelectKBest(mutual_info_regression,k='all')),('model',est)])
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
        results[name]={'MAE_log':float(mean_absolute_error(yte,pred)),'RMSE_log':float(mean_squared_error(yte,pred)**.5),'R2_log':float(r2_score(yte,pred))}
    cl=df[['latitude','longitude','price','availability_365']].replace([np.inf,-np.inf],np.nan).dropna()
    z=StandardScaler().fit_transform(cl); labels=KMeans(n_clusters=4,n_init=10,random_state=42).fit_predict(z)
    results['clustering']={'k':4,'silhouette':float(silhouette_score(z,labels))}
    iso=IsolationForest(contamination=.01,random_state=42); results['anomaly_rows_removed']=int((iso.fit_predict(z)==-1).sum())
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df, x='neighbourhood_group', y='price', ax=ax, showfliers=False)
    ax.set_ylim(0, 500); ax.set_title('Cleaned price by borough'); fig.tight_layout()
    fig.savefig(os.path.join(out, 'airbnb_price_by_borough.png'), dpi=160); plt.close(fig)
    with open('reports/airbnb_summary.json','w') as f: json.dump({'raw':raw,'clean_rows':int(len(df)),'models':results},f,indent=2)
    print(json.dumps({'raw':raw,'clean_rows':len(df),'models':results},indent=2)); return results

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data-path',required=True); a=p.parse_args(); run(a.data_path)
