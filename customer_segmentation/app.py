"""
Customer Segmentation — Flask Dashboard
Run: python app.py  →  http://localhost:8000
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
from flask import Flask, render_template, jsonify, send_from_directory, request
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ─── Load / regenerate data & model on startup ────────────────────────────────
def build_data():
    np.random.seed(42)
    segments_cfg = {
        'Champions':       {'n': 80,  'recency': (1,30),   'frequency': (15,30),  'monetary': (500,2000)},
        'Loyal Customers': {'n': 100, 'recency': (10,60),  'frequency': (8,15),   'monetary': (200,800)},
        'At Risk':         {'n': 100, 'recency': (60,150), 'frequency': (5,12),   'monetary': (100,500)},
        'Lost Customers':  {'n': 120, 'recency': (150,365),'frequency': (1,4),    'monetary': (20,150)},
        'New Customers':   {'n': 100, 'recency': (1,15),   'frequency': (1,3),    'monetary': (50,300)},
    }
    rows = []
    cid = 1001
    for seg, cfg in segments_cfg.items():
        for _ in range(cfg['n']):
            rows.append([cid, np.random.randint(18,70),
                         round(np.random.uniform(20000,120000),2),
                         np.random.randint(*cfg['recency']),
                         np.random.randint(*cfg['frequency']),
                         round(np.random.uniform(*cfg['monetary']),2), seg])
            cid += 1
    df = pd.DataFrame(rows, columns=['CustomerID','Age','Annual_Income',
                                     'Recency_Days','Frequency','Monetary_Value','True_Segment'])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    features = ['Age','Annual_Income','Recency_Days','Frequency','Monetary_Value']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10, max_iter=300)
    df['Cluster'] = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, df['Cluster'])

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df['PCA1'] = X_pca[:, 0]
    df['PCA2'] = X_pca[:, 1]

    cluster_summary = df.groupby('Cluster')[features].mean()
    sorted_clusters  = cluster_summary.sort_values('Monetary_Value', ascending=False)
    labels_map = {
        sorted_clusters.index[0]: 'Champions',
        sorted_clusters.index[1]: 'Loyal Customers',
        sorted_clusters.index[2]: 'At Risk',
        sorted_clusters.index[3]: 'New Customers',
        sorted_clusters.index[4]: 'Lost Customers',
    }
    df['Segment'] = df['Cluster'].map(labels_map)
    return df, kmeans, pca, scaler, score

DF, KMEANS, PCA_MODEL, SCALER, SCORE = build_data()

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    stats_path = os.path.join('static', 'model_stats.json')
    stats = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
    return render_template('index.html', stats=stats)


@app.route('/api/stats')
def api_stats():
    revenue = DF.groupby('Segment')['Monetary_Value'].sum().sort_values(ascending=False)
    seg_counts = DF['Segment'].value_counts()
    data = {
        'n_customers': len(DF),
        'n_clusters': 5,
        'silhouette': round(float(SCORE), 4),
        'total_revenue': round(float(DF['Monetary_Value'].sum()), 2),
        'segment_counts': seg_counts.to_dict(),
        'segment_revenue': {k: round(float(v), 2) for k, v in revenue.items()},
        'avg_monetary': {k: round(float(DF[DF['Segment']==k]['Monetary_Value'].mean()), 2)
                         for k in DF['Segment'].unique()},
        'avg_recency':  {k: round(float(DF[DF['Segment']==k]['Recency_Days'].mean()), 1)
                         for k in DF['Segment'].unique()},
        'avg_frequency':{k: round(float(DF[DF['Segment']==k]['Frequency'].mean()), 1)
                         for k in DF['Segment'].unique()},
    }
    return jsonify(data)


@app.route('/api/scatter')
def api_scatter():
    palette = {'Champions':'#E74C3C','Loyal Customers':'#3498DB',
               'At Risk':'#F39C12','New Customers':'#2ECC71','Lost Customers':'#9B59B6'}
    points = []
    for _, row in DF.iterrows():
        points.append({
            'x': round(float(row['PCA1']), 4),
            'y': round(float(row['PCA2']), 4),
            'segment': row['Segment'],
            'monetary': round(float(row['Monetary_Value']), 2),
            'recency':  int(row['Recency_Days']),
            'frequency':int(row['Frequency']),
            'age':      int(row['Age']),
            'color': palette.get(row['Segment'], '#888'),
        })
    return jsonify({'points': points})


@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    try:
        row = np.array([[
            float(data['age']),
            float(data['income']),
            float(data['recency']),
            float(data['frequency']),
            float(data['monetary']),
        ]])
        scaled = SCALER.transform(row)
        cluster = int(KMEANS.predict(scaled)[0])

        cluster_summary = DF.groupby('Cluster')[['Age','Annual_Income','Recency_Days','Frequency','Monetary_Value']].mean()
        sorted_clusters  = cluster_summary.sort_values('Monetary_Value', ascending=False)
        labels_map = {
            sorted_clusters.index[0]: 'Champions',
            sorted_clusters.index[1]: 'Loyal Customers',
            sorted_clusters.index[2]: 'At Risk',
            sorted_clusters.index[3]: 'New Customers',
            sorted_clusters.index[4]: 'Lost Customers',
        }
        segment = labels_map.get(cluster, f'Cluster {cluster}')

        advice = {
            'Champions':      'Reward with VIP perks, early access, exclusive offers. Maximize LTV!',
            'Loyal Customers':'Upsell premium products. Launch referral programs.',
            'At Risk':        'Urgent win-back campaign! Send personalized discount codes now.',
            'New Customers':  'Nurture with onboarding emails and first-purchase incentives.',
            'Lost Customers': 'Aggressive re-engagement: large discount + product showcase.',
        }
        emoji = {'Champions':'💎','Loyal Customers':'🥇','At Risk':'⚠️','New Customers':'🆕','Lost Customers':'😴'}

        return jsonify({
            'segment': segment,
            'emoji': emoji.get(segment, '❓'),
            'cluster': cluster,
            'advice': advice.get(segment, ''),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/table')
def api_table():
    page  = int(request.args.get('page', 1))
    size  = int(request.args.get('size', 20))
    seg   = request.args.get('segment', '')
    df_f  = DF.copy()
    if seg:
        df_f = df_f[df_f['Segment'] == seg]
    total  = len(df_f)
    start  = (page - 1) * size
    end    = start + size
    chunk  = df_f.iloc[start:end][['CustomerID','Age','Annual_Income',
                                    'Recency_Days','Frequency','Monetary_Value','Segment']].copy()
    chunk['Annual_Income']  = chunk['Annual_Income'].round(0).astype(int)
    chunk['Monetary_Value'] = chunk['Monetary_Value'].round(2)
    return jsonify({'total': total, 'page': page, 'size': size,
                    'records': chunk.to_dict(orient='records')})


@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)


if __name__ == '__main__':
    print('🚀 Customer Segmentation Dashboard')
    print('   http://localhost:8000')
    app.run(host='0.0.0.0', port=8000, debug=False)
