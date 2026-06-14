import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
import warnings
warnings.filterwarnings('ignore')

def elbow_method(X_scaled, max_k=10, save_path='outputs/elbow_plot.png'):
    inertias = []
    for k in range(1, max_k+1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    plt.figure(figsize=(8,5))
    plt.plot(range(1, max_k+1), inertias, 'bo-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal k')
    plt.savefig(save_path, dpi=100)
    plt.close()
    return inertias

def silhouette_analysis(X_scaled, max_k=10, save_path='outputs/silhouette_scores.png'):
    sil_scores = []
    for k in range(2, max_k+1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        sil_scores.append((k, sil))
    
    plt.figure(figsize=(8,5))
    ks, sils = zip(*sil_scores)
    plt.plot(ks, sils, 'go-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score for Different k')
    plt.savefig(save_path, dpi=100)
    plt.close()
    return sil_scores

def run_kmeans(X_scaled, n_clusters=4):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    return labels, kmeans

def add_clusters_to_data(df, labels, valid_ids):
    # Create a mapping client_id -> cluster
    cluster_map = dict(zip(valid_ids, labels))
    df['cluster'] = df['client_id'].map(cluster_map)
    # Drop clients that didn't get a cluster (if any)
    df = df.dropna(subset=['cluster'])
    df['cluster'] = df['cluster'].astype(int)
    return df