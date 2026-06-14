import sys
sys.path.append('src')

from preprocess import load_data, clean_clients, clean_properties, merge_clients_properties
from features import create_additional_features, select_features_for_clustering, scale_features
from clustering import elbow_method, silhouette_analysis, run_kmeans, add_clusters_to_data
from utils import save_clustered_data, plot_cluster_profiles

def main():
    # 1. Load data
    clients, properties = load_data()
    
    # 2. Clean
    clients_clean = clean_clients(clients)
    properties_clean = clean_properties(properties)
    
    # 3. Merge
    merged = merge_clients_properties(clients_clean, properties_clean)
    
    # 4. Feature engineering
    merged = create_additional_features(merged)
    
    # 5. Select features and scale
    X, valid_ids, feature_cols = select_features_for_clustering(merged)
    X_scaled, scaler = scale_features(X)
    
    # 6. Clustering evaluation (optional, but we'll run)
    elbow_method(X_scaled, max_k=10)
    silhouette_analysis(X_scaled, max_k=10)
    
    # 7. Run KMeans with k=4
    labels, kmeans = run_kmeans(X_scaled, n_clusters=4)
    
    # 8. Add clusters back to data
    final_df = add_clusters_to_data(merged, labels, valid_ids)
    
    # 9. Save outputs
    save_clustered_data(final_df)
    profile = plot_cluster_profiles(final_df)
    print("Cluster profiles:\n", profile)
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()