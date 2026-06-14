import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def save_clustered_data(df, path='outputs/clustered_clients.csv'):
    df.to_csv(path, index=False)
    print(f"Clustered data saved to {path}")

def plot_cluster_profiles(df, save_path='outputs/cluster_profiles.png'):
    # Aggregate profile per cluster
    profile = df.groupby('cluster').agg({
        'avg_price': 'median',
        'age': 'median',
        'num_properties': 'median',
        'satisfaction_score': 'median',
        'loan_binary': 'mean',
        'purpose_investment': 'mean',
        'is_company': 'mean',
        'is_international': 'mean'
    }).round(2)
    profile.columns = ['Avg Price (k$)', 'Age', '# Properties', 'Satisfaction', 'Loan %', 'Investment %', 'Company %', 'International %']
    profile.to_csv('outputs/cluster_stats.csv')
    # Plot heatmap
    plt.figure(figsize=(10,6))
    sns.heatmap(profile.T, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Cluster Characteristics')
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()
    return profile