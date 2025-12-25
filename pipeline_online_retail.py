import os
import pandas as pd
import numpy as np
from datetime import timedelta
import matplotlib.pyplot as plt
import seaborn as sns

from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def ensure_dirs():
    os.makedirs('outputs', exist_ok=True)


def load_data(path='online_retail.csv'):
    print(f'Loading {path} ...')
    df = pd.read_csv(path, encoding='ISO-8859-1')
    return df


def preprocess(df):
    # Drop rows with missing CustomerID
    df = df.dropna(subset=['CustomerID'])
    # Convert types
    df['CustomerID'] = df['CustomerID'].astype(int)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    # Remove cancelled transactions (InvoiceNo starting with C)
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    # Remove non-positive quantities
    df = df[df['Quantity'] > 0]
    # Strip description
    df['Description'] = df['Description'].astype(str).str.strip()
    # Create TotalPrice
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    return df


def create_basket(df, use='Description'):
    # Basket by InvoiceNo x Description (one-hot)
    basket = (df
              .groupby(['InvoiceNo', use])['Quantity']
              .sum().unstack().fillna(0))
    # Encode quantities > 0 as 1
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)
    return basket


def run_apriori(basket, min_support=0.01, use_colnames=True):
    print('Running Apriori...')
    frequent_itemsets = apriori(basket, min_support=min_support, use_colnames=use_colnames)
    rules = association_rules(frequent_itemsets, metric='lift', min_threshold=1.0)
    return frequent_itemsets, rules


def save_rules(rules, path='outputs/association_rules.csv'):
    rules_sorted = rules.sort_values(by=['confidence', 'lift'], ascending=False)
    rules_sorted.to_csv(path, index=False)
    print(f'Saved rules to {path}')


def compute_rfm(df, reference_date=None):
    if reference_date is None:
        reference_date = df['InvoiceDate'].max() + timedelta(days=1)
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,
        'InvoiceNo': 'nunique',
        'TotalPrice': 'sum'
    }).reset_index()
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    return rfm


def cluster_rfm(rfm, k_range=range(2, 9)):
    X = rfm[['Recency', 'Frequency', 'Monetary']].copy()
    # log transform Monetary and Frequency to reduce skew
    X['Monetary'] = np.log1p(X['Monetary'])
    X['Frequency'] = np.log1p(X['Frequency'])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    best_k = None
    best_score = -1
    best_labels = None
    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(Xs)
        score = silhouette_score(Xs, labels)
        scores[k] = score
        print(f'k={k} silhouette={score:.4f}')
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    rfm['Cluster'] = best_labels
    return rfm, scores, best_k, best_score


def plot_elbow_silhouette(scores, out='outputs/silhouette_scores.png'):
    ks = list(scores.keys())
    vals = [scores[k] for k in ks]
    plt.figure(figsize=(6, 4))
    sns.lineplot(x=ks, y=vals, marker='o')
    plt.xlabel('k (clusters)')
    plt.ylabel('Silhouette score')
    plt.title('Silhouette scores by k')
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f'Saved silhouette plot to {out}')


def save_clustered_rfm(rfm, out='outputs/rfm_clustered.csv'):
    rfm.to_csv(out, index=False)
    print(f'Saved clustered RFM to {out}')


def main():
    ensure_dirs()
    df = load_data('online_retail.csv')
    df = preprocess(df)

    # Apriori on invoice-level baskets
    basket = create_basket(df, use='Description')
    frequent_itemsets, rules = run_apriori(basket, min_support=0.02)
    save_rules(rules, 'outputs/association_rules.csv')
    frequent_itemsets.sort_values('support', ascending=False).to_csv('outputs/frequent_itemsets.csv', index=False)

    # RFM + clustering
    rfm = compute_rfm(df)
    rfm_clustered, scores, best_k, best_score = cluster_rfm(rfm)
    plot_elbow_silhouette(scores)
    save_clustered_rfm(rfm_clustered)

    # Summary
    with open('outputs/summary.txt', 'w', encoding='utf-8') as f:
        f.write(f'Apriori min_support=0.02, produced {len(frequent_itemsets)} frequent itemsets\n')
        f.write(f'Association rules: {len(rules)}\n')
        f.write(f'Best clustering k={best_k} silhouette={best_score:.4f}\n')

    print('Pipeline complete. Outputs in ./outputs/')


if __name__ == '__main__':
    main()
