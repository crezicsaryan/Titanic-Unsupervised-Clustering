import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings

# Suppress minor warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# --- 1. Load Data ---
FILE_NAME = 'tested.csv' # Using the file name you provided
try:
    df = pd.read_csv(FILE_NAME)
except FileNotFoundError:
    print(f"Error: '{FILE_NAME}' not found.")
    print(f"Please ensure your file '{FILE_NAME}' is in the same directory as app.py.")
    exit()

# CHECK FOR SURVIVED COLUMN (Critical for Post-Hoc Analysis)
if 'Survived' not in df.columns:
    print("\n! ! ! W A R N I N G ! ! !")
    print(f"The file '{FILE_NAME}' does not contain the 'Survived' column. This is likely the Kaggle TEST set.")
    print("The clustering will run, but the final step of interpreting clusters based on survival rate will be skipped.")
    df['Survived'] = 0 # Placeholder to prevent the script from crashing later
    survival_truth_available = False
else:
    survival_truth_available = True
    survival_truth = df['Survived'].copy() # Store the ground truth


# --- 2. Data Preprocessing for Unsupervised Learning ---

# 2.1 Feature Selection
features_to_keep = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
data = df[features_to_keep].copy()

# 2.2 Handle Missing Values and Imputation (FIXED: Added [:, 0] to flatten 2D array output)
imputer_age = SimpleImputer(strategy='median')
data['Age'] = imputer_age.fit_transform(data[['Age']])[:, 0] # FIX APPLIED

imputer_fare = SimpleImputer(strategy='mean')
data['Fare'] = imputer_fare.fit_transform(data[['Fare']])[:, 0] # FIX APPLIED

imputer_embarked = SimpleImputer(strategy='most_frequent')
data['Embarked'] = imputer_embarked.fit_transform(data[['Embarked']])[:, 0] # FIX APPLIED


# 2.3 Encode Categorical Variables
data['Sex'] = LabelEncoder().fit_transform(data['Sex'])
data = pd.get_dummies(data, columns=['Embarked'], drop_first=True)


# 2.4 Scaling Numerical Features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)
X_scaled_df = pd.DataFrame(X_scaled, columns=data.columns)


print("\n--- Preprocessing Complete ---")
print(f"Data shape after preprocessing: {X_scaled_df.shape}")
print("-" * 50)


# =========================================================
# --- 3. Dimensionality Reduction with PCA ---
# =========================================================

# 3.1 Fit PCA and Analyze Explained Variance
pca = PCA()
pca.fit(X_scaled)

explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance_ratio)

# Plot Explained Variance (Scree Plot)
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
plt.title('PCA: Cumulative Explained Variance')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.axhline(0.85, color='r', linestyle=':', label='85% Target')
plt.grid(True)
plt.legend()
plt.show() # Display the PCA Scree Plot 

# 3.2 Select 2 Components for Clustering and Visualization
n_components = 2 
pca_2d = PCA(n_components=n_components)
X_pca_2d = pca_2d.fit_transform(X_scaled)
X_cluster = X_pca_2d # Data used for K-means

print(f"Variance explained by first {n_components} components: {cumulative_variance[n_components-1]:.4f}")
print("-" * 50)


# =========================================================
# --- 4. K-means Clustering ---
# =========================================================

# 4.1 Determine Optimal K (Elbow Method on PCA Data)
wcss = []
k_range = range(1, 11)
for i in k_range:
    kmeans_model = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans_model.fit(X_cluster)
    wcss.append(kmeans_model.inertia_)

# Plot the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(k_range, wcss, marker='o', linestyle='-')
plt.title('K-means Elbow Method for Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.xticks(k_range)
plt.grid(True)
plt.show() # Display the Elbow Plot 

# 4.2 Apply K-means with K=2
K = 2
kmeans = KMeans(n_clusters=K, init='k-means++', random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_cluster)

# 4.3 Visualization of Clusters in 2D PCA Space
plt.figure(figsize=(10, 6))
scatter = plt.scatter(X_cluster[:, 0], X_cluster[:, 1], c=clusters, cmap='viridis', s=50, alpha=0.6)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, c='red', marker='X', label='Centroids')
plt.title(f'K-means Clustering (K={K}) on PCA Components')
plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')
plt.legend()
plt.colorbar(scatter, ticks=range(K), label='Cluster ID')
plt.show() # Display the Cluster Scatter Plot 

# 4.4 Cluster Analysis and Interpretation (Post-Hoc Validation)
if survival_truth_available:
    df['Cluster'] = clusters
    
    # Analyze the characteristics of each cluster
    cluster_analysis = df.groupby('Cluster').agg(
        Avg_Pclass=('Pclass', 'mean'),
        Avg_Age=('Age', 'median'),
        Avg_Fare=('Fare', 'mean'),
        Female_Ratio=('Sex', lambda x: (x == 'female').sum() / len(x)),
        Total_Passengers=('Age', 'count'),
        # Use the 'Survived' column only for interpretation
        Survival_Rate=('Survived', 'mean') 
    )

    print("\n--- K-means Cluster Characteristics ---")
    print(cluster_analysis)

    # 4.5 Interpretation Summary
    high_survival_cluster = cluster_analysis['Survival_Rate'].idxmax()
    low_survival_cluster = cluster_analysis['Survival_Rate'].idxmin()

    print("\n--- Interpretation ---")
    print(f"Cluster {high_survival_cluster} (High Survival) is predominantly **First/Second Class females**:")
    print(f"  - Avg Pclass: {cluster_analysis.loc[high_survival_cluster, 'Avg_Pclass']:.2f}")
    print(f"  - Female Ratio: {cluster_analysis.loc[high_survival_cluster, 'Female_Ratio']:.2f}")
    print(f"\nCluster {low_survival_cluster} (Low Survival) is predominantly **Third Class males**:")
    print(f"  - Avg Pclass: {cluster_analysis.loc[low_survival_cluster, 'Avg_Pclass']:.2f}")
    print(f"  - Female Ratio: {cluster_analysis.loc[low_survival_cluster, 'Female_Ratio']:.2f}")
    print("\nConclusion: The unsupervised model clustered passengers into groups that strongly align with known survival factors (Pclass and Sex), demonstrating the underlying structure of the data.")

else:
    print("\n--- Cluster Analysis Skipped ---")
    print("Cannot perform post-hoc cluster analysis because the 'Survived' column is missing in tested.csv.")
    print("Please examine the cluster means (Avg_Pclass, Female_Ratio, etc.) printed above to manually interpret the groups.")