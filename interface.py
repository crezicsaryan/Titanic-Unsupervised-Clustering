import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import warnings

# Suppress minor warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# --- Configuration ---
st.set_page_config(layout="wide", page_title="Titanic Unsupervised Analysis")
FILE_NAME = 'tested.csv' 

# --- Caching Data and Preprocessing (Runs only once) ---
# Use Streamlit's cache to speed up the application
@st.cache_data
def load_and_preprocess_data():
    """Loads, cleans, encodes, and scales the Titanic data."""
    try:
        df = pd.read_csv(FILE_NAME)
    except FileNotFoundError:
        st.error(f"Error: '{FILE_NAME}' not found. Please place 'tested.csv' in the directory and refresh.")
        st.stop()
        
    survival_truth_available = 'Survived' in df.columns

    # Handle missing 'Survived' column (typical for test set)
    if not survival_truth_available:
        df['Survived'] = 0 # Placeholder for non-analysis columns
    
    # Feature Selection and Imputation Setup
    features_to_keep = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    data = df[features_to_keep].copy()

    # Imputation: FIX APPLIED - use [:, 0] to flatten 2D SimpleImputer output
    imputer_age = SimpleImputer(strategy='median')
    data['Age'] = imputer_age.fit_transform(data[['Age']])[:, 0]

    imputer_fare = SimpleImputer(strategy='mean')
    data['Fare'] = imputer_fare.fit_transform(data[['Fare']])[:, 0]

    imputer_embarked = SimpleImputer(strategy='most_frequent')
    data['Embarked'] = imputer_embarked.fit_transform(data[['Embarked']])[:, 0]

    # Encoding
    data['Sex'] = LabelEncoder().fit_transform(data['Sex'])
    data = pd.get_dummies(data, columns=['Embarked'], drop_first=True)

    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)
    
    # Store results back into the original dataframe for visualization
    df_cleaned = df.copy()
    df_cleaned[data.columns] = X_scaled

    return df_cleaned, X_scaled, data.columns, survival_truth_available

# Load data and get scaled features
df_cleaned, X_scaled, feature_names, survival_truth_available = load_and_preprocess_data()

# =========================================================
# --- Streamlit Layout ---
# =========================================================

st.title("🚢 Titanic Unsupervised Analysis: PCA and K-means Clustering")
st.markdown("This interactive tool uses Principal Component Analysis (PCA) to reduce the data dimensionality and K-means Clustering to find natural groupings among passengers.")

if not survival_truth_available:
    st.warning("⚠️ **Warning:** The loaded file (`tested.csv`) does not contain the 'Survived' column. Cluster interpretation based on survival rate will be skipped.")

# --- Sidebar for user input ---
st.sidebar.header("Model Parameters")
n_clusters = st.sidebar.slider("Select Number of Clusters (K):", 
                               min_value=2, max_value=8, value=3, step=1)

# --- 3. PCA Analysis ---
st.header("1. Dimensionality Reduction (PCA)")

# Fit and transform PCA for analysis
pca_full = PCA()
pca_full.fit(X_scaled)

explained_variance_ratio = pca_full.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance_ratio)

# Calculate 2D PCA for visualization
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_scaled)
df_cleaned['PC1'] = X_pca_2d[:, 0]
df_cleaned['PC2'] = X_pca_2d[:, 1]

col1, col2 = st.columns(2)

with col1:
    st.subheader("PCA Explained Variance (Scree Plot)")
    fig_pca, ax_pca = plt.subplots(figsize=(7, 4))
    ax_pca.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 
                marker='o', linestyle='--', color='darkblue')
    ax_pca.axhline(0.85, color='r', linestyle=':', label='85% Target')
    ax_pca.set_title('Cumulative Explained Variance')
    ax_pca.set_xlabel('Number of Principal Components')
    ax_pca.set_ylabel('Cumulative Ratio')
    ax_pca.grid(True, alpha=0.5)
    st.pyplot(fig_pca) # Display the plot

with col2:
    st.subheader("PCA Summary")
    st.metric(label="Variance Explained by PC1 & PC2", 
              value=f"{cumulative_variance[1]:.2%}", 
              delta=f"{explained_variance_ratio[0]:.2%} by PC1")
    
    st.markdown("PCA reduces the data to a 2D space (`PC1` and `PC2`) for visualization, capturing the most variance in the original features.")
    st.dataframe(pd.DataFrame({
        'Component': [f'PC{i+1}' for i in range(5)],
        'Explained Variance': explained_variance_ratio[:5],
        'Cumulative Variance': cumulative_variance[:5]
    }).set_index('Component'), height=200)


# --- 4. K-means Clustering ---
st.header(f"2. K-means Clustering (K = {n_clusters})")

# 4.1 Determine Optimal K (Elbow Method Plot)
wcss = []
k_range = range(1, 9)
for i in k_range:
    kmeans_model_elbow = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans_model_elbow.fit(X_pca_2d)
    wcss.append(kmeans_model_elbow.inertia_)

fig_elbow, ax_elbow = plt.subplots(figsize=(7, 4))
ax_elbow.plot(k_range, wcss, marker='o', linestyle='-', color='purple')
ax_elbow.set_title('Elbow Method (WCSS vs. K)')
ax_elbow.set_xlabel('Number of Clusters (K)')
ax_elbow.set_ylabel('WCSS (Inertia)')
ax_elbow.grid(True, alpha=0.5)

# Perform K-means with selected K
kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_pca_2d)
df_cleaned['Cluster'] = clusters

col3, col4 = st.columns(2)

with col3:
    st.subheader(f"Visualization: K={n_clusters} Clusters")
    # 4.3 Visualization of Clusters in 2D PCA Space
    fig_cluster, ax_cluster = plt.subplots(figsize=(7, 5))
    scatter = ax_cluster.scatter(df_cleaned['PC1'], df_cleaned['PC2'], 
                                 c=df_cleaned['Cluster'], cmap='viridis', 
                                 s=50, alpha=0.6)
    ax_cluster.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
                       s=200, c='red', marker='X', label='Centroids')
    ax_cluster.set_title(f'K-means Clustering in PCA Space (K={n_clusters})')
    ax_cluster.set_xlabel('Principal Component 1 (PC1)')
    ax_cluster.set_ylabel('Principal Component 2 (PC2)')
    ax_cluster.legend()
    st.pyplot(fig_cluster)

with col4:
    st.subheader("Elbow Method Plot")
    st.pyplot(fig_elbow)
    st.markdown("The **Elbow Method** helps identify the optimal number of clusters where the decrease in WCSS (Inertia) begins to level off.")


# --- 4.4 Cluster Interpretation (Post-Hoc Analysis) ---
st.header("3. Cluster Interpretation")

cluster_analysis = df_cleaned.groupby('Cluster').agg(
    Avg_Pclass=('Pclass', 'mean'),
    Avg_Age=('Age', 'median'),
    Avg_Fare=('Fare', 'mean'),
    Female_Ratio=('Sex', lambda x: (x == 'female').sum() / len(x)),
    Total_Passengers=('Age', 'count')
)

st.dataframe(cluster_analysis.style.format({
    'Avg_Pclass': "{:.2f}", 
    'Avg_Age': "{:.1f}", 
    'Avg_Fare': "{:.2f}", 
    'Female_Ratio': "{:.2f}"
}))

# 4.5 Interpretation Summary
if survival_truth_available:
    # If the Survived column exists, we perform the full analysis
    cluster_analysis['Survival_Rate'] = df_cleaned.groupby('Cluster')['Survived'].mean()
    
    st.markdown("### Cluster Survival Comparison (Post-Hoc)")
    st.dataframe(cluster_analysis[['Survival_Rate']].style.format({'Survival_Rate': "{:.2f}"}))

    high_survival_cluster = cluster_analysis['Survival_Rate'].idxmax()
    low_survival_cluster = cluster_analysis['Survival_Rate'].idxmin()

    st.success(f"""
        **Conclusion for K={n_clusters}:** The unsupervised model successfully identified clusters based on underlying demographics. 
        - **Cluster {high_survival_cluster}** shows the highest survival rate, suggesting it is defined by features associated with **privilege (Lower Pclass, Higher Fare, Higher Female Ratio)**.
        - **Cluster {low_survival_cluster}** shows the lowest survival rate, defined by features associated with **lower class and male gender.**
    """)
else:
    st.info("""
        **Interpretation Note:** Since the 'Survived' column is missing, we interpret clusters based on their feature characteristics:
        - **Look for low Avg_Pclass (closer to 1) and high Female_Ratio:** This cluster represents passengers with higher social status and gender, which historically correlates with higher survival.
        - **Look for high Avg_Pclass (closer to 3) and low Female_Ratio:** This cluster represents the opposite demographic.
    """)
