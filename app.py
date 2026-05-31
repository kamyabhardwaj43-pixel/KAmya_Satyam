import re
import numpy as np
import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

DATA_PATH = "Real_Estate_Project.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = [re.sub(r"[^0-9a-zA-Z_]+", "_", c.strip().lower()) for c in df.columns]

    if "sale_price" in df.columns:
        df["sale_price"] = (
            df["sale_price"].astype(str)
            .str.replace(r"[\$,]", "", regex=True)
            .replace("nan", np.nan)
        )
        df["sale_price"] = pd.to_numeric(df["sale_price"], errors="coerce")

    numeric_cols = [
        "satisfaction",
        "sacled_satsifaction_score",
        "tower_number",
        "unit_number",
        "floor_area_sqft",
        "individual",
        "company",
        "country_encoding",
        "region_encoding",
        "home",
        "investment",
        "website",
        "client",
        "agency",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    text_cols = [
        "unit_category",
        "client_type",
        "gender",
        "country",
        "region",
        "acquisition",
        "loan_type",
        "referral_channel",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)

    return df

@st.cache_data
def build_preprocessor(df, numeric_features, categorical_features):
    numeric_transformer = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_transformer = Pipeline(
        [("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, [c for c in numeric_features if c in df.columns]),
            ("cat", categorical_transformer, [c for c in categorical_features if c in df.columns]),
        ],
        remainder="drop",
    )
    return preprocessor

@st.cache_data
def preprocess_data(df, numeric_features, categorical_features):
    features = [c for c in numeric_features + categorical_features if c in df.columns]
    if len(features) == 0:
        return None, None

    preprocessor = build_preprocessor(df, numeric_features, categorical_features)
    X = df[features].copy()
    X_transformed = preprocessor.fit_transform(X)
    return X_transformed, preprocessor

@st.cache_data
def compute_correlation(df):
    numeric = df.select_dtypes(include=[np.number])
    return numeric.corr()

@st.cache_data
def run_clustering(X, algorithm, n_clusters, linkage):
    if algorithm == "K-means":
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    else:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(X)
    return labels, model

@st.cache_data
def compute_pca(X, n_components=2):
    pca = PCA(n_components=n_components)
    return pca.fit_transform(X), pca

@st.cache_data
def cluster_metrics(X, labels):
    if len(np.unique(labels)) <= 1:
        return None, None
    silhouette = silhouette_score(X, labels)
    davies = davies_bouldin_score(X, labels)
    return silhouette, davies

def main():
    st.set_page_config(page_title="Real Estate Clustering Dashboard", layout="wide")
    st.title("Real Estate Clustering Dashboard")
    st.markdown(
        "Use this app to explore customer groups and property segments using clustering. "
        "Select features, choose the clustering algorithm, and visualize the resulting clusters."
    )

    df = load_data()
    st.sidebar.header("Clustering Controls")
    algorithm = st.sidebar.selectbox("Algorithm", ["K-means", "Agglomerative"])
    n_clusters = st.sidebar.slider("Cluster count", 2, 10, 3)
    linkage = st.sidebar.selectbox("Agglomerative linkage", ["ward", "complete", "average", "single"])
    show_data = st.sidebar.checkbox("Show raw dataset", value=False)
    st.sidebar.markdown("---")
    st.sidebar.write("Select numeric and categorical features to include in clustering.")

    st.header("Dataset Overview")
    st.markdown(f"**Rows:** {df.shape[0]}  |  **Columns:** {df.shape[1]}")
    if show_data:
        st.dataframe(df.head(100))

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=[object]).columns.tolist()
    excluded = ["listing_id", "client_ref"]
    numeric_choices = [c for c in numeric_cols if c not in excluded]
    categorical_choices = [c for c in categorical_cols if c not in excluded]

    st.sidebar.subheader("Numeric Features")
    selected_numeric = st.sidebar.multiselect("Pick numeric features", numeric_choices, default=numeric_choices[:6])

    st.sidebar.subheader("Categorical Features")
    selected_categorical = st.sidebar.multiselect("Pick categorical features", categorical_choices, default=categorical_choices[:4])

    st.markdown("---")
    st.subheader("Feature Distribution")
    if len(selected_numeric) > 0:
        plot_cols = selected_numeric[:4]
        fig, axes = plt.subplots(1, len(plot_cols), figsize=(5 * len(plot_cols), 4), squeeze=False)
        for ax, col in zip(axes.flatten(), plot_cols):
            sns.histplot(df[col].dropna(), ax=ax, kde=False, color="#4c72b0")
            ax.set_title(col)
        st.pyplot(fig)
    else:
        st.write("Select at least one numeric feature to visualize distributions.")

    X_transformed, preprocessor = preprocess_data(df, selected_numeric, selected_categorical)
    if X_transformed is None:
        st.error("Please select at least one feature for clustering.")
        return

    with st.spinner("Running clustering..."):
        labels, model = run_clustering(X_transformed, algorithm, n_clusters, linkage)
        silhouette, davies = cluster_metrics(X_transformed, labels)
        pca_proj, pca = compute_pca(X_transformed)

    df["cluster"] = labels
    st.markdown("---")
    st.header("Cluster Summary")
    st.write(f"Algorithm: **{algorithm}**")
    st.write(f"Clusters: **{n_clusters}**")
    if silhouette is not None:
        st.write(f"Silhouette score: **{silhouette:.3f}**  |  Davies-Bouldin score: **{davies:.3f}**")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Cluster Counts")
        cluster_counts = df["cluster"].value_counts().sort_index()
        st.bar_chart(cluster_counts)

    with col2:
        st.subheader("Cluster PCA Scatter")
        fig, ax = plt.subplots(figsize=(7, 5))
        scatter = ax.scatter(pca_proj[:, 0], pca_proj[:, 1], c=labels, cmap="tab10", alpha=0.7, s=40)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title("PCA projection of clustered data")
        legend1 = ax.legend(*scatter.legend_elements(), title="Cluster")
        ax.add_artist(legend1)
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("Cluster Profiles")
    profile = df.groupby("cluster").agg(
        count=(numeric_cols[0] if len(numeric_cols) else df.columns[0], "count"),
        **{f"avg_{col}": (col, "mean") for col in selected_numeric},
    )
    st.dataframe(profile.round(3))

    if len(selected_categorical) > 0:
        st.subheader("Category Distribution by Cluster")
        category = st.selectbox("Choose categorical feature", selected_categorical)
        cross = pd.crosstab(df[category], df["cluster"], normalize="index")
        st.dataframe(cross.round(3))

    st.markdown("---")
    st.subheader("Clustered Data Preview")
    st.dataframe(df[[*selected_numeric[:3], *selected_categorical[:3], "cluster"]].head(100))

if __name__ == "__main__":
    main()
