"""
InsightRetail India - AI-Powered Customer Voice Intelligence
Reproducible MSc Data Science major-project pipeline.

Run from the project folder:
    python project_analysis.py --input "data/Client Data Set for Student Project Workbook.xlsx" --output outputs

The script:
1. loads and validates the source data;
2. profiles and cleans records;
3. produces descriptive business KPIs;
4. performs customer-level K-Means segmentation;
5. runs text-only TF-IDF + Logistic Regression sentiment evaluation
   with customer-grouped stratified cross-validation;
6. extracts exploratory NMF topics;
7. exports CSV evidence, model artifact, and figures.

Important: This is an academic analysis of the supplied dataset. Text labels are
highly structured and map perfectly to rating. Do not interpret the perfect
sentiment-model score as real-world deployment readiness.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import platform
import re
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import sklearn

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, silhouette_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF

REQUIRED_COLUMNS = [
    "Feedback_ID", "Customer_ID", "Region", "Channel",
    "Product_Category", "Issue_Category", "Rating", "Feedback_Text",
    "Reference_Sentiment", "Customer_Revenue_INR", "Order_Count",
    "Repeat_Purchase_Flag", "Resolution_Time_Hours", "CSAT_Score",
    "Feedback_Source"
]
NUMERIC_COLUMNS = [
    "Rating", "Customer_Revenue_INR", "Order_Count",
    "Repeat_Purchase_Flag", "Resolution_Time_Hours", "CSAT_Score"
]
CATEGORICAL_COLUMNS = [
    "Region", "Channel", "Product_Category", "Issue_Category",
    "Reference_Sentiment", "Feedback_Source"
]


def clean_text(value: object) -> str:
    """Conservative text normalisation; preserves negation words."""
    text = "" if pd.isna(value) else str(value)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def write_table(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")


def group_metrics(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Calculate record-level metrics for a business segment."""
    grouped = (
        df.assign(is_negative=(df["Reference_Sentiment"] == "Negative").astype(int))
          .groupby(column, dropna=False)
          .agg(
              Feedback_Count=("Feedback_ID", "count"),
              Negative_Count=("is_negative", "sum"),
              Avg_Rating=("Rating", "mean"),
              Avg_Resolution_Hours=("Resolution_Time_Hours", "mean"),
              Avg_CSAT=("CSAT_Score", "mean"),
              Repeat_Flag_Rate=("Repeat_Purchase_Flag", "mean"),
          )
          .reset_index()
          .rename(columns={column: "Segment"})
    )
    grouped["Negative_Rate"] = grouped["Negative_Count"] / grouped["Feedback_Count"]
    return grouped.sort_values("Negative_Rate", ascending=False)


def validate_and_clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = raw[REQUIRED_COLUMNS].copy()
    df = df.dropna(how="all").copy()
    for c in CATEGORICAL_COLUMNS + ["Feedback_ID", "Customer_ID"]:
        df[c] = df[c].astype("string").str.strip()
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Feedback_Text"] = df["Feedback_Text"].map(clean_text)

    profile = pd.DataFrame({
        "Field": REQUIRED_COLUMNS,
        "Non_Missing": [int(df[c].notna().sum()) for c in REQUIRED_COLUMNS],
        "Missing": [int(df[c].isna().sum()) for c in REQUIRED_COLUMNS],
        "Distinct_Values": [int(df[c].nunique(dropna=True)) for c in REQUIRED_COLUMNS],
    })

    # Do not silently drop or impute questionable records. Fail fast if core
    # identifiers are duplicated or numeric/category constraints are invalid.
    if df["Feedback_ID"].duplicated().any():
        raise ValueError("Duplicate Feedback_ID values detected; review before modelling.")
    if df[["Feedback_ID", "Customer_ID"]].isna().any().any():
        raise ValueError("Missing feedback/customer identifiers detected.")
    if not df["Rating"].between(1, 5).all():
        raise ValueError("Rating outside allowed 1-5 range.")
    if not df["CSAT_Score"].between(1, 5).all():
        raise ValueError("CSAT_Score outside allowed 1-5 range.")
    if (df["Resolution_Time_Hours"] < 0).any():
        raise ValueError("Negative resolution time detected.")
    if (df["Customer_Revenue_INR"] < 0).any():
        raise ValueError("Negative revenue value detected.")
    if not df["Repeat_Purchase_Flag"].isin([0, 1]).all():
        raise ValueError("Repeat_Purchase_Flag must be binary 0/1.")

    df["Calculated_Sentiment_From_Rating"] = np.select(
        [df["Rating"] <= 2, df["Rating"] == 3, df["Rating"] >= 4],
        ["Negative", "Neutral", "Positive"],
        default="Unknown"
    )
    df["Sentiment_Label_Match"] = (
        df["Calculated_Sentiment_From_Rating"] == df["Reference_Sentiment"]
    )
    df["Feedback_Text_Cleaned"] = df["Feedback_Text"]
    df["Feedback_Length"] = df["Feedback_Text_Cleaned"].str.len()
    df["Word_Count"] = df["Feedback_Text_Cleaned"].str.split().str.len()

    return df, profile


def customer_segmentation(df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Customer-level aggregation. Rating, CSAT and sentiment labels are
    # intentionally excluded from clustering features; they are only used
    # afterwards to profile the resulting clusters.
    customer = (
        df.groupby("Customer_ID")
          .agg(
              Feedback_Count=("Feedback_ID", "count"),
              Avg_Resolution_Hours=("Resolution_Time_Hours", "mean"),
              Avg_Order_Count=("Order_Count", "mean"),
              Avg_Revenue_Associated_INR=("Customer_Revenue_INR", "mean"),
              Repeat_Flag_Rate=("Repeat_Purchase_Flag", "mean"),
              Negative_Feedback_Rate=(
                  "Reference_Sentiment",
                  lambda s: float((s == "Negative").mean())
              ),
              Avg_Rating=("Rating", "mean"),
              Avg_CSAT=("CSAT_Score", "mean"),
          )
          .reset_index()
    )
    features = [
        "Feedback_Count", "Avg_Resolution_Hours", "Avg_Order_Count",
        "Avg_Revenue_Associated_INR", "Repeat_Flag_Rate"
    ]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(customer[features])

    k_rows = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=30)
        labels = model.fit_predict(x_scaled)
        k_rows.append({
            "K": k,
            "Silhouette": silhouette_score(x_scaled, labels),
            "Cluster_Sizes": json.dumps(
                {str(int(key)): int(value)
                 for key, value in pd.Series(labels).value_counts().sort_index().items()}
            )
        })
    write_table(pd.DataFrame(k_rows), output_dir / "cluster_selection.csv")

    # K=2 is chosen for a compact and interpretable management segmentation.
    # K=5 has a marginally higher silhouette (about 0.197 vs 0.194), so the
    # two-cluster solution is an interpretability choice, not a mathematical
    # claim that two clusters are uniquely optimal.
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=30)
    customer["Cluster"] = kmeans.fit_predict(x_scaled)
    customer["Cluster_Label"] = np.where(
        customer["Negative_Feedback_Rate"] >= 0.30,
        "Higher-risk operational segment",
        "Lower-risk segment"
    )
    write_table(customer, output_dir / "customer_level_segments.csv")

    summary = (
        customer.groupby("Cluster")
        .agg(
            Customers=("Customer_ID", "count"),
            Feedback_Count_Avg=("Feedback_Count", "mean"),
            Avg_Resolution_Hours=("Avg_Resolution_Hours", "mean"),
            Repeat_Flag_Rate=("Repeat_Flag_Rate", "mean"),
            Negative_Feedback_Rate=("Negative_Feedback_Rate", "mean"),
            Avg_Rating=("Avg_Rating", "mean"),
            Avg_CSAT=("Avg_CSAT", "mean"),
            Avg_Revenue_Associated_INR=("Avg_Revenue_Associated_INR", "mean"),
        )
        .reset_index()
    )
    summary["Customer_Share"] = summary["Customers"] / summary["Customers"].sum()
    write_table(summary, output_dir / "customer_segment_summary.csv")

    df_with_cluster = df.merge(customer[["Customer_ID", "Cluster"]], on="Customer_ID", how="left")
    return df_with_cluster, summary


def sentiment_model(df: pd.DataFrame, output_dir: Path) -> tuple[Pipeline, pd.DataFrame]:
    texts = df["Feedback_Text_Cleaned"].astype(str).to_numpy()
    labels = df["Reference_Sentiment"].astype(str).to_numpy()
    groups = df["Customer_ID"].astype(str).to_numpy()

    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    fold_rows = []
    model = None
    confusion = None

    for fold, (train_idx, test_idx) in enumerate(splitter.split(texts, labels, groups), start=1):
        candidate = Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, ngram_range=(1, 2), min_df=2,
                max_features=5000, sublinear_tf=True
            )),
            ("logreg", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=42
            ))
        ])
        candidate.fit(texts[train_idx], labels[train_idx])
        predictions = candidate.predict(texts[test_idx])
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels[test_idx], predictions, average="macro", zero_division=0
        )
        fold_rows.append({
            "Fold": fold, "Test_Records": len(test_idx),
            "Accuracy": accuracy_score(labels[test_idx], predictions),
            "Macro_Precision": precision, "Macro_Recall": recall,
            "Macro_F1": f1
        })
        if fold == 1:
            model = candidate
            class_order = ["Negative", "Neutral", "Positive"]
            confusion = confusion_matrix(labels[test_idx], predictions, labels=class_order)
            # Ensure grouping has no customer overlap in this holdout.
            overlap = len(set(groups[train_idx]).intersection(set(groups[test_idx])))
            if overlap != 0:
                raise AssertionError("Customer groups overlap between train and test.")

    cv = pd.DataFrame(fold_rows)
    write_table(cv, output_dir / "sentiment_cv_folds.csv")
    cm = pd.DataFrame(confusion, index=class_order, columns=class_order)
    cm.index.name = "Actual_Class"
    write_table(cm.reset_index(), output_dir / "sentiment_confusion_matrix.csv")
    joblib.dump(model, output_dir / "sentiment_text_model.joblib")

    summary = pd.DataFrame([
        {"Metric": "Mean 4-fold grouped accuracy", "Value": cv["Accuracy"].mean()},
        {"Metric": "Mean 4-fold grouped macro F1", "Value": cv["Macro_F1"].mean()},
        {"Metric": "Minimum fold accuracy", "Value": cv["Accuracy"].min()},
        {"Metric": "Maximum fold accuracy", "Value": cv["Accuracy"].max()},
    ])
    write_table(summary, output_dir / "sentiment_model_metrics.csv")
    return model, cv


def topic_modelling(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=5, max_features=1000
    )
    matrix = vectorizer.fit_transform(df["Feedback_Text_Cleaned"])
    nmf = NMF(n_components=5, random_state=42, init="nndsvda", max_iter=500)
    weights = nmf.fit_transform(matrix)
    terms = np.array(vectorizer.get_feature_names_out())
    topic_id = weights.argmax(axis=1) + 1
    topic_rows = []
    assignment = pd.DataFrame({
        "Feedback_ID": df["Feedback_ID"],
        "Topic": topic_id
    })
    for topic_index, component in enumerate(nmf.components_):
        assigned = topic_id == (topic_index + 1)
        subset = df.loc[assigned]
        top_terms = terms[np.argsort(component)[-10:][::-1]].tolist()
        topic_rows.append({
            "Topic": topic_index + 1,
            "Record_Count": int(assigned.sum()),
            "Topic_Share": float(assigned.mean()),
            "Top_Terms": "; ".join(top_terms),
            "Negative_Rate": float((subset["Reference_Sentiment"] == "Negative").mean()),
            "Dominant_Issue": (
                subset["Issue_Category"].value_counts().index[0]
                if len(subset) else ""
            )
        })
    write_table(pd.DataFrame(topic_rows), output_dir / "topic_summary.csv")
    write_table(assignment, output_dir / "topic_assignments.csv")
    joblib.dump({"vectorizer": vectorizer, "nmf": nmf}, output_dir / "nmf_topic_model.joblib")
    return pd.DataFrame(topic_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/Client Data Set for Student Project Workbook.xlsx")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input workbook not found: {input_path}")

    raw = pd.read_excel(input_path, sheet_name="Customer Voice")
    df, quality = validate_and_clean(raw)
    write_table(quality, output_dir / "data_quality_profile.csv")

    # Exact duplicate rows and key checks.
    key_checks = pd.DataFrame([
        {"Check": "Input records", "Result": len(df), "Status": "PASS"},
        {"Check": "Unique Feedback_ID", "Result": df["Feedback_ID"].nunique(),
         "Status": "PASS" if df["Feedback_ID"].is_unique else "FAIL"},
        {"Check": "Exact duplicate rows", "Result": int(df.duplicated().sum()),
         "Status": "PASS" if not df.duplicated().any() else "REVIEW"},
        {"Check": "Missing values (all columns)", "Result": int(df[REQUIRED_COLUMNS].isna().sum().sum()),
         "Status": "PASS" if not df[REQUIRED_COLUMNS].isna().any().any() else "REVIEW"},
        {"Check": "Rating-to-reference-sentiment agreement",
         "Result": float(df["Sentiment_Label_Match"].mean()),
         "Status": "REVIEW - deterministic label relationship"},
        {"Check": "Unique customers", "Result": df["Customer_ID"].nunique(), "Status": "PASS"},
    ])
    write_table(key_checks, output_dir / "data_validation_checks.csv")

    # Business KPI outputs.
    n = len(df)
    sentiment_counts = df["Reference_Sentiment"].value_counts()
    negative = df[df["Reference_Sentiment"] == "Negative"]
    kpis = pd.DataFrame([
        {"KPI": "Feedback records", "Value": n, "Unit": "records"},
        {"KPI": "Unique customers", "Value": df["Customer_ID"].nunique(), "Unit": "customers"},
        {"KPI": "Negative feedback rate", "Value": len(negative) / n, "Unit": "rate"},
        {"KPI": "Positive feedback rate", "Value": sentiment_counts.get("Positive", 0) / n, "Unit": "rate"},
        {"KPI": "Neutral feedback rate", "Value": sentiment_counts.get("Neutral", 0) / n, "Unit": "rate"},
        {"KPI": "Average rating", "Value": df["Rating"].mean(), "Unit": "out of 5"},
        {"KPI": "Average CSAT", "Value": df["CSAT_Score"].mean(), "Unit": "out of 5"},
        {"KPI": "Average resolution time", "Value": df["Resolution_Time_Hours"].mean(), "Unit": "hours"},
        {"KPI": "Repeat purchase flag rate", "Value": df["Repeat_Purchase_Flag"].mean(), "Unit": "record-level rate"},
        {"KPI": "Negative-feedback-associated revenue proxy",
         "Value": negative["Customer_Revenue_INR"].sum(),
         "Unit": "INR summed across negative feedback records"},
    ])
    write_table(kpis, output_dir / "kpi_summary.csv")

    for field, filename in [
        ("Issue_Category", "issue_analysis.csv"),
        ("Product_Category", "product_analysis.csv"),
        ("Channel", "channel_analysis.csv"),
        ("Region", "region_analysis.csv"),
        ("Feedback_Source", "feedback_source_analysis.csv"),
    ]:
        write_table(group_metrics(df, field), output_dir / filename)

    # Text-only model and customer-level clustering.
    model, cv = sentiment_model(df, output_dir)
    df_clustered, cluster_summary = customer_segmentation(df, output_dir)
    topics = topic_modelling(df, output_dir)

    # Save cleaned and enriched feedback records.
    write_table(df_clustered, output_dir / "cleaned_feedback_records.csv")

    # Figures.
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    order = ["Positive", "Neutral", "Negative"]
    ax.bar(order, [int(sentiment_counts.get(x, 0)) for x in order])
    ax.set_title("Customer feedback sentiment distribution")
    ax.set_ylabel("Feedback records")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "sentiment_distribution.png", dpi=180)
    plt.close(fig)

    issue = pd.read_csv(output_dir / "issue_analysis.csv").sort_values("Negative_Rate", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(issue["Segment"], issue["Negative_Rate"] * 100)
    ax.axhline(len(negative) / n * 100, linestyle="--", label="Overall negative rate")
    ax.set_title("Negative feedback rate by issue category")
    ax.set_ylabel("Negative feedback (%)")
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "negative_rate_by_issue.png", dpi=180)
    plt.close(fig)

    resolution = df.groupby("Reference_Sentiment")["Resolution_Time_Hours"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(resolution.index, resolution.values)
    ax.set_title("Average resolution time by reference sentiment")
    ax.set_ylabel("Average hours")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "resolution_by_sentiment.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(cluster_summary["Cluster"].astype(str), cluster_summary["Negative_Feedback_Rate"] * 100)
    ax.set_title("Customer cluster negative-feedback rate")
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("Negative feedback rate (%)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "customer_cluster_comparison.png", dpi=180)
    plt.close(fig)

    # Topic prevalence chart (so every figure in the report is reproducible).
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    topic_labels = topics["Topic"].apply(lambda x: f"Topic {int(x)}")
    ax.bar(topic_labels, topics["Topic_Share"] * 100)
    ax.set_title("NMF topic prevalence across feedback records")
    ax.set_ylabel("Share of records (%)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "topic_prevalence.png", dpi=180)
    plt.close(fig)

    # Capture the runtime versions used for the verified result.
    metadata = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "joblib": joblib.__version__,
    }
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Project analysis completed.")
    print(f"Records: {len(df)} | Customers: {df['Customer_ID'].nunique()}")
    print(f"Negative rate: {len(negative)/n:.2%}")
    print(f"Mean grouped CV accuracy: {cv['Accuracy'].mean():.2%}")
    print(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
