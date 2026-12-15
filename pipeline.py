"""
Recommendation pipeline - a faithful port of the six project notebooks
  01 Data cleaning & validation   -> clean(), audit()
  02 Feature engineering          -> course_features()
  03 Content-based filtering      -> content_similarity()
  04 Collaborative filtering      -> interactions(), loo_split(), collaborative_similarity()
  05 Hybrid recommendation        -> standardize_similarity(), hybrid_matrix(), select_weights()
  06 Model evaluation             -> evaluate_model(), coverage(), cold-start groups
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

FEATURES = ["median_duration", "median_price", "certification_rate", "study_material_rate",
            "difficulty_advanced", "difficulty_beginner", "difficulty_intermediate"]
RELEVANT, TOP_N, SEED = 4.0, 5, 42
WEIGHT_GRID = [(0.2, 0.8), (0.3, 0.7), (0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.7, 0.3), (0.8, 0.2)]  # (content, collaborative)


# ---------------------------------------------------------------- 01 cleaning
def clean(raw):
    """course_id is unreliable (one id -> many names); build a stable catalogue id from the 20 course names."""
    df = raw.copy()
    names = sorted(df["course_name"].unique())
    df["course_catalog_id"] = df["course_name"].map({n: i + 1 for i, n in enumerate(names)})
    return df


def audit(raw, df):
    ids = df.groupby("course_id")["course_name"].nunique()
    return {
        "rows": int(len(raw)), "columns": int(raw.shape[1]), "missing_values": int(raw.isnull().sum().sum()),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_user_courseid_pairs": int(raw.duplicated(["user_id", "course_id"]).sum()),
        "unique_course_ids": int(ids.size), "course_ids_with_multiple_names": int((ids > 1).sum()),
        "unique_course_names": int(df["course_name"].nunique()),
        "unique_catalogue_ids": int(df["course_catalog_id"].nunique()),
        "time_exceeds_duration": int((df["time_spent_hours"] > df["course_duration_hours"]).sum()),
        "users": int(df["user_id"].nunique()),
    }


# ---------------------------------------------------------------- 02 features
def course_features(df):
    f = df.groupby("course_catalog_id").agg(
        course_name=("course_name", "first"), median_duration=("course_duration_hours", "median"),
        median_price=("course_price", "median"),
        certification_rate=("certification_offered", lambda x: (x == "Yes").mean()),
        study_material_rate=("study_material_available", lambda x: (x == "Yes").mean()))
    d = pd.crosstab(df["course_catalog_id"], df["difficulty_level"], normalize="index")
    d = d.reindex(columns=["Advanced", "Beginner", "Intermediate"], fill_value=0)
    d.columns = ["difficulty_" + c.lower() for c in d.columns]
    return f.join(d).reset_index()


# ---------------------------------------------------------------- 03 content-based
def content_similarity(feats):
    scaled = StandardScaler().fit_transform(feats[FEATURES])
    ids = feats["course_catalog_id"].astype(int).tolist()
    return pd.DataFrame(cosine_similarity(scaled), index=ids, columns=ids)


# ---------------------------------------------------------------- 04 collaborative
def interactions(df):
    """Aggregate repeated user-course interactions with the mean rating."""
    return df.groupby(["user_id", "course_catalog_id"], as_index=False).agg(
        rating=("rating", "mean"), course_name=("course_name", "first"))


def loo_split(ucr):
    """Leave-one-out: hold out one interaction for every user with >= 2 interactions."""
    counts = ucr.groupby("user_id")["course_catalog_id"].nunique()
    eligible = counts[counts >= 2].index
    test_idx = (ucr[ucr["user_id"].isin(eligible)].groupby("user_id", group_keys=False)
                .sample(n=1, random_state=SEED).index)
    return ucr.drop(test_idx).copy(), ucr.loc[test_idx].copy()


def collaborative_similarity(train, course_ids=None):
    m = train.pivot(index="user_id", columns="course_catalog_id", values="rating")
    if course_ids is not None:
        m = m.reindex(columns=course_ids)
    return m.corr(method="pearson"), m


# ---------------------------------------------------------------- 05 hybrid
def standardize_similarity(matrix):
    a = matrix.to_numpy(dtype=float, copy=True)
    off = ~np.eye(a.shape[0], dtype=bool)
    s = a[off]
    a[off] = (s - s.mean()) / s.std()
    np.fill_diagonal(a, 1.0)
    return pd.DataFrame(a, index=matrix.index, columns=matrix.columns)


def hybrid_matrix(content_norm, collab_norm, w_content):
    return w_content * content_norm + (1.0 - w_content) * collab_norm


# ---------------------------------------------------------------- scoring + ranking
def score_matrix(R, M):
    """Similarity-weighted rating prediction (positive similarities only), for every user x candidate.
    R: users x courses ratings (NaN = not rated). M: courses x courses similarity."""
    mask = ~np.isnan(R)
    Mp = np.where(M > 0, M, 0.0)
    num = np.where(mask, R, 0.0) @ Mp.T
    den = mask.astype(float) @ Mp.T
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(den > 0, num / den, np.nan)
    score[mask] = np.nan                       # never recommend a course the user already rated
    return score


def top_indices(row, n=TOP_N):
    """Descending sort with pandas' tie-breaking (what sort_values(ascending=False) does in the notebooks)."""
    idx = np.flatnonzero(~np.isnan(row))
    if idx.size == 0:
        return np.array([], dtype=int)
    order = idx[::-1][np.argsort(row[idx][::-1], kind="quicksort")][::-1]
    return order[:n]


def evaluate_model(sim, pivot, eval_rows, top_n=TOP_N):
    """Notebook-06 metrics. eval_rows: DataFrame[user_id, course_catalog_id] of relevant held-out items."""
    ids = list(sim.index)
    R = pivot.reindex(index=eval_rows["user_id"].values, columns=ids).to_numpy(dtype=float)
    score = score_matrix(R, sim.to_numpy())
    actual = eval_rows["course_catalog_id"].map({c: i for i, c in enumerate(ids)}).to_numpy()
    rows, recs = [], []
    for i in range(len(R)):
        top = top_indices(score[i], top_n); recs.append([ids[j] for j in top])
        pos = np.flatnonzero(top == actual[i])
        if pos.size:
            rank = pos[0] + 1
            p, r, h, ap, nd = 1 / top_n, 1.0, 1.0, 1 / rank, 1 / np.log2(rank + 1)
        else:
            p = r = h = ap = nd = 0.0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        rows.append((p, r, f1, h, ap, nd))
    per = pd.DataFrame(rows, columns=["Precision@5", "Recall@5", "F1@5", "Hit Rate@5", "MAP@5", "NDCG@5"])
    return per, recs


def select_weights(train, content_norm, course_ids):
    """Notebook-05 validation-based weight search (7 combinations, best NDCG@5)."""
    counts = train.groupby("user_id")["user_id"].transform("size")
    elig = train[counts >= 2]
    val = elig.groupby("user_id", group_keys=False).sample(n=1, random_state=SEED)
    model_train = train.drop(index=val.index).reset_index(drop=True)
    val = val.reset_index(drop=True)
    cf_val, piv = collaborative_similarity(model_train, course_ids)
    cf_val_n = standardize_similarity(cf_val)
    rel = val[val["rating"] >= RELEVANT][["user_id", "course_catalog_id"]]
    out = []
    for wc, wf in WEIGHT_GRID:
        per, _ = evaluate_model(wc * content_norm + wf * cf_val_n, piv, rel)
        out.append({"Content Weight": wc, "Collaborative Weight": wf, **per.mean().to_dict(),
                    "Successful Recommendations": int(per["Hit Rate@5"].sum())})
    res = pd.DataFrame(out)
    best = res.loc[res["NDCG@5"].idxmax()]
    return res, float(best["Content Weight"]), float(best["Collaborative Weight"]), len(rel)
