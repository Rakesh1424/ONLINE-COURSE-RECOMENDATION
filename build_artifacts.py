"""Runs notebooks 01-06 end to end and writes every model artifact to ./artifacts (the app only reads these)."""
import json, sys, time
import pandas as pd
import pipeline as P

RAW = sys.argv[1] if len(sys.argv) > 1 else "data/online_course_recommendation.csv"
OUT = "artifacts"
t0 = time.time()

raw = pd.read_csv("online_course_recommendation.csv") if RAW.endswith(".csv") else pd.read_excel("online_course_recommendation.csv")
df = P.clean(raw)                                              # 01
audit = P.audit(raw, df)
feats = P.course_features(df)                                  # 02
catalog = feats[["course_catalog_id", "course_name"]]
content = P.content_similarity(feats)                          # 03
ucr = P.interactions(df)                                       # 04
train, test = P.loo_split(ucr)
collab, piv_train = P.collaborative_similarity(train)
ids = sorted(catalog["course_catalog_id"])
content, collab = content.loc[ids, ids], collab.loc[ids, ids]
content_n, collab_n = P.standardize_similarity(content), P.standardize_similarity(collab)   # 05
val_res, w_c, w_f, n_val = P.select_weights(train, content_n, ids)
hybrid = P.hybrid_matrix(content_n, collab_n, w_c)
print(f"train {len(train):,} test {len(test):,} | best weights content={w_c} collab={w_f} (validation users {n_val:,})")

# 06 evaluation on the common relevant held-out set
rel = test[test["rating"] >= P.RELEVANT][["user_id", "course_catalog_id"]]
hist = train.groupby("user_id").size().rename("training_interactions")
models = {"Content-Based": content, "Collaborative": collab, "Hybrid": hybrid}
metrics, recs, per_user = {}, {}, {}
for name, sim in models.items():
    per, r = P.evaluate_model(sim, piv_train, rel)
    metrics[name], recs[name], per_user[name] = per.mean(), r, per
eval_tbl = pd.DataFrame(metrics)
cov = pd.DataFrame([{"Model": n, "Unique Courses Recommended": len({c for rr in r for c in rr}),
                     "Total Courses": len(ids)} for n, r in recs.items()])
cov["Catalogue Coverage (%)"] = cov["Unique Courses Recommended"] / cov["Total Courses"] * 100
freq = pd.DataFrame({n: pd.Series([c for rr in r for c in rr]).value_counts().reindex(ids, fill_value=0)
                     for n, r in recs.items()})
freq.insert(0, "course_name", catalog.set_index("course_catalog_id").loc[ids, "course_name"].values)
grp = rel.merge(hist, left_on="user_id", right_index=True, how="left")["training_interactions"] \
         .map(lambda n: "Low History (1)" if n == 1 else ("Medium History (2-3)" if n <= 3 else "High History (4+)"))
cold = []
for g in ["Low History (1)", "Medium History (2-3)", "High History (4+)"]:
    sel = (grp == g).to_numpy()
    for n in models:
        cold.append({"History Group": g, "Model": n, "Users": int(sel.sum()), **per_user[n][sel].mean().to_dict()})

pop = ucr.groupby("course_catalog_id")["rating"].agg(avg_rating="mean", ratings="size")
pop["like_rate"] = ucr.assign(l=ucr.rating >= 4).groupby("course_catalog_id")["l"].mean()

feats.to_csv(f"{OUT}/course_features_final.csv", index=False)
content.to_csv(f"{OUT}/course_similarity_matrix.csv"); collab.to_csv(f"{OUT}/course_similarity_cf.csv")
hybrid.to_csv(f"{OUT}/final_hybrid_similarity_matrix.csv")
ucr[["user_id", "course_catalog_id", "rating"]].round(3).to_csv(f"{OUT}/user_course_ratings.csv", index=False)
pop.reset_index().to_csv(f"{OUT}/course_popularity.csv", index=False)
pd.DataFrame({"parameter": ["content_weight", "collaborative_weight", "selection_metric", "relevance_threshold", "top_n"],
              "value": [w_c, w_f, "NDCG@5 on validation split", P.RELEVANT, P.TOP_N]}).to_csv(f"{OUT}/hybrid_model_config.csv", index=False)
val_res.to_csv(f"{OUT}/weight_validation_results.csv", index=False)
eval_tbl.to_csv(f"{OUT}/model_evaluation_results.csv"); cov.to_csv(f"{OUT}/catalogue_coverage.csv", index=False)
freq.reset_index().rename(columns={"index": "course_catalog_id"}).to_csv(f"{OUT}/recommendation_frequency.csv", index=False)
pd.DataFrame(cold).to_csv(f"{OUT}/cold_start_results.csv", index=False)
audit.update({"interactions_after_aggregation": int(len(ucr)), "train_records": int(len(train)), "test_records": int(len(test)),
              "relevant_test_interactions": int(len(rel)), "validation_relevant": int(n_val),
              "sparsity_pct": round((1 - len(train) / (train.user_id.nunique() * len(ids))) * 100, 2)})
json.dump(audit, open(f"{OUT}/data_audit.json", "w"), indent=2)
print(eval_tbl.round(5)); print(cov.round(1)); print(pd.DataFrame(cold).round(4).to_string())
print(val_res.round(5)); print("done in", round(time.time() - t0, 1), "s")
