"""App-facing recommender: loads the artifacts written by build_artifacts.py (notebooks 01-06)."""
import json, os
import numpy as np
import pandas as pd
import pipeline as P

MODELS = ["Hybrid", "Collaborative", "Content-Based"]


class CourseRecommender:
    def __init__(self, folder="artifacts"):
        rd = lambda f, **k: pd.read_csv(os.path.join(folder, f), **k)
        self.feats = rd("course_features_final.csv")
        self.ids = sorted(self.feats["course_catalog_id"].astype(int))
        self.names = dict(zip(self.feats["course_catalog_id"].astype(int), self.feats["course_name"]))
        self.name_to_id = {v: k for k, v in self.names.items()}
        fix = lambda m: m.set_axis(m.index.astype(int), axis=0).set_axis(m.columns.astype(int), axis=1).loc[self.ids, self.ids]
        self.content = fix(rd("course_similarity_matrix.csv", index_col=0))
        self.collab = fix(rd("course_similarity_cf.csv", index_col=0))
        self.content_n, self.collab_n = P.standardize_similarity(self.content), P.standardize_similarity(self.collab)
        cfg = rd("hybrid_model_config.csv").set_index("parameter")["value"]
        self.default_content_weight = float(cfg["content_weight"])
        r = rd("user_course_ratings.csv").sort_values("user_id", kind="stable")
        self._u, self._c, self._r = r["user_id"].to_numpy(), r["course_catalog_id"].to_numpy(), r["rating"].to_numpy()
        self.users = np.unique(self._u)
        self.popularity = rd("course_popularity.csv").set_index("course_catalog_id")
        self.audit = json.load(open(os.path.join(folder, "data_audit.json")))
        self.evaluation = rd("model_evaluation_results.csv", index_col=0)
        self.coverage = rd("catalogue_coverage.csv")
        self.frequency = rd("recommendation_frequency.csv")
        self.cold = rd("cold_start_results.csv")
        self.weights = rd("weight_validation_results.csv")

    # ---------------------------------------------------------------- similarity matrices
    def matrix(self, model="Hybrid", content_weight=None):
        if model == "Content-Based":
            return self.content
        if model == "Collaborative":
            return self.collab
        w = self.default_content_weight if content_weight is None else content_weight
        return P.hybrid_matrix(self.content_n, self.collab_n, w)

    # ---------------------------------------------------------------- learners
    def has_user(self, user_id):
        i = np.searchsorted(self._u, user_id)
        return i < len(self._u) and self._u[i] == user_id

    def user_ratings(self, user_id):
        lo, hi = np.searchsorted(self._u, user_id, "left"), np.searchsorted(self._u, user_id, "right")
        return {int(c): float(r) for c, r in zip(self._c[lo:hi], self._r[lo:hi])}

    def history(self, user_id):
        rt = self.user_ratings(user_id)
        return pd.DataFrame({"course_name": [self.names[c] for c in rt], "rating": list(rt.values())})

    # ---------------------------------------------------------------- recommendations
    def recommend(self, ratings, model="Hybrid", top_n=5, content_weight=None):
        """ratings: {course_catalog_id: rating}. Same scoring as recommend_hybrid() in notebooks 05/06."""
        cols = ["course_catalog_id", "course_name", "predicted_rating", "because"]
        if not ratings:
            return pd.DataFrame(columns=cols)
        M = self.matrix(model, content_weight)
        R = np.full((1, len(self.ids)), np.nan)
        for c, v in ratings.items():
            R[0, self.ids.index(c)] = v
        score = P.score_matrix(R, M.to_numpy())[0]
        top = P.top_indices(score, top_n)
        rated = [self.ids.index(c) for c in ratings]
        out = []
        for j in top:
            sims = M.to_numpy()[j, rated]
            k = rated[int(np.argmax(sims))]                     # most similar course the learner has rated
            out.append((self.ids[j], self.names[self.ids[j]], float(score[j]), self.names[self.ids[k]]))
        return pd.DataFrame(out, columns=cols)

    def popular(self, top_n=5):
        p = self.popularity.sort_values(["like_rate", "avg_rating"], ascending=False).head(top_n)
        return pd.DataFrame({"course_catalog_id": p.index, "course_name": [self.names[i] for i in p.index],
                             "predicted_rating": p["avg_rating"].values, "because": "Most liked by all learners"})

    def similar_courses(self, course_id, model="Hybrid", top_n=5, content_weight=None):
        s = self.matrix(model, content_weight).loc[course_id].drop(course_id).sort_values(ascending=False).head(top_n)
        return pd.DataFrame({"Similar course": [self.names[i] for i in s.index], "Similarity": s.values})

    def course_info(self):
        f = self.feats.set_index("course_catalog_id")
        return f.join(self.popularity)
