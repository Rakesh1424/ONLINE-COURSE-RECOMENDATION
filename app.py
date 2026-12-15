import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from recommender import CourseRecommender, MODELS

st.set_page_config(page_title="Course Recommender", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Loading model artifacts…")
def load():
    return CourseRecommender("artifacts")


def inr(x):
    n = int(round(x)); d = str(abs(n))
    if len(d) > 3:
        head, tail, g = d[:-3], d[-3:], []
        while len(head) > 2:
            g.insert(0, head[-2:]); head = head[:-2]
        if head: g.insert(0, head)
        d = ",".join(g + [tail])
    return ("-" if n < 0 else "") + "₹" + d


rec = load()
info = rec.course_info()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🎓 Course Recommender")
model = st.sidebar.selectbox("Recommendation model", MODELS, help="Hybrid = content-based + collaborative similarity (notebook 05).")
cw = rec.default_content_weight
if model == "Hybrid":
    cw = st.sidebar.slider("Content weight", 0.0, 1.0, rec.default_content_weight, 0.05,
                           help="Collaborative weight = 1 − content weight. The notebooks' validation search chose 0.2.")
    st.sidebar.caption(f"Content **{cw:.2f}** · Collaborative **{1 - cw:.2f}**")
top_n = st.sidebar.slider("Number of recommendations", 3, 10, 5)
rate = st.sidebar.number_input("USD → INR rate (₹ per $1)", 50.0, 150.0, 95.0, 0.5, help="Course prices in the data are in US dollars.")

st.title("Online Course Recommendation System")
t_rec, t_cmp, t_sim, t_eval, t_data = st.tabs(["Recommend", "Compare models", "Similar courses", "Model evaluation", "Data & pipeline"])


def show(recs, ratings):
    if recs.empty:
        st.warning("No recommendations available: this learner has already rated every course, or has no positive similarities.")
        return
    for n, r in recs.iterrows():
        c = info.loc[r.course_catalog_id]
        with st.container(border=True):
            a, b = st.columns([3, 1])
            a.markdown(f"### {n + 1}. {r.course_name}")
            a.caption(f"💡 Because you rated **{r.because}**" if r.because != "Most liked by all learners" else "💡 Most liked by all learners")
            b.metric("Predicted rating", f"{r.predicted_rating:.2f}")
            m = st.columns(5)
            m[0].metric("Avg rating", f"{c.avg_rating:.2f}"); m[1].metric("Like rate", f"{c.like_rate:.0%}")
            m[2].metric("Median price", inr(c.median_price * rate)); m[3].metric("Median length", f"{c.median_duration:.0f} h")
            m[4].metric("Certificate", f"{c.certification_rate:.0%}")
            st.caption(f"Difficulty mix: Beginner {c.difficulty_beginner:.0%} · Intermediate {c.difficulty_intermediate:.0%} · Advanced {c.difficulty_advanced:.0%}")
    st.download_button("Download recommendations (CSV)", recs.to_csv(index=False), "recommendations.csv")


# ------------------------------------------------------------------ recommend
with t_rec:
    mode = st.radio("Who are we recommending for?", ["Existing learner", "New learner"], horizontal=True)
    ratings = {}
    if mode == "Existing learner":
        uid = st.number_input("User ID", int(rec.users.min()), int(rec.users.max()), int(rec.users[0]), 1)
        if rec.has_user(int(uid)):
            ratings = rec.user_ratings(int(uid))
            st.write(f"**History of user {int(uid)}**")
            st.dataframe(rec.history(int(uid)), hide_index=True, width="stretch")
        else:
            st.info("User ID not found. Showing the most-liked courses instead.")
    else:
        picked = st.multiselect("Courses you have taken", list(rec.name_to_id))
        for nme in picked:
            ratings[rec.name_to_id[nme]] = st.slider(f"Your rating — {nme}", 1.0, 5.0, 4.0, 0.5, key=f"r_{nme}")
        if not picked:
            st.caption("Pick one or more courses and rate them. With none, we show the most-liked courses.")
    out = rec.recommend(ratings, model, top_n, cw) if ratings else rec.popular(top_n)
    st.subheader(f"Top {top_n} recommendations · {model if ratings else 'popularity fallback'}")
    show(out, ratings)

# ------------------------------------------------------------------ compare
with t_cmp:
    st.write("See what the three models recommend for the same learner.")
    uid2 = st.number_input("User ID", int(rec.users.min()), int(rec.users.max()), int(rec.users[0]), 1, key="cmp_uid")
    if rec.has_user(int(uid2)):
        rt = rec.user_ratings(int(uid2))
        st.caption("History: " + ", ".join(f"{rec.names[c]} ({v:.1f}★)" for c, v in rt.items()))
        cols = st.columns(3)
        for col, mname in zip(cols, MODELS):
            col.markdown(f"**{mname}**")
            o = rec.recommend(rt, mname, top_n, cw)
            col.dataframe(o[["course_name", "predicted_rating"]].rename(columns={"course_name": "Course", "predicted_rating": "Predicted"}).round(2),
                          hide_index=True, width="stretch")
    else:
        st.info("User ID not found.")

# ------------------------------------------------------------------ similar courses
with t_sim:
    pick = st.selectbox("Choose a course", list(rec.name_to_id))
    cid = rec.name_to_id[pick]
    s = rec.similar_courses(cid, model, top_n, cw)
    c1, c2 = st.columns([1, 1])
    c1.subheader(f"Most similar to “{pick}”"); c1.caption(f"Using the {model} similarity matrix")
    c1.dataframe(s.round(3), hide_index=True, width="stretch")
    c2.bar_chart(s.set_index("Similar course"))
    st.subheader("Course similarity matrix")
    M = rec.matrix(model, cw).copy()
    M.index = [rec.names[i] for i in M.index]; M.columns = [rec.names[i] for i in M.columns]
    long = M.reset_index().melt(id_vars="index", var_name="Course B", value_name="Similarity").rename(columns={"index": "Course A"})
    st.altair_chart(alt.Chart(long).mark_rect().encode(
        x=alt.X("Course B:N", sort=None, axis=alt.Axis(labelAngle=-60)), y=alt.Y("Course A:N", sort=None),
        color=alt.Color("Similarity:Q", scale=alt.Scale(scheme="redyellowblue", domainMid=0)),
        tooltip=["Course A", "Course B", alt.Tooltip("Similarity:Q", format=".3f")]).properties(height=520), width="stretch")

# ------------------------------------------------------------------ evaluation
with t_eval:
    a = rec.audit
    st.write(f"Leave-one-out evaluation on **{a['relevant_test_interactions']:,}** held-out interactions rated ≥ 4.0, top-5 recommendations "
             f"(notebook 06). Models were trained on {a['train_records']:,} records.")
    ev = rec.evaluation.round(5)
    st.dataframe(ev, width="stretch")
    best = pd.DataFrame({"Best model": ev.idxmax(axis=1), "Best score": ev.max(axis=1)})
    c1, c2 = st.columns(2)
    c1.markdown("**Best model per metric**"); c1.dataframe(best, width="stretch")
    c2.markdown("**Hit rate and NDCG@5**"); c2.bar_chart(ev.loc[["Hit Rate@5", "NDCG@5"]].T)
    st.info("Differences between the models are small (under 0.03 on every metric). The hybrid is slightly ahead on ranking quality, "
            "but this is not a large improvement over collaborative filtering, so treat the ranking as a guide, not proof of strong personalisation.")
    st.subheader("Cold-start / user-history analysis")
    cs = rec.cold
    st.bar_chart(cs.pivot(index="History Group", columns="Model", values="NDCG@5"))
    st.dataframe(cs.round(5), hide_index=True, width="stretch")
    st.caption("“Low history” users have a single training interaction. Users with zero history are not part of this split.")
    st.subheader("Catalogue coverage and recommendation concentration")
    c3, c4 = st.columns(2)
    c3.dataframe(rec.coverage.round(1), hide_index=True, width="stretch")
    c4.bar_chart(rec.frequency.set_index("course_name")[["Content-Based", "Collaborative", "Hybrid"]])
    st.subheader("Hybrid weight selection (validation split)")
    w = rec.weights
    st.dataframe(w.round(5), hide_index=True, width="stretch")
    st.line_chart(w.set_index("Content Weight")[["NDCG@5"]])
    bw = w.loc[w["NDCG@5"].idxmax()]
    st.success(f"Best on validation: content {bw['Content Weight']:.1f} / collaborative {bw['Collaborative Weight']:.1f} (NDCG@5 {bw['NDCG@5']:.5f}).")

# ------------------------------------------------------------------ data & pipeline
with t_data:
    a = rec.audit
    st.subheader("Data cleaning and validation (notebook 01)")
    k = st.columns(4)
    k[0].metric("Records", f"{a['rows']:,}"); k[1].metric("Learners", f"{a['users']:,}")
    k[2].metric("Missing values", a["missing_values"]); k[3].metric("Exact duplicates", a["exact_duplicate_rows"])
    k = st.columns(4)
    k[0].metric("Course IDs in raw data", f"{a['unique_course_ids']:,}")
    k[1].metric("IDs mapped to several names", f"{a['course_ids_with_multiple_names']:,}")
    k[2].metric("Catalogue IDs created", a["unique_catalogue_ids"])
    k[3].metric("Time spent > duration", f"{a['time_exceeds_duration']:,}")
    st.caption("The original `course_id` is unreliable, so a stable `course_catalog_id` was created from the 20 course names.")
    st.subheader("Course catalogue and engineered features (notebook 02)")
    cat = rec.feats.set_index("course_catalog_id").copy()
    cat["median_price"] = (cat["median_price"] * rate).round(0)
    st.dataframe(cat.rename(columns={"median_price": "median_price (₹)"}).round(3), width="stretch")
    st.subheader("How the pieces fit together")
    st.markdown(f"""
| Notebook | What it does | Used in the app for |
|---|---|---|
| 01 Cleaning | Builds the stable course catalogue ID, audits data quality | Course names and IDs |
| 02 Features | Median duration and price, certificate and material rates, difficulty mix | Course cards, catalogue table |
| 03 Content-based | Cosine similarity of standardised course features | **Content-Based** model, similar courses |
| 04 Collaborative | Pearson item-item similarity from {a['interactions_after_aggregation']:,} learner-course ratings | **Collaborative** model |
| 05 Hybrid | Z-scores both matrices, blends them (best: 0.2 content / 0.8 collaborative) | **Hybrid** model and weight slider |
| 06 Evaluation | Precision, recall, F1, hit rate, MAP, NDCG, coverage, cold start | Model evaluation tab |
""")
    st.caption("Rating matrix sparsity (training): {:.2f}%. Learners: predicted rating = similarity-weighted average of the learner's own ratings, using positive similarities only.".format(a["sparsity_pct"]))
