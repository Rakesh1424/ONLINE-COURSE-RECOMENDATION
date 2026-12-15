# Course Recommendation System (Streamlit)

Built from the six project notebooks:
01 Data Cleaning -> 02 Feature Engineering -> 03 Content-Based -> 04 Collaborative -> 05 Hybrid -> 06 Evaluation

## Files
- app.py               Streamlit app (5 tabs)
- recommender.py       loads artifacts and produces recommendations
- pipeline.py          the notebooks' logic as functions
- build_artifacts.py   re-runs notebooks 01-06 and rewrites ./artifacts
- artifacts/           model files the app reads (similarity matrices, ratings, evaluation tables)
- data/                raw dataset (only needed to rebuild artifacts)

## Run locally
    python -m venv venv
    venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

## Rebuild the model files (optional)
    python build_artifacts.py data/online_course_recommendation.csv

## Deploy (Streamlit Community Cloud)
Push this folder to a public GitHub repo, then on share.streamlit.io choose
the repo, branch main and main file app.py.
