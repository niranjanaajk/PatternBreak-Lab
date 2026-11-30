# PatternBreak Lab 🌿

A constraint-safe contextual bandit recommendation prototype for **fictional** student-wellness scenarios. This is a synthetic-only research demonstration; not mental-health treatment, diagnosis, or crisis support. Do not input personal health data.

## Open the hosted app
The deployment link will be added after Streamlit Community Cloud deployment is complete.

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Reproduce results
```bash
python simulate.py
```
This recreates the research result CSVs and metrics from 5 seeds × 70 fictional personas × 70 days. No human participants or health records were used.

## Streamlit Community Cloud
At https://share.streamlit.io/ choose **Create app**, select repository `niranjanaajk/PatternBreak-Lab`, branch `main`, and main file `app.py`. Deploy. All CSV and JSON files that the online app reads are committed under `results/`.

### Research team
Niranjanaa Jayakumar, Susmitha Sama, Samrithi Rohta — CS7375 Artificial Intelligence, Kennesaw State University.
