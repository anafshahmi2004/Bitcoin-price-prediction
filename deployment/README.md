# Bitcoin Next-Day Direction Predictor

Streamlit app serving the best model from `Bitcoin price Pred.ipynb`.

## Files
- `app.py`: the web app
- `model.joblib`, `scaler.joblib`: trained model and scaler, exported by the notebook
- `model_info.json`: model name, feature order and test metrics
- `requirements.txt`: pinned dependencies (must match the versions used to train)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open http://localhost:8501

## Deploy free on Streamlit Community Cloud
1. Push this `deployment/` folder to a GitHub repository.
2. Go to https://share.streamlit.io, sign in with GitHub, and click **Create app**.
3. Pick the repo and branch, and set **Main file path** to `app.py` (or `deployment/app.py` if the folder is inside a bigger repo).
4. Click **Deploy**. You'll get a public URL in a minute or two.

## Re-training
Re-run the notebook end to end. The last cells overwrite `model.joblib`, `scaler.joblib` and `model_info.json`.
