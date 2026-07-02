# Shipment On-Time Delivery Predictor

A Streamlit app that serves the tuned Keras ANN from `Shipment_On_Time_ANN_Project.ipynb`
to predict whether an e-commerce shipment will arrive on time.

## Files

```
.
├── app.py              # Streamlit app
├── model.keras          # trained Keras model
├── preprocessor.pkl     # fitted sklearn ColumnTransformer
├── threshold.pkl        # tuned decision threshold
├── requirements.txt     # Python dependencies
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## Deploy to Streamlit Community Cloud (free)

1. Create a new **public** GitHub repo and push these 6 files to it
   (`app.py`, `model.keras`, `preprocessor.pkl`, `threshold.pkl`,
   `requirements.txt`, `README.md`) — all in the repo root.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **"New app"**, pick your repo/branch, set the main file path to
   `app.py`, and click **Deploy**.
4. Streamlit Cloud installs `requirements.txt` and launches the app —
   you'll get a public `https://<your-app>.streamlit.app` URL.

That's it — no Dockerfile or server config needed for Streamlit Community
Cloud; it handles the build for you from `requirements.txt`.

### Alternative: deploy anywhere with Docker

If you'd rather deploy to Render, Railway, Fly.io, AWS, etc., add this
`Dockerfile` to the repo root:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:

```bash
docker build -t shipment-app .
docker run -p 8501:8501 shipment-app
```

## Notes

- **Version matching:** `preprocessor.pkl` was pickled with the scikit-learn
  version in your training environment. If Streamlit Cloud installs a
  different scikit-learn version, unpickling can throw warnings or, rarely,
  errors. If you hit issues, pin the exact version you trained with in
  `requirements.txt` (check it via `import sklearn; sklearn.__version__` in
  your notebook) instead of the loose `>=` pin.
- **Large files / Git LFS:** `model.keras` is small here, but if you retrain
  with a bigger architecture and the file exceeds ~100MB, GitHub will reject
  a normal push — use [Git LFS](https://git-lfs.github.com/) in that case.
- The app reconstructs the same `Discount_pct` and `Cost_per_gram` engineered
  features used during training before calling `preprocessor.transform()`,
  so the feature set going into the model matches training exactly.
- Target encoding (from the original dataset): `1` = shipment did **not**
  reach on time (late), `0` = reached on time.
