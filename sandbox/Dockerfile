# FaultLine sandbox: runs one notebook/script on sampled data with the runtime tracer loaded.
# No network at run time (the runner passes --network none); CPU/memory/time limits come from the
# runner. Build once: `make sandbox` (docker build -t faultline-sandbox sandbox/).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg PIP_NO_CACHE_DIR=1
# libgomp1: the OpenMP runtime lightgbm (and xgboost's CPU build) load; the slim image lacks it
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
    "numpy>=1.26,<3" "pandas>=2.1,<3" "scikit-learn>=1.4,<2" "scipy>=1.11,<2" \
    "matplotlib>=3.8,<4" "seaborn>=0.13,<1" "xgboost>=2,<4" "lightgbm>=4.3,<5" \
    "catboost>=1.2,<2" "imbalanced-learn>=0.12,<1" "statsmodels>=0.14,<1" \
    "nbformat>=5.9" "nbclient>=0.10" "ipykernel>=6.29" "tqdm" "pyyaml"

# The tracer is installed as a sitecustomize hook: it runs in every Python process in the image.
COPY tracer /opt/faultline/tracer
ENV PYTHONPATH=/opt/faultline/tracer
# Kaggle's layout: data under /kaggle/input/<competition> (mounted read-only by the runner), the
# notebook runs in a writable /kaggle/working, so `../input/...` and `submission.csv` both work
RUN useradd -m runner && mkdir -p /kaggle/input /kaggle/working && chown -R runner /kaggle
USER runner
WORKDIR /kaggle/working
ENTRYPOINT ["python", "-m", "faultline_tracer.run"]
