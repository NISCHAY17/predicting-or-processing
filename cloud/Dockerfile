FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY cloud ./cloud
COPY feedback ./feedback
COPY learning ./learning

RUN pip install --no-cache-dir \
    "polars>=1.18.0" \
    "pyarrow>=18.0.0" \
    "pandas>=2.2.0" \
    "gcsfs>=2024.10.0" \
    "google-cloud-storage>=2.18.0" \
    "numpy>=2.0.0" \
    "scipy>=1.14.0" \
    "scikit-learn>=1.5.0" \
    "pydantic>=2.9.0" \
    "xgboost>=2.1.0" \
    "torch>=2.4.0" \
    "chronos-forecasting>=3.0" \
    "granite-tsfm @ git+https://github.com/ibm-granite/granite-tsfm.git"

ENTRYPOINT ["python", "-m", "learning.adaptive_pipeline"]
