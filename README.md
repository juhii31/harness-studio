# Harness Studio

An AI Agent Harness with ML-based execution time prediction, designed for reliable and observable agent execution.

## Features

- Agent execution engine with tool registration and execution
- Exponential backoff and retry mechanisms
- Execution tracing and checkpoint-based recovery
- Telemetry collection and ML dataset generation
- Regression models with hyperparameter tuning
- Gradient Boosting-based execution time prediction
- Model persistence and inference using Joblib
- REST APIs for background task execution and status tracking
- Predicted vs actual execution time monitoring

## Tech Stack

Python, FastAPI, Pydantic, Scikit-learn, Pandas, NumPy, Joblib, Uvicorn, Git

## Getting Started

```bash
pip install -r requirements.txt
python -m ml.generate_dataset
python -m ml.prepare_dataset
python -m ml.tune_models
python -m ml.save_model
python -m uvicorn backend.api:app --reload
```

API documentation: http://127.0.0.1:8000/docs

## Upcoming Features

- PostgreSQL-based persistent task storage
- Redis Streams and distributed workers
- ML-based task scheduling
- React dashboard
- Docker deployment

## Project Status

Under active development. Currently supports simulated agent workloads and ML-based latency prediction.