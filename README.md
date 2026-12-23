# Federated Learning Research Platform

The Streamlit app presents the recorded OULAD research outputs and provides an opt-in simulator backed by the reusable Phase 2 modules. The research notebook, PDF report, and equations paper remain the source research documents and are not modified by the app.

## Run locally

From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For core unit tests, install `requirements-dev.txt` and run `pytest -q`.

The dashboard expects OULAD CSVs in `open+university+learning+analytics+dataset/`. New experiments run only after submitting the FL Simulator form. OULAD feature aggregation reads the large VLE log in chunks and can take time. Completed new runs are stored in `experiment_runs/`; saved notebook outputs live separately in `data/recorded/` and are labeled as recorded research results.

The training monitor visualizes completed round history after a synchronous run. The current training method does not calculate local training loss or stream live round updates. Clients are software partitions of the supplied OULAD data; the app does not simulate real network transport, secure aggregation, or differential privacy.
