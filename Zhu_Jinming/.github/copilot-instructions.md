# Copilot / AI agent quick instructions for this repository

Brief, actionable notes to help coding agents be productive in this codebase.

1. Big picture
- This repo implements the BCCL-CSA 2026 Task1 (monolingual sentiment + emotion) baseline and training pipeline. The Task1 implementation lives under [task1](task1/README.md).
- Core flow: data in [release_data/task1](release_data/task1) → preprocessing/loading in [task1/src/data.py](task1/src/data.py) → model in [task1/src/model.py](task1/src/model.py) → training in [task1/src/train.py](task1/src/train.py) → outputs under [task1/outputs](task1/outputs).

2. Entrypoints and common commands
- One-shot train zh+en: `python task1/run_all.py` (uses `TrainConfig` from [task1/src/config.py](task1/src/config.py)).
- Train single language: `python task1/train.py --lang zh` (or `--lang en`).
- Evaluate checkpoint: `python task1/evaluate.py --lang zh --split dev`.
- Predict/generate submission: `python task1/predict.py --lang both` (writes to `task1/outputs/predictions`).
- Fast offline baseline: `python task1/baseline.py --lang both`.

3. Project-specific conventions and gotchas
- Models: the code prefers locally-downloaded HF checkpoints under the top-level `models/` directory. Local HF repo ids are mapped to directories by replacing `/` with `--` (see `local_model_dir()` in [task1/src/config.py](task1/src/config.py)).
- Offline mode: loaders set `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` and call AutoTokenizer/AutoModel with `local_files_only=True`. If model files are missing, `ensure_local_model()` raises a clear error with steps to download via `task1/download_model.py`.
- Tokenizer: `mDeBERTa` tokenizers require `sentencepiece` and `protobuf`; `data.load_tokenizer()` validates this and raises a user-facing message.
- Checkpoints are saved to `task1/outputs/{lang}_best/` with `model.pt`, `train_config.json`, and tokenizer files. `predict.py` and `evaluate.py` expect this layout.

4. Architecture notes an agent should preserve
- Multi-task heads: `MultiTaskSentimentModel` returns `sentiment_logits`, `sentiment_point`, `emotion_probs` (see [task1/src/model.py](task1/src/model.py)). Loss combines CE for labels, MSE for point, KL for emotion (`multitask_loss`).
- Data format: JSONL records with `id`, `text`, `sentiment` (with `label` and `point`), and `emotion` (7 keys). `data.read_jsonl()` and `SentimentDataset` implement loading/normalization.
- Scoring: official score composition lives in `OFFICIAL_SCORE_WEIGHTS` in [task1/src/config.py](task1/src/config.py); metrics are computed in [task1/src/metrics.py](task1/src/metrics.py).

5. Developer workflows and shortcuts
- Preferred environment: Python 3.10+, CUDA optional. Requirements in [task1/requirements.txt](task1/requirements.txt).
- Download HF models once into `models/` (recommended) using `python task1/download_model.py` or set `HF_ENDPOINT` for mirrors. The code will prioritize local models over remote.
- CPU servers: `train.py` reduces batch size automatically when device is CPU; protect against silent OOM by keeping small batches.

6. Integration points and external dependencies
- HuggingFace model weights and tokenizers (transformers, sentencepiece). The repository expects either local `models/` or network access to HF (mirror recommended via `HF_ENDPOINT`).
- Scikit-learn is used for the lightweight baseline (`task1/src/baseline_sklearn.py`).

7. Helpful examples for edits
- To change how models are resolved, edit `resolve_model_path()` / `ensure_local_model()` in [task1/src/config.py](task1/src/config.py).
- To alter training loss weights, edit `TrainConfig.loss_weights` default or pass a modified `TrainConfig` to `train()` in [task1/src/train.py](task1/src/train.py).
- To add a new evaluation metric, follow existing patterns in [task1/src/metrics.py](task1/src/metrics.py) and integrate it into `evaluate_model()` in [task1/src/train.py](task1/src/train.py).

8. When running or debugging, check these locations first
- Model resolution errors: trace in `task1/src/config.py` and `task1/src/data.py` (tokenizer loaders).
- Training failures / OOM: look at `task1/src/train.py` (gradient accumulation, batch adjustments) and checkpoint save logic in `TrainConfig.checkpoint_dir()`.
- Prediction mismatch / ordering issues: `task1/src/predict.py` sorts predictions by original `id` order before writing.

9. What NOT to change without tests
- Don't change the expected `outputs/{lang}_best/` checkpoint layout or `train_config.json` keys without updating `predict.py`/`evaluate.py`.

If any section is unclear or you want more examples (e.g., minimal patch to add a new metric), tell me which area to expand. — Thanks!
