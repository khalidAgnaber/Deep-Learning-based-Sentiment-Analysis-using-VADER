# Sentiment Analysis (VADER + Keras) — Project README

Overview
- This workspace contains a Jupyter/Colab notebook that implements a sentiment-analysis pipeline using VADER-derived token scores as input features to a Keras neural network. The notebook trains an "enhanced" model, saves it, and contains a test script to produce a competition-style prediction CSV.

Key files
- [SENTIMENT_ANALYSIS.ipynb](SENTIMENT_ANALYSIS.ipynb) — Primary notebook with preprocessing, model training, saving, and test/prediction code. See documented symbols below (all referenced symbols are defined in this notebook).
- [my_enhanced_model.keras](my_enhanced_model.keras) — Saved enhanced model (Keras native format) produced by the notebook.
- [my_trained_model.h5](my_trained_model.h5) — Legacy HDF5 model (present in workspace).
- [test_pred_enhanced_model.csv](test_pred_enhanced_model.csv) — Example output CSV (predictions from the enhanced model).
- [test_predictions_first_model.csv](test_predictions_first_model.csv) — Example output CSV (predictions from the first baseline model).

Notebook: main components & important symbols
- Data load & configuration
  - [`FILE_PATH_TEST`](SENTIMENT_ANALYSIS.ipynb) — path to the test CSV used in the notebook (default: `"/content/test.csv"`).
  - [`MODEL_PATH`](SENTIMENT_ANALYSIS.ipynb) — path to the saved Keras model used for inference (default: `"/content/my_enhanced_model.keras"`).

- Preprocessing
  - [`test_df`](SENTIMENT_ANALYSIS.ipynb) — pandas DataFrame loaded from `FILE_PATH_TEST`. Example columns observed: `['desc_id', 'source_name', 'review_text', 'is_accessibility', 'cleanText']`.
  - [`text_to_vader_scores`](SENTIMENT_ANALYSIS.ipynb) — function that maps tokenized text to a list of VADER lexicon scores (uses [`vader_lex`](SENTIMENT_ANALYSIS.ipynb) derived from SentimentIntensityAnalyzer).
  - [`vader_lex`](SENTIMENT_ANALYSIS.ipynb) and [`analyzer`](SENTIMENT_ANALYSIS.ipynb) — the NLTK VADER lexicon and SentimentIntensityAnalyzer instance (note: `nltk.download('vader_lexicon')` is called).
  - [`max_len_training`](SENTIMENT_ANALYSIS.ipynb) — padding length used during training (set to `681` in the notebook).
  - [`pad_sequence`](SENTIMENT_ANALYSIS.ipynb) — pads or truncates VADER-score sequences to `max_len_training`.
  - [`X_test`](SENTIMENT_ANALYSIS.ipynb) — final NumPy array used for model.predict; shape example: `(594, 681)`.

- Model load & inference
  - [`loaded_model`](SENTIMENT_ANALYSIS.ipynb) — model loaded from `MODEL_PATH` via `keras.models.load_model`.
  - [`test_probs`](SENTIMENT_ANALYSIS.ipynb) — model output probabilities from `loaded_model.predict(X_test)`.
  - [`test_preds`](SENTIMENT_ANALYSIS.ipynb) — binary predictions computed as `(test_probs >= 0.5).astype(int).flatten()` (threshold = 0.5).

- Save predictions & validation
  - [`OUTPUT_FILE`](SENTIMENT_ANALYSIS.ipynb) — output CSV path used in the notebook (example: `"/content/test_predictions2.csv"`).
  - [`submission_df`](SENTIMENT_ANALYSIS.ipynb) — DataFrame with final submission columns `["id", "Vader_Binary_Sentiment"]`. If `test_df` has an `id` column it is used, otherwise the notebook creates a numeric index.
  - The notebook validates:
    - expected number of rows (`expected_rows = 594`)
    - expected columns `["id", "Vader_Binary_Sentiment"]`
  - Example logged messages show: Predictions completed, file saved, and submission format correct.

Training / model saving
- The notebook also contains training cells (history plotting, training logs). The enhanced model is saved with:
  - `model.save("/content/my_enhanced_model.keras")` — prefer native Keras (`.keras`) format (warning about legacy HDF5 appears when saving as `.h5`).

Dependencies
- Python 3.x, recommended packages:
  - pandas, numpy, tensorflow, keras, nltk, matplotlib
- Example pip install:
  - pip install pandas numpy tensorflow nltk matplotlib

How to run (high level)
1. Open [SENTIMENT_ANALYSIS.ipynb](SENTIMENT_ANALYSIS.ipynb) in Jupyter or Google Colab.
2. Ensure `FILE_PATH_TEST` points to the test CSV you want to evaluate and `MODEL_PATH` points to a saved Keras model (e.g., [my_enhanced_model.keras](my_enhanced_model.keras)).
3. Run preprocessing cells (VADER download -> `text_to_vader_scores` -> `pad_sequence`) to build `X_test`.
4. Run the inference cell that loads the model (`loaded_model`) and computes `test_probs` and `test_preds`.
5. Run the save cell to generate `submission_df` and export to `OUTPUT_FILE`.
6. Check logged validation lines to confirm expected rows/columns.

Notes, assumptions & gotchas
- Padding length must match the value used in training (`max_len_training = 681`). Mismatch will cause shape errors on predict.
- The pipeline converts text to VADER token scores (numerical sequence) rather than using raw text embeddings or tokenizers.
- Binary threshold is fixed at 0.5 in the notebook; adjust if a different decision boundary is needed.
- The notebook creates `id` automatically if not present; final CSV column order is validated exactly.
- If you need to reproduce training, inspect training cells in [SENTIMENT_ANALYSIS.ipynb](SENTIMENT_ANALYSIS.ipynb) and confirm dataset and hyperparameters there.