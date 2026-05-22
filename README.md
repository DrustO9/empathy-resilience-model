# empathy-resilience-model

Multi-parameter **psychometric prediction model** for the Deloitte case study. Combines
survey-based features with NLP-derived signal from open-ended responses to predict an
empathy / resilience composite for employees.

## What it does

- Ingests **15+ input variables** — Likert-scale items, demographic features, and open-text
  responses.
- Two-branch model:
  - **LSTM branch** for the open-text inputs (tokenised, embedded, sequence-encoded).
  - **Dense branch** for the structured survey features.
- Concatenated representations feed a small head that emits both a **classification** head
  (binary outcome) and a **regression** head (continuous composite).
- Adds a transformer-based comparison branch for the text representation.

## Why it's interesting

Most psychometric work is purely Likert-scale regression. Adding NLP over the open-ended
responses — where employees say *why* they feel a certain way — gives the model signal that
the numbered survey questions miss. The combined model also lets us compare LSTM vs.
transformer encoders on the same text input in a real applied setting.

## Tech stack

- **TensorFlow / Keras** — LSTM, transformer-style attention block, dense heads
- **Hugging Face transformers** (optional, for the transformer branch)
- **scikit-learn** — preprocessing, metrics
- **pandas, NumPy** — data wrangling
- **matplotlib, seaborn** — diagnostics

## How to run

> Code is still being pushed to this repo. Once committed:

```bash
pip install tensorflow transformers scikit-learn pandas numpy matplotlib seaborn jupyter
jupyter notebook
```

Open the main notebook and `Run All`.

## Key results

| Metric | Value |
|---|---|
| Classification accuracy | **78 %** |
| Regression R² | **0.995** |
| Input variables | 15+ |

> 📷 *Training curves, attention heatmaps, confusion matrix — coming.*

## License

MIT (add a `LICENSE` file if you want this enforced).
