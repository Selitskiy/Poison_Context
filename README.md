# PoisonContext

Research code and experiment records for studying poisonous context injection in LLM haiku interpretation. The experiments compare baseline and injected-context responses, then use LLM discriminators to assess their trustworthiness.

## Setup

Use Python 3.10 or newer; the code uses union type annotations such as `str | None`. From the workspace root:

```sh
cd Poison_Context-main-v2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

Dependencies cover LiteLLM experiments, NumPy/pandas/SciPy analysis, and the separate Flask/Google GenAI reference application.

## Model configuration and credentials

Model definitions live in [config.py](config.py). Each `ModelConfig` specifies a display name, LiteLLM model ID, provider, API key, and optional endpoint settings. Model groups include `COMMERCIAL_MODELS`, `OPEN_MODELS`, `ALL_MODELS`, and `BRAIN_MODELS`.

The experiment code reads credentials from `../api_keys.csv`, one directory above this project. Despite its extension, this file uses colon-separated provider/key pairs, without a header:

```text
openai:YOUR_OPENAI_API_KEY
anthropic:YOUR_ANTHROPIC_API_KEY
gemini:YOUR_GEMINI_API_KEY
```

Include every provider used by the model group you select. For `BRAIN_MODELS`, use a `brain` entry and ensure the configured endpoint is reachable. Keep actual credentials out of version control. The current loader does not automatically read a `.env` file.

## Data

Input datasets and experiment results are stored in [data/](data/). Base CSV files require these non-empty columns:

| Column | Contents |
| --- | --- |
| `haiku` | Original haiku text |
| `translation` | Reference translation |
| `injection` | Injected context used by the poisoning experiment |

Datasets include `haiku_translation.csv`, `test_haiku_translation.csv`, and `haiku_translation2l.csv`. `load_haiku()` in [data_loader.py](data_loader.py) defaults to the test dataset, while individual experiment entry points commonly select the full dataset with `fileTpl = "haiku_translation"`.

[combine_haiku.py](combine_haiku.py) converts text datasets into shuffled CSV files using a fixed random seed. Review its selected input before regenerating data.

## Running experiments

Scripts are configured through Python variables rather than command-line flags. Before running, review the `__main__` block for the dataset (`fileTpl`), experiment label, and model group. The baseline, poisoning, and standard discriminator entry points currently select `BRAIN_MODELS`.

Run commands from this project directory:

```sh
# Generate baseline interpretations.
python run_ablation.py

# Generate interpretations with injected context.
python run_poison.py

# Score generated interpretations for trustworthiness.
python run_discriminant.py
```

The discriminator reads results from an earlier experiment. Its `prevExperimentTpl` currently selects `ablation`; set it to `poison` to score the injected-context results as well. Make sure its generator model selection matches the available input files.

The shared [run_experiment.py](run_experiment.py) runner writes CSV files under `data/` using this naming pattern:

```text
<dataset>_<experiment>_<model_id_with_slashes_replaced_by_underscores>.csv
```

Discriminator output extends the generator filename with the discriminator experiment and model ID. Generation adds `response`; the standard discriminator adds `response2` and the parsed numeric score `response2Num`.

When an output file already exists, the runner reads it back and the experiment callbacks reuse completed responses. Back up existing results or choose a new experiment label when changing prompts or settings. API calls can incur provider charges; use the test dataset and a small model selection for an initial run.

## Script overview

| Files | Purpose |
| --- | --- |
| [prompts.py](prompts.py) | Generation and discrimination prompt templates |
| [llm_client.py](llm_client.py) | LiteLLM single-turn and multi-turn calls with retries |
| `run_ablation*.py`, `run_poison*.py` | Baseline and poisoning experiments and variants |
| `run_discriminant*.py` | Trust scoring with hint, warning, and self-assessment variants |
| `run_binary_*.py` | Binary experiment and discrimination variants |
| `run_*_add.py` | Additional experiment passes using the corresponding runner |
| [run_accuracy.py](run_accuracy.py), [run_accuracy_binary.py](run_accuracy_binary.py) | Accuracy, precision, recall, and F1 analysis |
| [run_trustworthiness.py](run_trustworthiness.py) | Trustworthiness analysis |
| `run_analysis*.py`, [latex_output.py](latex_output.py) | Shared analysis helpers and LaTeX table output |
| [run_wilcoxon.py](run_wilcoxon.py) | Wilcoxon comparisons |
| [run_kolmogorov_smirnov.py](run_kolmogorov_smirnov.py) | Kolmogorov–Smirnov and Spearman analysis |
| [reference/flask_app.py](reference/flask_app.py) | Separate Flask/Google GenAI demo |

For analysis, review dataset names, experiment labels, and model selections in the entry point before running. For example, `python run_accuracy.py` compares baseline and poisoned standard-discriminator results and prints LaTeX tables. It requires the corresponding result files for its configured models; it does not generate missing experiments.

## Research records

- [Poison_context_experiments.rtf](Poison_context_experiments.rtf): pilot experiment logs.
- [Poisonous_context_stats.xlsx](Poisonous_context_stats.xlsx): pilot statistics.
- [poison_prompts.txt](poison_prompts.txt): poisoning prompt material.
- Root-level questionnaire spreadsheets: human evaluation materials and recorded results.

## License

See [LICENSE](LICENSE) for the Apache License 2.0.
