# Multi-Signal Chunk Selection in RAG

**CT707 · Measuring answer quality degradation under progressive context budget reduction**

[Context Explorer HTML](index.html) · [All 362 questions](results/analysis_merged/results_all.md) · [Filtered 305](results/analysis_merged/results_answerable.md) · [File and figure index](FILES.md) · [Main notebook](notebooks/CT707_Main.ipynb)

How much of a noisy set of passages can a reader discard while still answering a multi-hop question? This experiment holds Qwen2.5-7B-Instruct fixed and compares three ways of selecting context from the same HotpotQA questions.

## Start on a new laptop

Extract the entire ZIP. Open this folder in your terminal. There is no Google Drive mount or machine-specific path to set up.

| Goal | Windows | macOS or Linux |
|---|---|---|
| Explore all saved results offline | Open **index.html** | Open **index.html** |
| Check the release with Python only | `py -3.12 reproduce.py verify` | `python3.12 reproduce.py verify` |
| Rebuild tables, figures and the web app | `py -3.12 start.py` | `python3.12 start.py` |
| Retrain the three sentence classifiers | `py -3.12 start.py refit` | `python3.12 start.py refit` |

The first row works without Python, an internet connection or a GPU. For the other rows, install Python 3.12 with pip and venv. The launcher creates a local `.venv`, installs the CPU dependencies and puts new outputs in `build/`. The first installation needs internet access. A successful replay prints PASS for both question groups and the selector checks. Open `build/index.html` to inspect the regenerated site.

For new Qwen answers, follow [Fresh generation and training](#fresh-generation-and-training). The package includes the trained sentence selector, frozen evaluation data, prompts, generation code and answers. The large external Qwen, BGE and MPNet checkpoints download on demand. Use the Colab notebook if this laptop has no CUDA GPU.

## Repository layout

| Location | Contents |
|---|---|
| `data/` | Frozen 2,000-question corpus, paired IDs, sentence feature arrays and test scores |
| `models/` | Original MLP weights for generation and three CPU-refitted classifier snapshots |
| `src/` | Dataset construction, tuning, training, Qwen inference, merging, statistics, plotting and HTML build |
| `notebooks/` | Main analysis and distributed GPU notebooks |
| `results/raw/` | Baseline, four generation parts and the 80% extension with sentence selections |
| `results/analysis_merged/` | Qwen tables, intervals and charts for both cohorts |
| `results/selector/` | Training, validation, test and hyperparameter results |
| `web/` and `docs/` | Editable website source and the standalone GitHub Pages copy |
| `FILES.md` | Clickable inventory of every file in this package |

The three optional `models/refit/*.joblib` snapshots were produced from the bundled feature caches using scikit-learn 1.8.0. Their dictionaries contain the estimator, feature mean and standard deviation. Replay and Qwen generation never unpickle them. Load serialized Python objects only from a trusted source. The original JSON selector is the default for all Qwen jobs.

![Paired answer quality and exact match](results/analysis_merged/f1_em_vs_budget_all.png)

## Main results

Mean answer F1 on a 0–100 scale. The 100% reference is a single shared run.

| Target | Paragraph relevance | Hand-tuned + MMR | MLP + MMR | MLP exact match | Mean MLP tokens |
|---|---:|---:|---:|---:|---:|
| 100% · shared | 72.8 | 72.8 | 72.8 | 59.1% | 3,478 |
| 80% | 72.4 | 72.6 | 72.7 | 59.1% | 2,796 |
| 60% | 71.8 | 72.1 | 72.3 | 58.0% | 2,119 |
| 40% | 71.5 | 72.1 | 73.7 | 59.1% | 1,436 |
| 20% | 68.5 | 70.6 | 74.2 | 60.8% | 736 |

At 20%, MLP + MMR improved mean F1 by **5.7 points** over paragraph relevance (paired 95% interval +1.9 to +9.6). It improved 54 answers, tied 280 and reduced F1 on 28. The mean rendered context used 78.9% fewer tokens than full context. The difference against full context was +1.4 points (−1.6 to +4.4), so the comparison does not establish superiority over full context.

[CSV with intervals](results/analysis_merged/results_all.csv) · [Paired differences](results/analysis_merged/paired_differences_all.csv) · [Token trade-off](results/analysis_merged/f1_vs_tokens_all.png) · [Selector metrics](results/selector/metrics.txt)

## Website

Open `index.html` directly. The identical `docs/index.html` copy keeps GitHub Pages separate from the research files. The self-contained app uses recorded predictions, with no inference server, API keys or Drive connection. It shows annotated evidence for each question and the recorded sentence selections for 80%. Other compressed runs did not retain sentence traces.

The **Analysis** tab separates sentence classification from merged answer results. It includes precision–recall and ROC curves, learning curves, feature importance, a tuning grid, and the minimum measured budget for a chosen F1 retention target. Moving the threshold updates a test-set simulation. Recorded metrics and CSV exports stay fixed. Curves and threshold counts use scores from the verified CPU refit. The saved operating point uses the original threshold and confusion counts.

For GitHub, upload the **extracted contents** of this folder to the repository root, including the hidden configuration files. Keep `README.md` and `index.html` at the top level. Leave `.venv/` and `build/` on your laptop.

For [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site), select **Settings → Pages → Deploy from a branch → main → /docs**. Copy the published URL from Pages into the repository's About field and replace the HTML link above with the live URL. The usual project URL is `https://OWNER.github.io/REPOSITORY/`. Only `docs/` is the site. Its HTML already contains evaluation text and answers.

## Reproduce the saved experiment

Run commands from the repository root. Python 3.12 was used for the local replay. The first check needs only the standard library.

```bash
python reproduce.py verify
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py replay
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. Alternatively, use [CT707_Main.ipynb](notebooks/CT707_Main.ipynb) with the repository ZIP. No GPU is needed for replay.

- `verify` checks SHA-256 hashes, reconstructs both datasets, rescores answers, validates weights against the recorded fingerprint and checks all merged records against the six raw inputs.
- `replay` recomputes both sets of tables and paired intervals, redraws figures, checks MLP confusion counts against the frozen features, and builds `build/index.html`. Archived selector summaries and the verified refit score vectors supply the diagnostic plots. Figure styling and filenames can differ.
- `site` rebuilds only the web product after verification. NumPy is required for the chart data. After a deliberate site change, copy `build/index.html` to both `index.html` and `docs/index.html` before committing.
- `refit` trains logistic regression, random forest and the MLP again from the saved feature arrays. It writes a separate model card, learning curves, weights and local estimators to `build/refit/`. The tested CPU refit reproduced the parameters in [the trained JSON](models/learned_mlp_t600.json). Numerical details may vary with libraries and hardware.

## Method and coverage

```mermaid
flowchart TD
    A["HotpotQA distractor validation"] --> B["2,000 noisy question contexts"]
    B --> C["600 training and 100 validation questions"]
    C --> D["Nine-feature sentence scorer"]
    B --> E["400 test questions"]
    E --> F["Full context and gold paragraph references"]
    E --> G["Paragraph relevance"]
    E --> H["Hand-tuned score with MMR"]
    E --> I["Learned score with MMR"]
    D --> I
    F --> J["Frozen Qwen reader"]
    G --> J
    H --> J
    I --> J
    J --> K["Paired F1, exact match and token use"]
```

The [compressed corpus](data/hotpot_v4_2000.jsonl.gz) contains original evidence, distractors, filler, keyword echoes and paraphrased duplicates. The first 600 records form the frozen reader pool. The selector trains on zero-based rows 600–1199, validates on 1200–1299 and tests on 0–399. Corpus-level IDF uses all 2,000 rows for feature extraction and the frozen 600 for reader selection. These are internal splits of a constructed benchmark.

| Stage | Count | Inclusion rule |
|---|---:|---|
| Test | 400 | First 400 source records |
| Eligible | 382 | Original sentence-token count at most 6,000 |
| Primary | 362 | Every method, budget and reference present |
| Secondary | 305 | Primary IDs with gold-paragraph answer F1 at least 0.5 |

Each compressed target has 362 paragraph predictions and 382 for each MMR method. Four targets × 1,126 plus two references × 362 yields 5,228 saved predictions. The main table uses 362 × 14 = 5,068 rows. The extra 20 IDs have no full, oracle or relevance records. The 80% point was added after the initial run.

1. BGE scores relevance. The paragraph baseline ranks paragraphs and packs sentences that fit. The hand score combines normalized relevance (60%) and density (40%). Density averages normalized novelty and entity/number signals.
2. The 9 → 16 → 8 → 1 MLP uses three relevance signals, four density signals, log length and first-sentence position. The external validation set selects the classifier by average precision. Its test sentence F1 was 0.618 and average precision was 0.643. These are separate from generated answer F1.
3. Both MMR selectors greedily maximize 0.6 × rescaled score − 0.4 × maximum similarity to already selected sentences. MPNet supplies similarity. The [25-setting grid](results/selector/grid_results.json) used 40%, 20% and 10% evidence recall. The 0.7/0.7 pair led recall. The evaluated 0.6/0.6 pair had lower repetition. The score-only selector diagnostic uses its own historical budgets.
4. Sentences are restored to source order with titles. Formatting adds tokens, so measured context share can exceed the target. Qwen uses 4-bit NF4, greedy decoding and at most 32 new tokens. The oracle reads the original gold paragraphs.
5. Answer F1 uses normalized word overlap. Exact match compares normalized strings. A paired bootstrap resamples question IDs 10,000 times with seed 0. Intervals are per comparison, without multiplicity correction. The filtered analysis conditions on reader performance and is secondary.

## Fresh generation and training

A fresh GPU run downloads [Qwen](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [BGE](https://huggingface.co/BAAI/bge-base-en-v1.5) and [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2). Install a CUDA-enabled PyTorch build for your system. The recorded 80% environment was Tesla T4, CUDA 13.0, torch 2.14.1+cu130, transformers 5.24.1, bitsandbytes 0.51.0, sentence-transformers 5.7.0 and accelerate 1.16.0. Earlier package versions and model revisions were not fully recorded. Fresh generation can change answers. The archived predictions are the reference for exact analysis.

```bash
python -m pip install -r requirements-gpu.txt
python reproduce.py generate --job all --run fresh
python reproduce.py report --run fresh
```

For distributed generation, use [CT707_Friend.ipynb](notebooks/CT707_Friend.ipynb) or replace `all` with one of `baseline`, `1`, `2`, `3`, `4` per worker. Use the same code, data and weights. Combine the five result files and identical run metadata in `build/runs/fresh/` before running `report`. Repeat an interrupted job with the same name to resume complete rows. The coverage mask matches the archived baseline. The report compares new answer text with the archive in `changed.jsonl`.

To recompute features and tuning from the supplied frozen corpus, use a fresh output directory. A fresh upstream data build is optional and depends on source order and tokenizer revision.

```bash
python reproduce.py unpack
python src/model_card.py --data build/hotpot_v4_2000.jsonl --out build/new_selector
python src/gen_dataset.py tune --data build/hotpot_v4_2000.jsonl --out build/grid_results.json
python src/gen_dataset.py build --n 2000 --seed 42 --out build/new_data.jsonl
```

To use a new selector, pass `--weights build/new_selector/learned_mlp_t600.json` and a new `--run` name to every generation job. The default is the archived MLP. Model training never changes the frozen reader.

## Sources and reuse

The dataset adapts [HotpotQA](https://hotpotqa.github.io/) by Zhilin Yang et al. (2018), [paper](https://aclanthology.org/D18-1259/), and underlying Wikipedia material. The adapted text, including passages embedded in the website, is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes include sampling, distractor selection, paraphrasing, filler, duplication and new budget metadata. Source titles and question IDs are retained. Synthetic passages are evaluation inputs and can contain inaccuracies.

The embedded Inter font is covered by the [SIL Open Font License](web/OFL.txt). Model weights downloaded from external providers remain subject to their respective terms. No additional license for the original project code is declared here.

