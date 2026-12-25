# Repository inventory

All paths below are included in the release. The 362-question figures are the primary results. The 305-question figures also appeared under the original final_figures folder. Duplicate figures are omitted. The two HTML copies serve local use and GitHub Pages.

## Website

- [Offline application](index.html)
- [GitHub Pages application](docs/index.html)

## Website source

- [analysis.js](web/analysis.js)
- [analysis.css](web/analysis.css)

- [400.woff](web/400.woff)
- [700.woff](web/700.woff)
- [OFL.txt](web/OFL.txt)
- [layout.html](web/layout.html)
- [ui.js](web/ui.js)

## Notebooks

- [CT707_Friend.ipynb](notebooks/CT707_Friend.ipynb)
- [CT707_Main.ipynb](notebooks/CT707_Main.ipynb)

## Experiment and analysis

- [chart_data.py](src/chart_data.py)

- [analyze_results.py](src/analyze_results.py)
- [answer_plots.py](src/answer_plots.py)
- [build_site.py](src/build_site.py)
- [gen_dataset.py](src/gen_dataset.py)
- [make_figures.py](src/make_figures.py)
- [merge_results.py](src/merge_results.py)
- [model_card.py](src/model_card.py)
- [run_qwen.py](src/run_qwen.py)
- [selector_report.py](src/selector_report.py)

## Data and features

- [hotpot_v4_2000.jsonl.gz](data/hotpot_v4_2000.jsonl.gz)
- [paired_ids.txt](data/paired_ids.txt)

## Frozen features and refit scores

- [features_test_0_400.npz](data/features/features_test_0_400.npz)
- [features_train_600_1200.npz](data/features/features_train_600_1200.npz)
- [features_val_1200_1300.npz](data/features/features_val_1200_1300.npz)
- [refit_test_scores.npz](data/features/refit_test_scores.npz)

## Trained selector

- [learned_mlp_t600.json](models/learned_mlp_t600.json)

## CPU-refitted classifiers

- [model_lr.joblib](models/refit/model_lr.joblib)
- [model_mlp.joblib](models/refit/model_mlp.joblib)
- [model_rf.joblib](models/refit/model_rf.joblib)

## Predictions by job

- [baseline.jsonl](results/raw/baseline.jsonl)
- [part_1.jsonl](results/raw/part_1.jsonl)
- [part_2.jsonl](results/raw/part_2.jsonl)
- [part_3.jsonl](results/raw/part_3.jsonl)
- [part_4.jsonl](results/raw/part_4.jsonl)
- [v4f_80.jsonl](results/raw/v4f_80.jsonl)

## Merged predictions and coverage

- [coverage.json](results/coverage.json)
- [results_paired_362q.jsonl](results/results_paired_362q.jsonl)
- [results_v4f_merged.jsonl](results/results_v4f_merged.jsonl)

## Primary figures

- [fig1_quality_vs_budget.png](results/analysis_merged/figures_all/fig1_quality_vs_budget.png)
- [fig2_context_needed.png](results/analysis_merged/figures_all/fig2_context_needed.png)
- [fig3_gain_over_baseline.png](results/analysis_merged/figures_all/fig3_gain_over_baseline.png)
- [fig5_average_over_budgets.png](results/analysis_merged/figures_all/fig5_average_over_budgets.png)

## Oracle-filtered figures

- [fig1_quality_vs_budget.png](results/analysis_merged/figures/fig1_quality_vs_budget.png)
- [fig2_context_needed.png](results/analysis_merged/figures/fig2_context_needed.png)
- [fig3_gain_over_baseline.png](results/analysis_merged/figures/fig3_gain_over_baseline.png)
- [fig5_average_over_budgets.png](results/analysis_merged/figures/fig5_average_over_budgets.png)

## Answer tables and additional figures

- [f1_em_vs_budget_all.png](results/analysis_merged/f1_em_vs_budget_all.png)
- [f1_em_vs_budget_answerable.png](results/analysis_merged/f1_em_vs_budget_answerable.png)
- [f1_vs_tokens_all.png](results/analysis_merged/f1_vs_tokens_all.png)
- [f1_vs_tokens_answerable.png](results/analysis_merged/f1_vs_tokens_answerable.png)
- [paired_differences_all.csv](results/analysis_merged/paired_differences_all.csv)
- [paired_differences_answerable.csv](results/analysis_merged/paired_differences_answerable.csv)
- [results_all.csv](results/analysis_merged/results_all.csv)
- [results_all.md](results/analysis_merged/results_all.md)
- [results_answerable.csv](results/analysis_merged/results_answerable.csv)
- [results_answerable.md](results/analysis_merged/results_answerable.md)
- [summary_all.json](results/analysis_merged/summary_all.json)
- [summary_answerable.json](results/analysis_merged/summary_answerable.json)

## Selector diagnostics

- [01_mlp_train_validation_test.png](results/selector/figures/01_mlp_train_validation_test.png)
- [02_model_comparison.png](results/selector/figures/02_model_comparison.png)
- [03_confusion_matrices.png](results/selector/figures/03_confusion_matrices.png)
- [04_train_vs_test_metrics.png](results/selector/figures/04_train_vs_test_metrics.png)
- [05_pr_roc.png](results/selector/figures/05_pr_roc.png)
- [06_learning_curve.png](results/selector/figures/06_learning_curve.png)
- [07_feature_importance.png](results/selector/figures/07_feature_importance.png)
- [08_selection_by_budget.png](results/selector/figures/08_selection_by_budget.png)
- [09_mlp_architecture.png](results/selector/figures/09_mlp_architecture.png)
- [10_alpha_lambda_grid.png](results/selector/figures/10_alpha_lambda_grid.png)

## Training metrics and tuning

- [all_model_splits.csv](results/selector/all_model_splits.csv)
- [grid_results.json](results/selector/grid_results.json)
- [metrics.csv](results/selector/metrics.csv)
- [metrics.json](results/selector/metrics.json)
- [metrics.txt](results/selector/metrics.txt)
- [mlp_comparison.csv](results/selector/mlp_comparison.csv)

## Verification workflow

- [verify.yml](.github/workflows/verify.yml)

## Root files

- [FILES.md](FILES.md)

- [.gitattributes](.gitattributes)
- [.gitignore](.gitignore)
- [README.md](README.md)
- [SHA256SUMS](SHA256SUMS)
- [reproduce.py](reproduce.py)
- [start.py](start.py)
- [requirements-gpu.txt](requirements-gpu.txt)
- [requirements.txt](requirements.txt)
