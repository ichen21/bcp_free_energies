# Rapid neural network prediction of block copolymer free energies

This repository contains the datasets, trained neural network models, and analysis scripts associated with the manuscript *Rapid neural network prediction of block copolymer free energies*. The provided code reproduces the model training, free-energy prediction, interpretability analyses, and figures presented in the paper.

## Datasets

The `datasets/` directory contains all simulation derived inputs and reference free energies used for model training, validation, testing, and downstream analysis. If the raw simulation data is needed, please contact us (see below) for the relevant files.

### `datasets/model_training/` (Hosted on Zenodo)

Due to file size limits, the model training dataset is hosted on Zenodo at [https://zenodo.org/records/23749838](https://zenodo.org/records/23749838). Before running the training or analysis scripts, download and extract the archive into `datasets/model_training/`. Once extracted, it contains the per-chain energetic descriptors and reference free-energy targets generated from dissipative particle dynamics (DPD) simulations of freely jointed chain block copolymers:

* `dens3/` and `dens5/`: per-chain datasets at bead number densities $$\rho = 3$$ and $$\rho = 5$$, respectively. For each chain architecture (e.g. `A9B9`, `A14B4`), the following CSV files are provided:
  * `{chain}_meanEAB.csv`, `{chain}_stdEAB.csv`: per-bead mean and standard deviation of the heterogeneous (A-B) interaction energy.
  * `{chain}_meanEH.csv`, `{chain}_stdEH.csv`: per-bead mean and standard deviation of the homogeneous (A-A, B-B) interaction energy.
  * `{chain}_meanEK.csv`, `{chain}_stdEK.csv`: per-bead mean and standard deviation of the bonded spring energy.
  * `{chain}_covEAB.csv`, `{chain}_covEH.csv`, `{chain}_covEK.csv`: bonded-pair covariances along the chain backbone for each energy component.
  * `{chain}_alpha.csv`: scalar DPD repulsion parameter $$\alpha$$ for each sample.
  * `{chain}_dF.csv`: reference excess free energy $$\Delta F$$ relative to $$\chi N = 0$$, computed via the stratified Bennett Acceptance Ratio (BAR) procedure.

* The chain architectures are partitioned into strictly disjoint training ($N \in \{10, 13, 15, 17, 20\}$), validation ($N \in \{12, 16\}$), and testing ($N \in \{14, 18\}$) sets by `hp_opt_model_training.py`, ensuring no chain architecture or simulation trajectory is shared across splits (Table 1 of the manuscript).

### `datasets/brute_force_dF/`

Pre-computed brute-force BAR free-energy estimates for the four chain architectures used in the comparison study (Section 4.3 of the manuscript). Each subdirectory contains files of the form `{alpha}_BFdF.csv`, where `{alpha}` is the repulsion parameter. Subdirectories:

* `dens3_A9B9/`, `dens3_A14B4/`: brute-force estimates at $$\rho = 3$$.
* `dens5_A9B9/`, `dens5_A14B4/`: brute-force estimates at $$\rho = 5$$.

### `datasets/parallel_free_energy_predictions.csv`

Pre-computed sliding-window $$\Delta F$$ predictions for the morphological transition experiment described in Section 4.4. Rows correspond to individual polymer chains and columns correspond to sliding-window starting frames sampled every 100 simulation time steps. The trajectory captures an equilibrated $$A_{10}B_{10}$$ lamellar system that is instantaneously converted to $$A_{14}B_6$$ at frame $5\times 10^5$ and subsequently relaxes through a metastable perforated lamellar intermediate to the equilibrium cylindrical morphology.

## Models

The `models/` directory contains the four trained feed-forward neural networks compared in the manuscript, each corresponding to a progressively richer statistical-moment input-feature set as defined in Table 4. The naming convention encodes the included features:

| Directory | Manuscript label | Input features |
| --- | --- | --- |
| `alpha_dF_model/` | (i) | $$\alpha$$ |
| `alpha_AB_H_K_dF_model/` | (ii) | $$\alpha$$, $$\{\mathbb{E}[\cdot]\}$$ |
| `alpha_AB_H_K_std_dF_model/` | (iii) | $$\alpha$$, $$\{\mathbb{E}[\cdot]\}$$, $$\{\sigma[\cdot]\}$$ |
| `alpha_AB_H_K_std_cov_dF_model/` | (iv) | $$\alpha$$, $$\{\mathbb{E}[\cdot]\}$$, $$\{\sigma[\cdot]\}$$, $$\{\mathrm{Cov}[\cdot,\cdot]\}$$ |

Each model directory contains:

* `best_model.keras`: trained Keras model file. Use this artifact for inference.
* `best_hparams.json`: optimized hyperparameters identified by the random search.
* `test_report.json`: evaluation metrics (MSE, MAE) on the held-out test set.
* `trials_sorted.csv`: full record of hyperparameter search trials, sorted by validation loss.
* `parity_data/`: precomputed predictions on the training and test sets, including `train_parity.csv`, `test_parity.csv`, and `parity_summary.json`.

Model (iii), located at `models/alpha_AB_H_K_std_dF_model/best_model.keras`, is the recommended model for inference and is used by all downstream analysis scripts.

## Analysis

The `analysis/` directory consolidates all generated figures, interpretability outputs, and quantitative benchmark results reported in the manuscript:

### `analysis/plots/`

Stores the figures produced by the analysis scripts:

* `energy_autocorrelation.png`, `energy_autocovariance_single.png`: temporal autocorrelation and autocovariance of the per-bead energy descriptors (Figure 3).
* `all_models_parity_grid.png`: 2x2 parity-plot grid comparing models (i)-(iv) across the strictly disjoint training and testing splits (Figure 4).
* `dens3_1000A14B4_predicted_vs_true_dF.png`, `dens3_1000A16B2_predicted_vs_true_dF.png`: interior versus extreme-composition boundary parity comparisons (Figure 5).
* `gradient_results/`: per-bead signed gradient averages (`gradient_avg_full_dataset.png`, Figure 7) and parameter-level mean absolute gradients (`gradient_parameter_importance.png`, Figure 8 left), with simulation-box-level $\pm 1\,\mathrm{SEM}$ error bars.
* `shap_results/`: exact grouped SHAP beeswarm summary plot (`shap_summary_impact_full_dataset.png`, Figure 8 right).
* `free_energy_comparison_all_datasets.png` and individual panel plots (`dens{3,5}_1000{A9B9,A14B4}_free_energy_comparison.png`): neural network versus brute-force BAR and stratified BAR curves across $\chi N$ (Figure 9).
* `parallel_free_energy_avg_predictions.png`: sliding-window surrogate $\Delta F$ time series for the $A_{10}B_{10} \rightarrow A_{14}B_6$ morphological transition (Figure 11).

### `analysis/benchmarks/`

Stores the machine-readable benchmark and validation datasets underlying Tables 7-9 and Section 4.2 of the manuscript:

* `model_family_benchmarks.json`: test-set comparison of Ridge regression, Random Forest, Nyström-RBF kernel ridge regression, XGBoost, and the optimal feed-forward neural network (model iii) on the identical 121-feature disjoint split, with 95% simulation-level cluster-bootstrap confidence intervals (Table 7).
* `ood_breakdown_By_{N,Rho_Test,chiN_Test,fmin,Arch}.csv`: stratified out-of-distribution error tables broken down by chain length $N$, density $\rho$, segregation regime $\chi N$, minority block fraction $f_{\min}$ (including boundary `A16B2`), and individual architecture (Table 8).
* `full_sys_bar_summary.json` and `full_sys_bar_dens{3,5}_{A9B9,A14B4}.csv`: true full-system stratified BAR benchmarks ($\Delta F_{\mathrm{sys}} / M$, $M = 1000$) compared against chain-averaged per-chain BAR, single-chain BAR bootstrap uncertainties ($\sigma_{\mathrm{BAR}}$), and model (iii) errors (Table 9).
* `attribution_stability.json`: exact grouped SHAP ($2^7 = 128$ coalitions), grouped permutation feature importance, and mean absolute gradient rankings evaluated across seven test-set subsets (Section 4.2).

## Python scripts

All scripts assume execution from the repository root and expect the directory layout above. Required packages: `tensorflow`, `keras-tuner`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, and `shap`.

### `hp_opt_model_training.py`

Trains a feed-forward neural network on a specified input-feature set using random-search hyperparameter optimization (`kt.RandomSearch`) via `keras-tuner`. Variable-length per-bead feature vectors are right-padded to length 20 with a sentinel value of `-1` and passed directly into the dense network layers. The script streams the compiled training, validation, and testing CSVs from `datasets/model_training/`, and searches over the number of hidden layers, nodes per layer, activation function, learning rate, loss function, and minibatch size (Table 3 of the manuscript). The best model, hyperparameters, test-set metrics, and parity data are exported to `models/<project_name>/best_export/`. The active feature set is controlled by the `FEATURE_NAMES` list and the `project_name` variable at the top of the script.

### `all_models_parity_plots.py`

Generates the 2x2 grid of parity plots comparing predicted and reference $$\Delta F$$ for all four models (Figure 4 of the manuscript). For each model, training-set predictions are rendered as a logarithmic hexbin density and test-set predictions are overlaid as scatter points. Test and train $$R^2$$ values are annotated on each subplot. The script reads `train_parity.csv` and `test_parity.csv` from each model's `parity_data/` subdirectory and writes the combined figure to `analysis/plots/all_models_parity_grid.png`.

### `compare_free_energy_outputs.py`

Reproduces the comparison between the trained neural network (model iii), the brute-force BAR estimator, and the stratified BAR reference free energies for $$A_9B_9$$ and $$A_{14}B_4$$ at $$\rho = 3$$ and $$\rho = 5$$ (Figure 9). For each system, the script loads the per-chain feature vectors, runs inference using `models/alpha_AB_H_K_std_dF_model/best_model.keras`, loads the corresponding brute-force estimates from `datasets/brute_force_dF/`, and overlays all three curves on a $$\Delta F$$ versus $$\chi N$$ axis. Output figure: `analysis/plots/free_energy_comparison_all_datasets.png`.

### `gradient_shap_computation.py`

Computes interpretability diagnostics for the trained model (iii), corresponding to Figures 7 and 8 of the manuscript. The script performs two analyses:

1. **Gradient analysis**: per-bead input gradients $$\partial \Delta F / \partial x_i$$ are evaluated across the disjoint test dataset (352,000 samples across 176 unique simulation boxes). Per-bead averages and parameter-level mean absolute gradients are aggregated per simulation box and plotted with simulation-box-level $$\pm 1\,\mathrm{SEM}$$ error bars. Padded input positions (`-1` sentinel values at $$i > N$$) are excluded in post-processing so that only valid bead positions contribute to the statistics.

2. **SHAP analysis**: computes feature-class SHAP attributions over the 121-dimensional input space while excluding padded positions ($$i > N$$) and coloring beeswarm points by the mean feature value across valid beads. The manuscript's Figure 8 (right) and `analysis/benchmarks/attribution_stability.json` report the exact grouped Shapley values evaluated across all $2^7 = 128$ descriptor-group coalitions.

Outputs are saved to `analysis/plots/gradient_results/` and `analysis/plots/shap_results/`.

### `parallel_dF_prediction_plot.py`

Plots the time series of the system-averaged $\Delta F$ prediction for the lamellae-to-cylinder transition described in Section 4.4 (Figure 11). The script loads the precomputed sliding-window predictions from `datasets/parallel_free_energy_predictions.csv`, computes the mean and standard error of the mean across all chains for each window, and renders the result as a line plot with a $\pm 2$ SEM shaded confidence band. An optional Savitzky-Golay smoothing overlay can be enabled via the `smoothing_window` argument of the `plot()` function. Output figure: `analysis/plots/parallel_free_energy_avg_predictions.png`.

## Reproducing the figures

Ensure that the model training dataset from Zenodo ([https://zenodo.org/records/23749838](https://zenodo.org/records/23749838)) has been downloaded and extracted into `datasets/model_training/` first. The figures in the manuscript can then be regenerated from the provided artifacts as follows:

* Figure 4 (parity grid): `python all_models_parity_plots.py`
* Figures 7 and 8 (gradient and SHAP interpretability): `python gradient_shap_computation.py`
* Figure 9 (model versus brute-force BAR comparison): `python compare_free_energy_outputs.py`
* Figure 11 (sliding-window free-energy time series): `python parallel_dF_prediction_plot.py`

Retraining a model from scratch is performed with `python hp_opt_model_training.py` after editing the `FEATURE_NAMES` list and `project_name` at the top of the script to select the desired input-feature set.

## Citation

If you use this dataset or code, please cite the associated manuscript:

> Chen, Ian, and Alfredo Alexander-Katz. "Rapid Neural Network Prediction of Linear Block Copolymer Free Energies." arXiv preprint arXiv:2603.17391 (2026).

## Contact

For questions regarding the data or code, please contact Ian Chen (`ischen@mit.edu`) or Alfredo Alexander-Katz (`aalexand@mit.edu`).
