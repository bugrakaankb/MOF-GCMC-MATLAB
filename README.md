# Predicting methane and carbon dioxide adsorption in MOFs

This MATLAB project uses grand canonical Monte Carlo simulation data for 3,000 metal–organic frameworks at 298 K. Each gas has two pressure endpoints. Both observations for a framework stay together during model evaluation.

## Data source

**ARC-MOF Database**  
**DOI:** [10.5281/zenodo.10818822](https://doi.org/10.5281/zenodo.10818822)  
**Zenodo record:** <https://zenodo.org/records/10818822>

The database is described by Burner et al. in [Chemistry of Materials](https://doi.org/10.1021/acs.chemmater.2c02485). Please cite the data record and article when reusing the data.

## Setup

Use MATLAB with Statistics and Machine Learning Toolbox and Deep Learning Toolbox, including support for `trainnet`. Download and extract the source data separately. Place these files under the repository root:

```text
ADIM_00_Ham_Veri/
    geometric_properties.csv
    RACs.csv
    overall_process.csv
```

Set the MATLAB Current Folder to the repository root. Keep `mofYol.m` there. It resolves input paths and creates output directories. The first run builds a cache from the RAC table. The scripts and figure labels are in Turkish.

## Execution order

Open scripts in the MATLAB Editor. The first filename contains hyphens, so save a working copy as `ADIM_1_1B_2_EDA_Bolme_MI_Kodu.m` before running it. Likewise use `ADIM_10_5_L_epok_grafigi.m` for the last plotting script.

| Stage | Purpose |
| --- | --- |
| 1–1B–2 | Join the source tables, reconstruct low-pressure uptake, explore the data, split by framework and select variables |
| 3 | Compare five linear models |
| 4 | Run the nonlinear benchmark using version 2 |
| 5 | Optimize random forests, gradient boosting and neural networks |
| 6–7 | Diagnose residuals and compute SHAP and permutation importance |
| 8–9 | Evaluate Regression Learner presets and compare with published work |
| 10 | Generate learning histories and sample-size curves |
| 10.5 | Plot mean squared loss from the saved epoch histories |

## Archived results

| Gas | Pressures in bar | Test RMSE in mmol/g | Test R² |
| --- | --- | --- | --- |
| CH₄ | 5.8 and 65 | 1.013 | 0.981 |
| CO₂ | 0.015 and 0.15 | 0.527 | 0.666 |

These scores describe the least-squares boosting models selected by grouped cross-validation and evaluated on 600 held-out frameworks. They measure agreement with simulation data. The separate 200-epoch neural diagnostics use fold five for validation and disable early stopping. The CO₂ networks show rising validation error late in training.

The archive selects features on the development partition before cross-validation. For stricter internal validation, repeat feature selection within each fitting fold. The source distribution excludes raw data, trained models and generated outputs.
