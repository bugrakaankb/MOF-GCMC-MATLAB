# Predicting methane and carbon dioxide adsorption in MOFs

This MATLAB project uses grand canonical Monte Carlo simulation data for 3,000 metal–organic frameworks at 298 K. Each gas has two pressure endpoints. Both observations for a framework stay together during model evaluation.

## Repository layout

The same workflow is provided in two language versions. Use one folder; do not mix files from both.

| Folder | Contents |
| --- | --- |
| [`English_Code/`](English_Code) | English version: comments, variable names, messages, plot labels and file names are in English. Path helper: `mofPath.m`. Raw data folder: `STEP_00_Raw_Data/`. |
| [`Turkish_Code/`](Turkish_Code) | Original Turkish version (Türkçe sürüm). Path helper: `mofYol.m`. Raw data folder: `ADIM_00_Ham_Veri/`. |

Both versions run the same analysis and give the same results.

## Data source

**ARC-MOF Database**  
**DOI:** [10.5281/zenodo.10818822](https://doi.org/10.5281/zenodo.10818822)  
**Zenodo record:** <https://zenodo.org/records/10818822>

The database is described by Burner et al. in [Chemistry of Materials](https://doi.org/10.1021/acs.chemmater.2c02485). Please cite the data record and article when reusing the data.

## Setup

Use MATLAB with Statistics and Machine Learning Toolbox and Deep Learning Toolbox, including support for `trainnet`. Download and extract the source data separately. Place these files inside the code folder you use:

```text
English_Code/STEP_00_Raw_Data/          Turkish_Code/ADIM_00_Ham_Veri/
    geometric_properties.csv                geometric_properties.csv
    RACs.csv                                RACs.csv
    overall_process.csv                     overall_process.csv
```

Set the MATLAB Current Folder to that code folder. Keep the path helper (`mofPath.m` or `mofYol.m`) there. It resolves input paths and creates output directories. The first run builds a cache from the RAC table.

## Execution order

Open the scripts in the MATLAB Editor and run them in this order.

| Stage | English script | Turkish script | Purpose |
| --- | --- | --- | --- |
| 1–1B–2 | `STEP_1_1B_2_EDA_Split_MI_Code.m` | `ADIM_1-1B-2_EDA_Bolme_MI_Kodu.m` | Join the source tables, reconstruct low-pressure uptake, explore the data, split by framework and select variables |
| 3 | `STEP_3_Linear_Model_Code.m` | `ADIM_3_Dogrusal_Model_Kodu.m` | Compare five linear models |
| 4 | `STEP_4_Nonlinear_Models_Code_v2.m` | `ADIM_4_Dogrusal_Olmayan_Modeller_Kodu_v2.m` | Run the nonlinear benchmark |
| 5 | `STEP_5_Hyperparameter_Code.m` | `ADIM_5_Hiperparametre_Kodu.m` | Optimize random forests, gradient boosting and neural networks |
| 6 | `STEP_6_Performance_Diagnostics_Code.m` | `ADIM_6_Performans_Tanilama_Kodu.m` | Diagnose residuals |
| 7 | `STEP_7_SHAP_Code.m` | `ADIM_7_SHAP_Kodu.m` | Compute SHAP and permutation importance |
| 8 | `STEP_8_Regression_Learner_Code.m` | `ADIM_8_Regression_Learner_Kodu.m` | Evaluate Regression Learner presets |
| 9 | `STEP_9_Literature_Comparison_Code.m` | `ADIM_9_Literatur_Kiyasi_Kodu.m` | Compare with published work |
| 10 | `STEP_10_Learning_Curves_Code.m` | `ADIM_10_Ogrenme_Egrileri_Kodu.m` | Generate learning histories and sample-size curves |
| 10.5 | `STEP_10_5_Loss_Epoch_Plot.m` | `ADIM_10.5_L_epok_grafigi.m` | Plot mean squared loss from the saved epoch histories |

Two Turkish filenames contain hyphens or dots. Save a working copy as `ADIM_1_1B_2_EDA_Bolme_MI_Kodu.m` and `ADIM_10_5_L_epok_grafigi.m` before running them. The English filenames can be run as they are.

## Archived results

| Gas | Pressures in bar | Test RMSE in mmol/g | Test R² |
| --- | --- | --- | --- |
| CH₄ | 5.8 and 65 | 1.013 | 0.981 |
| CO₂ | 0.015 and 0.15 | 0.527 | 0.666 |

These scores describe the least-squares boosting models selected by grouped cross-validation and evaluated on 600 held-out frameworks. They measure agreement with simulation data. The separate 200-epoch neural diagnostics use fold five for validation and disable early stopping. The CO₂ networks show rising validation error late in training.

The archive selects features on the development partition before cross-validation. For stricter internal validation, repeat feature selection within each fitting fold. The source distribution excludes raw data, trained models and generated outputs.
