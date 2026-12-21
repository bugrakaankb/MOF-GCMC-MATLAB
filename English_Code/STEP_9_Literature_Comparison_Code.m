%% MOF GAS ADSORPTION – STEP 9: LITERATURE COMPARISON
% Course      : Artificial Intelligence in Chemical Engineering
% Prerequisite: STEP 5 (mandatory), STEP 7 (for variable importance) and STEP 8 if available.
% Output      : Literature–project comparison table (STEP9_literature_comparison.csv),
%               R² comparison figure, variable importance comparison table,
%               MOF_STEP9.mat
%
% CONTENTS
%   9.0 Load the data
%   9.1 Literature values (source, data type, condition, unit)
%   9.2 Results of the project (bestModel, testData)
%   9.3 "Are we in the same order of magnitude?" – unit conversion and comparison table
%   9.4 Variable importance: our SHAP findings and the literature
%   9.5 Figure and saving
%
% COMPARISON RULE (project rule): Comparisons are presented as the question
% "are we in the same order of magnitude?", stating the differences in units and
% data source. Different datasets, MOF diversity, data size and split method
% (per MOF in our case) make the scores not directly comparable.

%% 9.0 Load the data
% Copilot: "Load gasData from the latest available MOF_STEP9/8/7/5 mat file."
% EXPECTED OUTPUT: A "... loaded." line.

% --- White figure theme (figures have a white background even in the dark MATLAB theme) ---
set(groot, 'defaultFigureColor', 'w');   % white background for new figures
try
    graphicsSettings = settings;         % R2025a+ : set the graphics theme to light for this session
    graphicsSettings.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
catch
end

clc; close all;
% --- Find the project root: mofPath.m (file path resolver) lives in the MOF_Project_Organized folder ---
if ~exist('mofPath', 'file')
    p = fileparts(mfilename('fullpath'));
    while ~isempty(p) && ~isfile(fullfile(p, 'mofPath.m'))
        q = fileparts(p); if strcmp(q, p), p = ''; break; end; p = q;
    end
    if isempty(p)
        error('mofPath.m not found. Select the MOF_Project_Organized folder as the Current Folder in MATLAB.');
    end
    addpath(p);
end
dataFolder = fileparts(which('mofPath'));   % = MOF_Project_Organized (all paths are resolved with mofPath)
if ~isfolder(dataFolder), error('Project folder not found: %s', dataFolder); end
cd(dataFolder);
candidates = [mofPath("MOF_STEP8.mat"), mofPath("MOF_STEP7.mat"), mofPath("MOF_STEP5.mat")];
source = candidates(find(arrayfun(@isfile, candidates), 1));
if isempty(source), error('MOF_STEP5/7/8.mat not found.'); end
load(source, 'gasData', 'target');
fprintf('%s loaded.\n', source);
gases     = string(fieldnames(gasData))';
outFolder = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)

%% 9.1 Literature values
% THEORY: The values below were taken manually from publications. Each row has
% the data type (GCMC simulation or experimental), the conditions and the original unit.
% For CH4, cm³(STP)/g -> mmol/g conversion: 1 mmol of gas = 22.414 cm³(STP).
%
% Sources:
%  [L1] Rishi et al. (2021), Ramprasad group – hMOF (Wilmer), ~126k MOFs,
%       GCMC, CH4, 298 K, 35 bar (gravimetric); feedforward ANN.
%       Test R² = 0.992; RMSE = 9.05 cm³(STP)/g.
%  [L2] Communications Chemistry (2023) – CoRE MOF + anion-pillared MOFs,
%       GCMC, CO2, 298 K, 40 Pa–4 kPa, Random Forest, 80%/20%.
%       Geometry + chemistry (benchmark) descriptors: R² = 0.541 (40 Pa);
%       without the Henry coefficient: R² = 0.69–0.742; all descriptors
%       (including Henry): R² = 0.916.
%  [L3] Moosavi et al. (2020), Nature Communications – CoRE-2019, BW-20K;
%       GCMC, CH4 5.8/65 bar, CO2 0.15/16 bar (SAME CONDITIONS AS OURS);
%       geometric (Zeo++) + RAC descriptors, KRR/RF. Metric: relative MAE
%       and Spearman: at high P geometry is enough (RMAE < 5%, SRCC > 0.9);
%       at low P chemistry matters for CO2. Since no R² is given, it appears
%       in the table only as a finding.
%  [L4] Bailey et al. (2023), J. Chem. Inf. Model. – EXPERIMENTAL data (589
%       points), H2/CO2/CH4, gradient boosted trees, 10-fold CV:
%       R² = 0.864; MAE = 2.882 wt.%.
%
% Copilot: "Create a table of literature results with source, data type,
% gas, conditions, number of structures, model, R², RMSE in the original
% unit and RMSE converted to mmol/g where possible."
%
% EXPECTED OUTPUT: A 5-row literature table.

cm3_mmol = 22.414;      % cm³(STP) / mmol
L = table( ...
  ["L1 Rishi et al. 2021"; "L2 Commun. Chem. 2023"; "L2 Commun. Chem. 2023"; "L2 Commun. Chem. 2023"; "L4 Bailey et al. 2023"], ...
  ["GCMC"; "GCMC"; "GCMC"; "GCMC"; "Experimental"], ...
  ["CH4"; "CO2"; "CO2"; "CO2"; "H2/CO2/CH4"], ...
  ["298 K, 35 bar"; "298 K, 40 Pa"; "298 K, 40 Pa–4 kPa"; "298 K, 40 Pa"; "various T, P"], ...
  [126384; 4314; 4314; 4314; NaN], ...
  ["ANN (440-dim fingerprint)"; "RF, geometry+chemistry"; "RF, without Henry coefficient"; "RF, all descriptors incl. Henry"; "GBDT, linker/metal/conditions"], ...
  [0.992; 0.541; 0.742; 0.916; 0.864], ...
  ["9.05 cm³(STP)/g"; "not reported"; "not reported"; "not reported"; "MAE 2.882 wt.%"], ...
  [9.05 / cm3_mmol; NaN; NaN; NaN; NaN], ...
  'VariableNames', {'Source', 'DataType', 'Gas', 'Condition', 'NumMOF', 'Model', ...
                    'R2', 'Error_original_unit', 'RMSE_mmolg'});
disp(L);

%% 9.2 Results of the project
% THEORY: Our values are on testData (per-MOF 20%, once).
% If the STEP 8 table exists, the Regression Learner row is also shown.
%
% Copilot: "Collect the best model's test RMSE and R² for each gas from the
% step-5 benchmarkTable (and step 8 if present)."
%
% EXPECTED OUTPUT: One project row per gas.

P = table();
for g = gases
    S = gasData.(g).step5.benchmarkTable;
    condition = "298 K, 5.8 and 65 bar";
    if g == "CO2", condition = "298 K, CO2/N2, 0.015 and 0.15 bar"; end
    nMOF = numel(unique([gasData.(g).trainMeta.MOF_ID; gasData.(g).testMeta.MOF_ID]));
    P = [P; table("This project (ARC-MOF)", "GCMC", g, condition, nMOF, S.Model(1), ...
                  S.Test_R2(1), sprintf("%.3f mmol/g", S.Test_RMSE(1)), S.Test_RMSE(1), ...
        'VariableNames', L.Properties.VariableNames)]; %#ok<AGROW>
end
disp(P);

%% 9.3 Comparison table
% THEORY: "Same order of magnitude" = R² difference smaller than ~0.1 or RMSE ratio
% between 0.3 and 3 (within one order of magnitude on a log scale). This is a rough
% criterion; it does not remove dataset differences.
%
% Copilot: "Combine literature and project rows into one table, add a
% comment column on whether the project is in the same order of magnitude,
% and save it as CSV."
%
% EXPECTED OUTPUT: The combined table and Figures\STEP9_literature_comparison.csv

K = [L; P];
K.Comment = strings(height(K), 1);
for g = gases
    iP = find(K.Source == "This project (ARC-MOF)" & K.Gas == g);
    iL = find(K.Source ~= "This project (ARC-MOF)" & contains(K.Gas, g) & K.DataType == "GCMC");
    for i = iL'
        dR2 = K.R2(iP) - K.R2(i);
        if ~isnan(K.RMSE_mmolg(i))
            ratio = K.RMSE_mmolg(iP) / K.RMSE_mmolg(i);
            K.Comment(i) = sprintf('Project–literature: ΔR² = %+.3f, RMSE ratio = %.1f', dR2, ratio);
        else
            K.Comment(i) = sprintf('Project–literature: ΔR² = %+.3f', dR2);
        end
    end
end
K.Comment(K.DataType == "Experimental") = "Experimental data and wt.% unit: qualitative comparison only";
disp(K);
writetable(K, mofPath("STEP9_literature_comparison.csv"));

%% 9.4 Variable importance: our findings and the literature
% THEORY: In STEP 7 the group shares were computed with global SHAP. In the
% literature (Moosavi et al. 2020) geometry stands out at high pressure and
% chemistry for CO2 at low pressure; Rishi et al. (2021) found void fraction,
% volumetric surface area and density the most important for CH4. Expectation in
% the project guideline: for CO2, P and T ~75% of the effect; for CH4, PLD and
% pore volume are critical. In our data T is constant (298 K), so the T effect
% cannot be measured.
%
% Copilot: "If step-7 group shares exist, print the pressure, geometry and
% chemistry shares of each gas next to the literature expectation."
%
% EXPECTED OUTPUT: Pressure / geometry / chemistry shares per gas and
% Figures\STEP9_importance_comparison.csv

O = table();
for g = gases
    if ~isfield(gasData.(g), 'step7') || ~isfield(gasData.(g).step7, 'group')
        fprintf('%s: no STEP 7 group shares, 9.4 skipped.\n', g);
        continue
    end
    Tg = gasData.(g).step7.group;
    pP = sum(Tg.SHAP_share_pct(Tg.Group == "X4 pressure"));
    pG = sum(Tg.SHAP_share_pct(Tg.Group == "X1 geometry"));
    pC = 100 - pP - pG;
    if g == "CO2"
        expectation = "P and T ~75% (T constant here); chemistry matters at low P";
    else
        expectation = "PLD and pore volume critical; geometry dominant at high P";
    end
    O = [O; table(g, pP, pG, pC, expectation, ...
         'VariableNames', {'Gas', 'Pressure_share', 'Geometry_share', 'Chemistry_share', 'Literature_expectation'})]; %#ok<AGROW>
end
if ~isempty(O)
    disp(O);
    writetable(O, mofPath("STEP9_importance_comparison.csv"));
end

%% 9.5 Figure and saving
% Copilot: "Draw a horizontal bar chart of R² for literature and project rows,
% colored by data type, and save MOF_STEP9.mat."
%
% EXPECTED OUTPUT: Figures\STEP9_R2_comparison.png and "MOF_STEP9.mat saved."

Kg  = K(~isnan(K.R2), :);
lbl = Kg.Source + " – " + Kg.Gas + " (" + Kg.Condition + ")";
fig = figure('Name', 'STEP9_R2_comparison', 'Color', 'w', 'Position', [30 30 1000 520]);
b = barh(Kg.R2, 'FaceColor', 'flat', 'EdgeColor', 'none');
barColor = repmat([0.55 0.55 0.55], height(Kg), 1);                   % literature GCMC: grey
barColor(Kg.DataType == "Experimental", :) = repmat([0.85 0.60 0.25], sum(Kg.DataType == "Experimental"), 1);
barColor(Kg.Source == "This project (ARC-MOF)", :) = repmat([0.20 0.45 0.70], sum(Kg.Source == "This project (ARC-MOF)"), 1);
b.CData = barColor;
yticks(1:height(Kg)); yticklabels(lbl);
set(gca, 'TickLabelInterpreter', 'none', 'FontSize', 8);
for k = 1:height(Kg)
    text(Kg.R2(k), k, sprintf('  %.3f', Kg.R2(k)), 'VerticalAlignment', 'middle', 'FontSize', 8);
end
xlim([0 1.1]); grid on
xlabel('R² (–)');
title({'R² comparison: this project (blue), literature GCMC (grey), experimental (orange)', ...
       'Warning: different datasets, conditions and split methods – order-of-magnitude comparison only'});
saveFigure(fig, "STEP9_R2_comparison.png", outFolder);

save(mofPath('MOF_STEP9.mat'), 'K', 'O', 'L', 'P', '-v7.3');
fprintf('MOF_STEP9.mat saved. Project steps (0–9) completed.\n');

%% ======================================================================
% LOCAL FUNCTIONS
% ======================================================================
function saveFigure(fig, fileName, folder) %#ok<INUSD>
% Saves the figure in the light theme, with axes toolbars hidden, as a 300 dpi .png.
    try
        theme(fig, 'light');
    catch
    end
    axesList = findall(fig, 'Type', 'axes');
    for k = 1:numel(axesList)
        try
            axesList(k).Toolbar.Visible = 'off';
        catch
        end
    end
    set(fig, 'Color', 'w');           % white figure background
    drawnow;
    exportgraphics(fig, mofPath(fileName), 'Resolution', 300, 'BackgroundColor', 'white');
end
