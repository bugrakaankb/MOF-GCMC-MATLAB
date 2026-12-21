%% MOF GAS ADSORPTION – STEP 8: REGRESSION LEARNER APP
% Course      : Artificial Intelligence in Chemical Engineering
% Prerequisite: MOF_Projesi_STEP7.m (or at least STEP 5) has been run.
% Output      : Leakage-free data tables for the App, per-MOF validation and test
%               results of the model exported from the App, a row added to
%               benchmarkTable, figures (Figures\STEP8_*.png), MOF_STEP8.mat
%
% CONTENTS
%   8.0 Load the data
%   8.1 Leakage-free tables for the App (per-MOF training / validation)
%   8.2 What to do in the App (GUI – this section is description only)
%   8.3 Evaluating the exported model and adding it to benchmarkTable
%   8.4 Saving
%
% WHY SPECIAL PREPARATION? Regression Learner's own "Cross-Validation" and
% "Holdout" options split rows RANDOMLY. In our data each MOF is represented by
% two pressure rows, so the same MOF falls into both training and validation and
% the score is optimistic due to leakage. Therefore:
%   - Only folds 1–4 of the STEP 3 MOF folds (RL_train_<gas>) are given to the
%     App as training data,
%   - Fold 5 (different MOFs, RL_valid_<gas>) is loaded into the App as "Test Data"
%     and the models are compared inside the App on this per-MOF validation set,
%   - The real testData is NEVER given to the App; it is used once in 8.3 for the
%     selected model.

%% 8.0 Load the data
% Copilot: "Load gasData and target from MOF_STEP7.mat, or MOF_STEP5.mat if it
% does not exist, unless they are already in the workspace."
%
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
needLoad = ~exist('gasData', 'var');
if ~needLoad
    fn = fieldnames(gasData);
    needLoad = ~isfield(gasData.(fn{1}), 'step5');
end
if needLoad
    if isfile(mofPath('MOF_STEP7.mat')),     source = mofPath('MOF_STEP7.mat');
    elseif isfile(mofPath('MOF_STEP5.mat')), source = mofPath('MOF_STEP5.mat');
    else, error('MOF_STEP7.mat / MOF_STEP5.mat not found. Run STEPS 5–7 first.');
    end
    load(source, 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold');
    fprintf('%s loaded.\n', source);
end
gases     = string(fieldnames(gasData))';
targetVar = char(target);
outFolder = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)
validFold = 5;                     % per-MOF validation fold for the App (STEP 3 folds)

%% 8.1 Leakage-free tables for the App
% THEORY: The validation set is data used for model selection that was not seen
% in training. Here the MOFs in fold 5 never appear in folds 1–4; so the "Test"
% scores in the App are actually a per-MOF validation score. The tables contain
% only the selectedFeatures + target columns (no columns such as MOF_ID or
% pressure metadata).
%
% Copilot: "For each gas, split trainData by the MOF-based fold vector into a
% training table (folds 1-4) and a validation table (fold 5) containing only
% the selected features and the target, and put them in the workspace."
%
% EXPECTED OUTPUT: A "RL_train_<gas>: ~3840 rows | RL_valid_<gas>: ~960 rows |
% shared MOFs: 0" line per gas.

for g = gases
    G     = gasData.(g);
    sel   = cellstr(G.selectedFeatures);
    T     = G.trainData(:, [sel, {targetVar}]);
    dv    = G.fold == validFold;
    trn   = T(~dv, :);   vld = T(dv, :);
    common = intersect(G.trainMeta.MOF_ID(~dv), G.trainMeta.MOF_ID(dv));
    assignin('base', "RL_train_" + g, trn);
    assignin('base', "RL_valid_" + g, vld);
    gasData.(g).step8.validIdx = dv;
    fprintf('RL_train_%s: %d rows | RL_valid_%s: %d rows | shared MOFs: %d\n', ...
            g, height(trn), g, height(vld), numel(common));
    if ~isempty(common), error('Training and validation share MOFs (leakage).'); end
end

%% 8.2 What to do in the App (GUI)
% This section runs no code; you can also show the steps in the presentation.
%  1) In the Command Window:  regressionLearner
%  2) New Session > From Workspace:
%       Data Set Variable : RL_train_CH4   (RL_train_CO2 for CO2)
%       Response          : the target column (Uptake / mmol/g column)
%       Predictors        : all other columns (selectedFeatures)
%       Validation Scheme : Resubstitution Validation
%       Test              : In the "Test Data" section use "Import test data" and
%                           select RL_valid_CH4 (per-MOF validation).
%     NOTE: Do NOT SELECT Cross-Validation or Holdout: they split rows randomly
%     and the same MOF falls on both sides.
%  3) From the Models gallery select: Linear Regression, Fine/Medium Tree, Boosted Trees,
%     Bagged Trees, Exponential GPR, Wide/Bilayered Neural Network.
%     Do not select the "Optimizable" models: the Bayesian search tunes on the
%     resubstitution error and overfits (tuning was done in STEP 5).
%  4) Train All > evaluate all models on RL_valid with "Test All" (Test button).
%     Sort the models by the "Test RMSE" column
%     (Validation RMSE = Resubstitution, so it is meaningless).
%  5) Select the model with the lowest Test RMSE > Export > Export Model >
%     variable name: trainedModel_CH4  (trainedModel_CO2 for CO2).
%  6) For the presentation: take screenshots of the Response Plot, Predicted vs.
%     Actual (Test) and Residuals (Test) plots; also keep a screenshot of the table.
%  7) Repeat the same for CO2, then run 8.3.

%% 8.2K Running the App's model gallery in code (if the App cannot be opened)
% THEORY: Regression Learner actually trains each preset in the gallery with
% fitlm, fitrtree, fitrensemble, fitrgp and fitrnet calls (visible with
% "Generate Function"). Here we train the same presets in code with the App's
% default values: training = folds 1–4, comparison = fold 5 (per-MOF validation).
% The best model is put in a trainedModel_<gas> struct (with predictFcn) in the
% form expected by 8.3. If you used the App manually, set runInCode = false.
%
% Copilot: "For each gas, train the Regression Learner presets (linear,
% fine and medium tree, boosted and bagged trees, GPR, wide and bilayered
% neural network) on folds 1-4, rank them by RMSE on the fold-5 MOFs, and
% export the best one as trainedModel_<gas> with a predictFcn."
%
% EXPECTED OUTPUT: A preset table per gas (validation RMSE, MAE, R², time)
% and a "trainedModel_<gas> = ..." line; Figures\STEP8_RL_presets_<gas>.csv

runInCode = true;
if runInCode
    presetNames = ["Linear Regression", "Fine Tree", "Medium Tree", "Boosted Trees", ...
                   "Bagged Trees", "GPR (sd, 1000 active points)", "Wide Neural Network", ...
                   "Bilayered Neural Network"];
    presetFns = { ...
        @(X, y) fitlm(X, y), ...
        @(X, y) fitrtree(X, y, 'MinLeafSize', 4, 'Surrogate', 'off'), ...
        @(X, y) fitrtree(X, y, 'MinLeafSize', 12, 'Surrogate', 'off'), ...
        @(X, y) fitrensemble(X, y, 'Method', 'LSBoost', 'NumLearningCycles', 30, ...
                    'LearnRate', 0.1, 'Learners', templateTree('MinLeafSize', 8)), ...
        @(X, y) fitrensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', 30, ...
                    'Learners', templateTree('MinLeafSize', 8)), ...
        @(X, y) fitrgp(X, y, 'BasisFunction', 'constant', 'KernelFunction', 'exponential', ...
                    'Standardize', true, 'FitMethod', 'sd', 'ActiveSetSize', 1000, ...
                    'PredictMethod', 'exact'), ...
        @(X, y) fitrnet(X, y, 'LayerSizes', 100, 'Activations', 'relu', 'Lambda', 0, ...
                    'IterationLimit', 1000, 'Standardize', true), ...
        @(X, y) fitrnet(X, y, 'LayerSizes', [10 10], 'Activations', 'relu', 'Lambda', 0, ...
                    'IterationLimit', 1000, 'Standardize', true)};

    for g = gases
        G   = gasData.(g);
        sel = cellstr(G.selectedFeatures);
        trn = evalin('base', "RL_train_" + g);
        vld = evalin('base', "RL_valid_" + g);
        Xe = trn{:, sel};  ye = trn.(targetVar);
        Xd = vld{:, sel};  yd = vld.(targetVar);
        R = table();   mdls = cell(1, numel(presetNames));
        for m = 1:numel(presetNames)
            rng(42); tic;
            mdl = presetFns{m}(Xe, ye);
            yh  = predict(mdl, Xd);
            time = toc;
            mm = metrics(yd, yh);
            mdls{m} = mdl;
            R = [R; table(presetNames(m), mm(1), mm(2), mm(3), sum(yh < 0), time, ...
                 'VariableNames', {'Preset', 'Valid_RMSE', 'Valid_MAE', 'Valid_R2', ...
                                   'NegativePred', 'Time_s'})]; %#ok<AGROW>
            fprintf('   %s – %-28s | validation RMSE = %.4f mmol/g | %.1f s\n', g, presetNames(m), mm(1), time);
        end
        R = sortrows(R, 'Valid_RMSE');
        writetable(R, mofPath("STEP8_RL_presets_" + g + ".csv"));
        fprintf('\n=== 8.2K %s – presets (sorted by fold-5 MOF validation) ===\n', g);
        disp(R);
        iBest = find(presetNames == R.Preset(1));
        bestMdl = mdls{iBest};
        tm = struct('predictFcn', @(T) predict(bestMdl, T{:, sel}), ...
                    'Model', bestMdl, 'Preset', R.Preset(1));
        assignin('base', "trainedModel_" + g, tm);
        gasData.(g).step8.presets = R;
        fprintf('trainedModel_%s = %s\n', g, R.Preset(1));
    end
end

%% 8.3 Evaluating the exported model
% THEORY: The struct exported by the App (trainedModel) contains predictFcn;
% we pass the table and get predictions. In the App the model was trained only
% on 4/5 of the 80% training part (folds 1–4); so it saw slightly less data than
% the STEP 5 bestModel. The comparison is on testData, once.
%
% Copilot: "For each gas, if trainedModel_<gas> exists in the workspace,
% compute RMSE, MAE and R² on the MOF-based validation table and on testData,
% add a row to the step-5 benchmarkTable, and draw a parity plot."
%
% EXPECTED OUTPUT: Validation and test metrics per gas, the updated
% benchmarkTable and Figures\STEP8_parity_<gas>.png. If trainedModel is missing,
% a "trainedModel_<gas> not found – do 8.2 first" warning.

for g = gases
    name = "trainedModel_" + g;
    if ~evalin('base', sprintf('exist(''%s'', ''var'')', name))
        warning('%s not found – do the App steps in 8.2 first.', name);
        continue
    end
    tm   = evalin('base', name);
    G    = gasData.(g);
    sel  = cellstr(G.selectedFeatures);
    vld  = evalin('base', "RL_valid_" + g);
    yv   = vld.(targetVar);
    yvh  = tm.predictFcn(vld(:, sel));
    yte  = G.testData.(targetVar);
    yth  = tm.predictFcn(G.testData(:, sel));
    Pte  = G.testMeta.P_bar;   pressures = unique(Pte)';
    mv   = metrics(yv, yvh);   mt = metrics(yte, yth);
    r2P  = arrayfun(@(q) metrics(yte(Pte == q), yth(Pte == q)) * [0; 0; 1], pressures);
    modelType = "App model";
    try
        modelType = string(class(tm.RegressionEnsemble));
    catch
    end

    S  = G.step5.benchmarkTable;
    iB = find(startsWith(S.Model, "Baseline"));
    rmseB = S.CV_RMSE(iB);
    newRow = table("R8 Regression Learner (" + name + ")", mv(1), mv(2), mv(3), mt(1), mt(2), mt(3), ...
                   r2P(1), r2P(end), sum(yth < 0), 100 * (rmseB - mv(1)) / rmseB, ...
        'VariableNames', S.Properties.VariableNames);
    S8 = [S; newRow];
    gasData.(g).step8.benchmarkTable = S8;
    gasData.(g).step8.model = tm;
    writetable(S8, mofPath("STEP8_benchmarkTable_" + g + ".csv"));

    fprintf('\n=== 8.3 %s – Regression Learner model ===\n', g);
    fprintf('Per-MOF validation (fold 5): RMSE = %.4f | MAE = %.4f | R² = %.4f\n', mv);
    fprintf('testData                   : RMSE = %.4f | MAE = %.4f | R² = %.4f\n', mt);
    fprintf('STEP 5 bestModel (%s) testData RMSE = %.4f mmol/g\n', S.Model(1), S.Test_RMSE(1));
    fprintf('NOTE: For this row the CV_ columns of the table are the fold-5 validation (not 5-fold CV).\n');

    lim = [min(0, min([yte; yth])), max([yte; yth]) * 1.05];
    fig = figure('Name', "STEP8_parity_" + g, 'Color', 'w', 'Position', [30 30 650 600]);
    gscatter(yte, yth, string(Pte) + " bar", [], '.', 10);
    hold on; plot(lim, lim, 'k--', 'HandleVisibility', 'off'); hold off
    xlim(lim); ylim(lim); axis square; grid on
    xlabel('Actual uptake (mmol/g)'); ylabel('Predicted (mmol/g)');
    title(sprintf('%s – Regression Learner model (testData)\nRMSE = %.3f mmol/g, R² = %.3f', g, mt(1), mt(3)));
    legend('Location', 'northwest');
    saveFigure(fig, "STEP8_parity_" + g + ".png", outFolder);
end

%% 8.4 Saving
% EXPECTED OUTPUT: "MOF_STEP8.mat saved."
save(mofPath('MOF_STEP8.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold', ...
     'validFold', '-v7.3');
fprintf('MOF_STEP8.mat saved. Next step: STEP 9 (literature comparison).\n');

%% ======================================================================
% LOCAL FUNCTIONS
% ======================================================================
function m = metrics(y, yhat)
% [RMSE, MAE, R²]
    e = y - yhat;
    m = [sqrt(mean(e.^2)), mean(abs(e)), 1 - sum(e.^2) / sum((y - mean(y)).^2)];
end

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
