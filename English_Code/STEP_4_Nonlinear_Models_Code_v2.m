%% MOF GAS ADSORPTION – STEP 4: NON-LINEAR MODELS + ARTIFICIAL NEURAL NETWORK (v2)
% Course      : Artificial Intelligence in Chemical Engineering
% Prerequisite: MOF_Projesi_STEP3.m has been run and MOF_STEP3.mat exists.
% Output      : CV and test results of 6 non-linear models for each gas
%               (benchmarkTable), comparison with the STEP 3 baseline, bestModel,
%               figures (Figures\STEP4_*.png), MOF_STEP4.mat
%
% CHANGES COMPARED TO v1 (after the STEP 4 review):
%   1) N6 artificial neural network (ANN) added:
%      Deep Learning Toolbox, trainnet. For early stopping, the validation set is
%      split per MOF from the TRAINING MOFs of each fold -> testData and the
%      outer CV fold are not touched.
%   2) The result table is exposed in the workspace with the Chapter 2 name
%      'benchmarkTable', and the selected model as 'bestModel'.
%   3) modelActive switch: you can turn off a long-running model (e.g. GPR).
%   4) The parity figure adapts itself to the number of models.
%   5) An "EXPECTED OUTPUT" note was added to every section.
%   The CH4_N1–N4 files in the STEP4_inter folder are VALID (the models did not
%   change) and are not recomputed. You do not need to delete any file.
%
% CONTENTS
%   4.0 Load the data, parameters (SAME per-MOF 5 folds as STEP 3)
%   4.1 Models: N1 decision tree, N2 SVR (Gaussian), N3 Random Forest,
%       N4 LSBoost, N5 GPR, N6 ANN (trainnet)
%   4.2 benchmarkTable (together with the STEP 3 baseline row)
%   4.3 Figures: CV RMSE comparison, parity, residual analysis
%   4.4 Summary across gases, bestModel and saving
%
% NOTE: Hyperparameters are kept at reasonable DEFAULT values in this step.
% Tuning (Bayesian optimization) is the subject of STEP 5.
%
% GOLDEN RULE (Chapter 2): Model selection ONLY with CV on trainData;
% testData is used once, at the very end, for reporting only.

%% 4.0 Load the data and parameters
% THEORY: For a fair comparison the SAME inputs (selectedFeatures), the SAME
% train/test split and the SAME CV folds (gasData.(g).fold) as the linear models
% of STEP 3 are used. This way the difference comes only from the model.
%
% Copilot: "Load gasData, target and kFold from MOF_STEP3.mat if they are not
% in the workspace, check that the Deep Learning Toolbox function trainnet
% exists, and define default settings for tree, SVR, random forest, LSBoost,
% GPR and a two-hidden-layer neural network."
%
% EXPECTED OUTPUT: "MOF_STEP3.mat loaded." and a single line listing the
% gases/models. A clear error message if trainnet is not found.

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
if ~isfolder(dataFolder)
    error('Project folder not found: %s', dataFolder);
end
cd(dataFolder);
needLoad = ~exist('gasData', 'var');
if ~needLoad
    fn = fieldnames(gasData);
    needLoad = ~isfield(gasData.(fn{1}), 'step3');
end
if needLoad
    if ~isfile(mofPath('MOF_STEP3.mat'))
        error('MOF_STEP3.mat not found. Run MOF_Projesi_STEP3.m first.');
    end
    load(mofPath('MOF_STEP3.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold');
    fprintf('MOF_STEP3.mat loaded.\n');
end
gases     = string(fieldnames(gasData))';
targetVar = char(target);
outFolder = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)

nlNames = ["N1 Decision tree", "N2 SVR (Gaussian)", "N3 Random Forest", ...
           "N4 LSBoost", "N5 GPR", "N6 ANN (trainnet)"];
% To turn off a long-running model, set the corresponding element to false.
% E.g. if GPR takes hours: modelActive(5) = false;
modelActive = true(1, numel(nlNames));
if modelActive(6) && ~exist('trainnet', 'file')
    error(['trainnet not found. Deep Learning Toolbox must be installed and MATLAB ' ...
           'R2023b or later is required (check with the ver command).']);
end

% ---- Default hyperparameters (to be tuned in STEP 5) ----
treeOpt  = struct('MinLeafSize', 10);                         % single tree: limit overfitting
rfOpt    = struct('NumTrees', 300, 'MinLeafSize', 3);         % 300 trees, p/3 variables at each split
boostOpt = struct('NumTrees', 400, 'LearnRate', 0.05, 'MaxNumSplits', 30);
gprOpt   = struct('ActiveSetSize', 1000, 'MaxIter', 150);     % parameter estimation on a 1000-point
                                                              % subset, at most 150 iterations
annOpt   = struct('Hidden', [64 32], ...                      % 2 hidden layers: 64 and 32 neurons
                  'MaxEpoch', 200, 'MiniBatch', 128, ...
                  'LearnRate', 1e-3, 'L2', 1e-4, ...          % Adam + weight penalty (L2)
                  'Patience', 15, ...                         % stop if no improvement for 15 validation checks
                  'ValRatio', 0.10);                          % 10% of the training MOFs for validation

fprintf('Gases: %s | %d-fold per-MOF CV | active models: %s\n', ...
        strjoin(gases, ', '), kFold, strjoin(nlNames(modelActive), ' / '));

%% 4.1 Building the models (for each gas)
% THEORY:
%  N1 Decision tree: Splits the input space into axis-parallel regions and gives
%                   a constant prediction in each region. It captures threshold
%                   effects (e.g. "if the pore diameter is smaller than X Å") by
%                   itself; but a single tree has high variance and gives step-like predictions.
%  N2 SVR         : ε-insensitive loss + Gaussian (RBF) kernel; learns a smooth,
%                   non-linear surface.
%  N3 Random Forest: Bootstrap samples + a random subset of variables at each
%                   split; averaging many trees lowers the variance (bagging).
%  N4 LSBoost     : Shallow trees are added in sequence, each learning the
%                   residuals of the previous ones (gradient boosting).
%  N5 GPR         : Gaussian process regression; an ARD kernel that learns a
%                   separate length scale for each input.
%  N6 ANN         : Feedforward network: input -> 64 ReLU -> 32 ReLU -> 1 output.
%                   The weights are learned with Adam by minimising the mean
%                   squared error (MSE). The target is scaled with the mean/std of
%                   the training part of the fold (training only -> no leakage).
%                   Early stopping: if the validation error does not decrease for
%                   15 checks, training stops and the best validation weights are
%                   taken (against overfitting). Validation MOFs are chosen per MOF
%                   from the TRAINING MOFs of the fold: the two pressures of the
%                   same MOF are not separated.
%
% Copilot: "For each gas, using the selected features and the same MOF-based
% folds as in step 3, compute out-of-fold predictions and training time for a
% regression tree, Gaussian SVR, bagged trees, LSBoost, an ARD GPR and a
% trainnet feedforward network with MOF-grouped early-stopping validation,
% then refit each model on all training data and predict the test set."
%
% EXPECTED OUTPUT: "fold k/5 done" lines for each model and at the end
% "CV RMSE = ... mmol/g | time = ... s | saved". CH4_N1–N4 show up as "loaded
% from intermediate file". We will see the numbers when you run it.

fitFn = { ...
    @(X, y, mof) fitrtree(X, y, 'MinLeafSize', treeOpt.MinLeafSize), ...
    @(X, y, mof) fitrsvm(X, y, 'KernelFunction', 'gaussian', 'KernelScale', 'auto', ...
                    'Standardize', false, 'Epsilon', iqr(y) / 13.49 / 2), ...
    @(X, y, mof) fitrensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', rfOpt.NumTrees, ...
                    'Learners', templateTree('MinLeafSize', rfOpt.MinLeafSize, ...
                    'NumVariablesToSample', max(1, round(size(X, 2) / 3)))), ...
    @(X, y, mof) fitrensemble(X, y, 'Method', 'LSBoost', 'NumLearningCycles', boostOpt.NumTrees, ...
                    'LearnRate', boostOpt.LearnRate, ...
                    'Learners', templateTree('MaxNumSplits', boostOpt.MaxNumSplits)), ...
    @(X, y, mof) fitrgp(X, y, 'KernelFunction', 'ardsquaredexponential', ...
                    'Standardize', false, 'BasisFunction', 'constant', ...
                    'FitMethod', 'sd', 'ActiveSetSize', gprOpt.ActiveSetSize, ...
                    'PredictMethod', 'exact', 'Optimizer', 'lbfgs', ...
                    'OptimizerOptions', statset('MaxIter', gprOpt.MaxIter)), ...
    @(X, y, mof) trainANN(X, y, mof, annOpt) };

% INTERMEDIATE SAVE: The result of each (gas, model) is saved as a separate .mat
% in the STEP4_inter folder. When re-run, finished models are SKIPPED.
interFolder = "STEP4_inter";                 % intermediate results folder
% if ~isfolder(interFolder), mkdir(interFolder); end   % (folders are now created by mofPath)

for g = gases
    G     = gasData.(g);
    sel   = cellstr(G.selectedFeatures);
    Xtr   = G.trainData{:, sel};    ytr = G.trainData.(targetVar);
    Xte   = G.testData{:, sel};     yte = G.testData.(targetVar);
    mofTr = string(G.trainMeta.MOF_ID);
    fold  = G.fold;
    nM    = numel(nlNames);

    oof = nan(numel(ytr), nM);   tst = nan(numel(yte), nM);
    time = nan(1, nM);           models = cell(1, nM);
    fprintf('\n=== 4.1 %s – %d inputs, %d training rows ===\n', g, numel(sel), numel(ytr));
    for m = 1:nM
        if ~modelActive(m)
            fprintf('%-18s | modelActive = false -> skipped\n', nlNames(m));
            continue
        end
        interFile = mofPath(fullfile(interFolder, sprintf('%s_N%d.mat', g, m)));
        if isfile(interFile)                              % finished before -> load
            R = load(interFile);
            oof(:, m) = R.oofM;  tst(:, m) = R.tstM;  models{m} = R.mdlM;
            if isfield(R, 'timeM'), time(m) = R.timeM; else, time(m) = R.sureM; end   % older files: sureM
            fprintf('%-18s | loaded from intermediate file | CV RMSE = %.4f mmol/g\n', ...
                    nlNames(m), sqrt(mean((oof(:, m) - ytr).^2)));
            continue
        end
        rng(42);                                          % randomness (ensemble, GPR, ANN)
        tic;
        for k = unique(fold(:))'
            te  = fold == k;
            mdl = fitFn{m}(Xtr(~te, :), ytr(~te), mofTr(~te));
            oof(te, m) = predictModel(mdl, Xtr(te, :));
            fprintf('   %s – %s: fold %d/%d done (%.0f s)\n', g, nlNames(m), k, kFold, toc);
        end
        rng(42);
        mdl = fitFn{m}(Xtr, ytr, mofTr);                  % final model with all training data
        tst(:, m) = predictModel(mdl, Xte);
        time(m)   = toc;
        if isobject(mdl) && ismethod(mdl, 'compact')
            mdl = compact(mdl);                           % remove the training data from the model
        end
        models{m} = mdl;
        oofM = oof(:, m); tstM = tst(:, m); timeM = time(m); mdlM = models{m}; %#ok<NASGU>
        save(interFile, 'oofM', 'tstM', 'timeM', 'mdlM', '-v7.3');
        fprintf('%-18s | CV RMSE = %.4f mmol/g | time (5 folds + final model) = %.1f s | saved\n', ...
                nlNames(m), sqrt(mean((oof(:, m) - ytr).^2)), time(m));
    end

    gasData.(g).step4 = struct('oof', oof, 'test', tst, 'time', time, ...
                               'models', {models}, 'predictors', {sel}, ...
                               'active', modelActive);
end

%% 4.2 benchmarkTable – comparison table
% THEORY: The linear baseline selected by CV in STEP 3 is added to the same table.
% "Gain (%)" = (baseline CV RMSE – model CV RMSE) / baseline CV RMSE.
% If a non-linear model does not provide this gain, the complexity is not worth it.
% Sorting is by CV RMSE; the test columns are for reporting only. R² is also
% given per pressure (the pooled R² is optimistic due to the pressure difference).
%
% Copilot: "Build benchmarkTable with CV and test RMSE, MAE and R², per-pressure
% test R², negative prediction count, training time and improvement over the
% CV-selected linear baseline from step 3; sort by CV RMSE and save as CSV."
%
% EXPECTED OUTPUT: For each gas a table of at most 7 rows (6 models +
% baseline) and a "Model selected by CV: ..." line. STEP 3 baseline CV RMSE
% values: CH4 1.352 mmol/g (M5), CO2 0.565 mmol/g (M3 Ridge).

for g = gases
    G   = gasData.(g);
    A   = G.step4;
    B   = G.step3;
    ytr = G.trainData.(targetVar);   yte = G.testData.(targetVar);
    Pte = G.testMeta.P_bar;          pressures = unique(Pte)';

    act     = find(A.active);
    mB      = find(step3ModelNames(B) == B.best);
    names   = [nlNames(act), "Baseline: " + B.best];
    oofAll  = [A.oof(:, act), B.oof(:, mB)];
    testAll = [A.test(:, act), B.test(:, mB)];
    timeAll = [A.time(act), NaN];
    rmseB   = sqrt(mean((B.oof(:, mB) - ytr).^2));

    benchmarkTable = table();
    for m = 1:numel(names)
        cvM = metrics(ytr, oofAll(:, m));
        te  = metrics(yte, testAll(:, m));
        r2P = arrayfun(@(p) metrics(yte(Pte == p), testAll(Pte == p, m)) * [0; 0; 1], pressures);
        benchmarkTable = [benchmarkTable; table(names(m), cvM(1), cvM(2), cvM(3), te(1), te(2), te(3), ...
                      r2P(1), r2P(end), sum(testAll(:, m) < 0), 100 * (rmseB - cvM(1)) / rmseB, timeAll(m), ...
             'VariableNames', {'Model', 'CV_RMSE', 'CV_MAE', 'CV_R2', 'Test_RMSE', 'Test_MAE', ...
                               'Test_R2', 'Test_R2_lowP', 'Test_R2_highP', 'NegativePred', ...
                               'Gain_pct', 'Time_s'})]; %#ok<AGROW>
    end
    benchmarkTable = sortrows(benchmarkTable, 'CV_RMSE');
    gasData.(g).step4.benchmarkTable = benchmarkTable;
    gasData.(g).step4.results        = benchmarkTable;    % for compatibility with v1
    gasData.(g).step4.names          = names;
    gasData.(g).step4.testAll        = testAll;
    gasData.(g).step4.best           = benchmarkTable.Model(1);
    writetable(benchmarkTable, mofPath("STEP4_benchmarkTable_" + g + ".csv"));

    fprintf('\n=== 4.2 %s – benchmarkTable (sorted by CV RMSE) ===\n', g);
    fprintf('(low P = %g bar, high P = %g bar; Gain = reduction of CV RMSE relative to the baseline)\n', ...
            pressures(1), pressures(end));
    disp(benchmarkTable);
    fprintf('Model selected by CV: %s\n', benchmarkTable.Model(1));
end

%% 4.3 Figures
% THEORY:
%  (a) CV RMSE bar chart: all models, baseline as a dashed line.
%  (b) Parity (test): non-linear models + baseline, coloured by pressure.
%  (c) Residual analysis (model selected by CV): check whether the funnel/curve
%      patterns of STEP 3 have disappeared.
%
% Copilot: "For each gas draw a bar chart of CV RMSE of all models with a
% dashed line at the baseline, parity plots of the test set colored by
% pressure, and a residual analysis panel for the best model."
%
% EXPECTED OUTPUT: 3 files per gas in the figures folder:
% STEP4_CV_comparison_<gas>.png, STEP4_parity_<gas>.png, STEP4_residual_<gas>.png

for g = gases
    G       = gasData.(g);
    A       = G.step4;
    S       = A.benchmarkTable;
    yte     = G.testData.(targetVar);
    Pts     = string(G.testMeta.P_bar) + " bar";
    Pte     = categorical(G.testMeta.P_bar);
    names   = A.names;
    testAll = A.testAll;

    % (a) CV RMSE comparison
    fig = figure('Name', "STEP4_CV_" + g, 'Color', 'w', 'Position', [30 30 900 450]);
    Sb  = flipud(S);
    barColor = repmat([0.20 0.45 0.70], height(Sb), 1);
    barColor(startsWith(Sb.Model, "Baseline"), :) = repmat([0.6 0.6 0.6], sum(startsWith(Sb.Model, "Baseline")), 1);
    b = barh(Sb.CV_RMSE, 'FaceColor', 'flat', 'EdgeColor', 'none');
    b.CData = barColor;
    yticks(1:height(Sb)); yticklabels(Sb.Model);
    xline(S.CV_RMSE(startsWith(S.Model, "Baseline")), 'k--', 'linear baseline', 'LabelVerticalAlignment', 'bottom');
    for k = 1:height(Sb)
        text(Sb.CV_RMSE(k), k, sprintf('  %.3f', Sb.CV_RMSE(k)), 'VerticalAlignment', 'middle', 'FontSize', 9);
    end
    xlim([0, max(Sb.CV_RMSE) * 1.2]);
    set(gca, 'TickLabelInterpreter', 'none', 'Box', 'off', 'TickDir', 'out');
    xlabel('CV RMSE (mmol/g)');
    title(sprintf('%s – per-MOF %d-fold CV error (lower = better)', g, kFold));
    grid on
    saveFigure(fig, "STEP4_CV_comparison_" + g + ".png", outFolder);

    % (b) Parity
    nT  = numel(names);
    fig = figure('Name', "STEP4_parity_" + g, 'Color', 'w', 'Position', [30 30 1500 800]);
    tl  = tiledlayout(fig, 2, ceil(nT / 2), 'TileSpacing', 'compact');
    lim = [0, max([yte; testAll(:)]) * 1.05];
    for m = 1:nT
        nexttile(tl);
        gscatter(yte, testAll(:, m), Pts, [], '.', 8);
        hold on; plot(lim, lim, 'k--', 'LineWidth', 1, 'HandleVisibility', 'off'); hold off
        xlim(lim); ylim([min(0, min(testAll(:, m))), lim(2)]);
        te = metrics(yte, testAll(:, m));
        title(sprintf('%s\nTest RMSE = %.3f mmol/g, R² = %.3f', names(m), te(1), te(3)), 'Interpreter', 'none');
        xlabel('Actual uptake (mmol/g)'); ylabel('Predicted (mmol/g)');
        legend('Location', 'northwest'); grid on; axis square
    end
    title(tl, sprintf('%s – non-linear models + ANN, testData parity plots', g));
    saveFigure(fig, "STEP4_parity_" + g + ".png", outFolder);

    % (c) Residual analysis – model selected by CV
    m     = find(names == A.best);
    yh    = testAll(:, m);
    resid = yte - yh;
    fig = figure('Name', "STEP4_residual_" + g, 'Color', 'w', 'Position', [30 30 1200 800]);
    tl  = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact');
    nexttile(tl);
    gscatter(yh, resid, Pts, [], '.', 8); yline(0, 'k--', 'HandleVisibility', 'off');
    xlabel('Predicted (mmol/g)'); ylabel('Residual = actual – predicted (mmol/g)');
    title('Residual vs predicted'); grid on
    nexttile(tl);
    histogram(resid, 50); xlabel('Residual (mmol/g)'); ylabel('Frequency (count)');
    title('Residual distribution'); grid on
    nexttile(tl);
    qqplot(resid); title('Normal Q-Q plot'); grid on
    nexttile(tl);
    boxchart(Pte, resid); yline(0, 'k--');
    xlabel('Pressure P (bar)'); ylabel('Residual (mmol/g)'); title('Residual by pressure'); grid on
    title(tl, sprintf('%s – residual analysis: %s (testData)', g, A.best));
    saveFigure(fig, "STEP4_residual_" + g + ".png", outFolder);
end

%% 4.4 Summary across gases, bestModel and saving
% THEORY: For each gas the model with the lowest CV RMSE becomes 'bestModel' (Chapter 2).
% If the baseline wins, bestModel is the linear model; in that case we conclude
% that the non-linear models are not worth the complexity.
%
% Copilot: "Print the CV-selected model of each gas next to its linear
% baseline, put benchmarkTable and bestModel of the active gas into the
% workspace and save gasData to MOF_STEP4.mat."
%
% EXPECTED OUTPUT: A one-row summary table per gas, a "bestModel (CH4): ..."
% line and "MOF_STEP4.mat saved."

summaryTab = table();
for g = gases
    A  = gasData.(g).step4;
    S  = A.benchmarkTable;
    iB = find(startsWith(S.Model, "Baseline"));
    % bestModel: object of the winning non-linear model; its name if the baseline wins
    iN = find(nlNames == S.Model(1));
    if isempty(iN)
        gasData.(g).step4.bestModel = S.Model(1);         % STEP 3 linear model
    else
        gasData.(g).step4.bestModel = A.models{iN};
    end
    summaryTab = [summaryTab; table(g, S.Model(1), S.CV_RMSE(1), S.Test_RMSE(1), S.Test_R2(1), ...
                        S.Test_R2_lowP(1), S.Test_R2_highP(1), S.CV_RMSE(iB), S.Test_R2(iB), S.Gain_pct(1), ...
            'VariableNames', {'Gas', 'BestModel', 'CV_RMSE', 'Test_RMSE', 'Test_R2', ...
                              'Test_R2_lowP', 'Test_R2_highP', 'Baseline_CV_RMSE', ...
                              'Baseline_Test_R2', 'Gain_pct'})]; %#ok<AGROW>
end
fprintf('\n=== 4.4 Model selected by CV and linear baseline per gas ===\n');
disp(summaryTab);
writetable(summaryTab, mofPath("STEP4_summary.csv"));

activeGas        = "CH4";                                 % change this for CO2
trainData        = gasData.(activeGas).trainData;
testData         = gasData.(activeGas).testData;
selectedFeatures = gasData.(activeGas).selectedFeatures;
benchmarkTable   = gasData.(activeGas).step4.benchmarkTable;
bestModel        = gasData.(activeGas).step4.bestModel;
fprintf('bestModel (%s): %s\n', activeGas, gasData.(activeGas).step4.best);

save(mofPath('MOF_STEP4.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold', ...
     'nlNames', 'modelActive', 'treeOpt', 'rfOpt', 'boostOpt', 'gprOpt', 'annOpt', '-v7.3');
fprintf('MOF_STEP4.mat saved. Next step: STEP 5 (hyperparameter optimization).\n');

%% ======================================================================
% LOCAL FUNCTIONS
% ======================================================================
function mdl = trainANN(X, y, mof, s)
% Trains a feedforward network with 2 hidden layers using trainnet.
% Validation set: s.ValRatio of the given (training) MOFs, per MOF.
% The target is scaled only with the mean/std of this training part.
    mofU   = unique(mof);
    nVal   = max(1, round(s.ValRatio * numel(mofU)));
    valMOF = mofU(randperm(numel(mofU), nVal));
    va     = ismember(mof, valMOF);

    yMu = mean(y(~va));   ySd = std(y(~va));              % target scaling (leakage-free)
    Xt  = X(~va, :);      yt  = (y(~va) - yMu) / ySd;
    Xv  = X(va, :);       yv  = (y(va)  - yMu) / ySd;

    layers = featureInputLayer(size(X, 2), 'Normalization', 'none');   % inputs are already z-scaled
    for h = s.Hidden
        layers = [layers; fullyConnectedLayer(h); reluLayer]; %#ok<AGROW>
    end
    layers = [layers; fullyConnectedLayer(1)];

    options = trainingOptions('adam', ...
        'MaxEpochs', s.MaxEpoch, 'MiniBatchSize', s.MiniBatch, ...
        'InitialLearnRate', s.LearnRate, 'L2Regularization', s.L2, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {Xv, yv}, ...
        'ValidationFrequency', max(1, floor(size(Xt, 1) / s.MiniBatch)), ...   % once per epoch
        'ValidationPatience', s.Patience, ...
        'Verbose', false, 'Plots', 'none');
    try
        options.OutputNetwork = 'best-validation';         % R2024a and later
    catch
        options.OutputNetwork = 'best-validation-loss';    % R2023b
    end

    net = trainnet(Xt, yt, layers, 'mse', options);
    mdl = struct('type', 'ANN', 'net', net, 'yMu', yMu, 'ySd', ySd);
end

function yhat = predictModel(mdl, X)
% Common prediction for all models: if it is an ANN struct, run the network and
% undo the scaling; otherwise use the Statistics Toolbox predict function.
% (Also accepts ANN structs saved by the older version: field 'tur' = 'YSA'.)
    if isANN(mdl)
        try
            z = minibatchpredict(mdl.net, X);              % R2024a and later
        catch
            z = predict(mdl.net, X);
        end
        yhat = double(extractdataIfNeeded(z)) * mdl.ySd + mdl.yMu;
        yhat = yhat(:);
    else
        yhat = predict(mdl, X);
    end
end

function tf = isANN(mdl)
    tf = isstruct(mdl) && ((isfield(mdl, 'type') && strcmp(mdl.type, 'ANN')) || ...
                           (isfield(mdl, 'tur')  && strcmp(mdl.tur, 'YSA')));
end

function z = extractdataIfNeeded(z)
    if isa(z, 'dlarray'), z = extractdata(z); end
end

function names = step3ModelNames(B)
% Returns the STEP 3 model names in the order of the oof columns.
    names = ["M1 MLR", "M2 MLR+P interaction", "M3 Ridge", "M4 Lasso", "M5 MLR+P (log target)"];
    assert(size(B.oof, 2) == numel(names), 'Number of STEP 3 models differs from the expected value.');
end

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
