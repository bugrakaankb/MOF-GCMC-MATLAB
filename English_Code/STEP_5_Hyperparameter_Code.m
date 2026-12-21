%% MOF GAS ADSORPTION – STEP 5: HYPERPARAMETER OPTIMIZATION (BAYESIAN)
% Course      : Artificial Intelligence in Chemical Engineering
% Prerequisite: MOF_Projesi_STEP4_v2.m has been run and MOF_STEP4.mat exists.
% Output      : Tuned RF, LSBoost and ANN models for each gas,
%               benchmarkTable compared with STEP 4 (default settings),
%               bestModel, figures (Figures\STEP5_*.png), MOF_STEP5.mat
%
% CONTENTS
%   5.0 Load the data, parameters, models to be tuned
%   5.1 Bayesian optimization (bayesopt) – objective: per-MOF 5-fold CV RMSE
%   5.2 Retrain on all of trainData with the best settings, test once
%   5.3 benchmarkTable: default (STEP 4) and tuned models
%   5.4 Figures: convergence curves, CV comparison, parity
%   5.5 Summary across gases, bestModel and saving
%
% WHY THESE THREE MODELS? In STEP 4 the tree ensembles gave the best results for
% both gases (CH4: LSBoost, CO2: Random Forest). The ANN (trainnet) is mandatory
% by project rules and had a negative prediction problem for CO2.
% GPR (8 min/evaluation) and SVR are not tuned in this step because of the run
% time; they stay in the table with their default STEP 4 results.
%
% GOLDEN RULE (Chapter 2): Hyperparameter tuning is done ONLY on trainData, with
% the SAME per-MOF folds as STEPS 3–4. MATLAB's built-in 'OptimizeHyperparameters'
% option splits rows randomly; the two pressure rows of the same MOF fall into
% different folds and the CV score is optimistic due to leakage. Therefore we use
% bayesopt with our own per-MOF CV function.
% testData is used ONCE, only in 5.2, with the selected settings.

%% 5.0 Load the data and parameters
% THEORY: A hyperparameter is a setting that the model does not learn from the
% data but that we choose in advance (e.g. number of trees, learning rate, number
% of neurons). Grid search tries every combination and is expensive.
% Bayesian optimization instead builds a surrogate model (Gaussian process) of
% the CV error from the tried points and places the next trial where the
% "expected improvement" is highest. This reaches a good setting with few trials.
%
% Copilot: "Load gasData, target and kFold from MOF_STEP4.mat if they are not
% in the workspace, check that bayesopt and trainnet exist, and set the number
% of Bayesian optimization evaluations for random forest, LSBoost and a
% trainnet neural network."
%
% EXPECTED OUTPUT: "MOF_STEP4.mat loaded." and a line giving the number of trials.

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
    needLoad = ~isfield(gasData.(fn{1}), 'step4');
end
if needLoad
    if ~isfile(mofPath('MOF_STEP4.mat'))
        error('MOF_STEP4.mat not found. Run MOF_Projesi_STEP4_v2.m first.');
    end
    load(mofPath('MOF_STEP4.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold', ...
         'nlNames', 'annOpt');
    fprintf('MOF_STEP4.mat loaded.\n');
end
if ~exist('bayesopt', 'file'), error('bayesopt not found (Statistics and Machine Learning Toolbox).'); end
if ~exist('trainnet', 'file'), error('trainnet not found (Deep Learning Toolbox).'); end

gases       = string(fieldnames(gasData))';
targetVar   = char(target);
outFolder   = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)
interFolder = "STEP5_inter";               % intermediate save for each (gas, model)
% if ~isfolder(interFolder), mkdir(interFolder); end   % (folders are now created by mofPath)

tuneModels = ["RF", "LSBoost", "ANN"];
fileTags   = ["RF", "LSBoost", "ANN"];   % tags used in the intermediate file names
tuneNames  = ["T3 Random Forest (tuned)", "T4 LSBoost (tuned)", "T6 ANN (tuned)"];
numEvals   = struct('RF', 30, 'LSBoost', 30, 'ANN', 15);   % ANN: ~3 min/trial
rfTrees    = 300;                        % RF number of trees fixed (more only slows it down)

fprintf('Gases: %s | per-MOF %d-fold CV | number of trials: RF %d, LSBoost %d, ANN %d\n', ...
        strjoin(gases, ', '), kFold, numEvals.RF, numEvals.LSBoost, numEvals.ANN);

%% 5.1 Bayesian optimization (each gas, each model)
% THEORY – hyperparameters searched and their physical/statistical meaning:
%  RF     : MinLeafSize (minimum observations per leaf; larger = smoother, less
%           memorisation), NumVariablesToSample (number of variables tried at
%           each split; smaller = more diverse trees, lower variance).
%  LSBoost: NumLearningCycles (number of trees), LearnRate (contribution of each
%           tree; a small learning rate needs more trees but is more stable),
%           MaxNumSplits (tree depth = level of interaction captured),
%           MinLeafSize.
%  ANN    : number of neurons in the two hidden layers, L2 penalty (weight
%           decay), initial learning rate and target transform:
%           'raw' or 'log' = log(1 + y). With the log transform the prediction is
%           back-transformed with exp(z) – 1 and can never go below –1;
%           in practice it largely removes the negative uptake problem
%           and balances the right-skewed distribution of CO2 (skewness 6.4 in EDA).
%  Ranges searched on a logarithmic scale ('Transform','log') are used when the
%  value matters as an order of magnitude.
%
% Copilot: "For each gas and for random forest, LSBoost and a trainnet
% network, run bayesopt with expected-improvement-plus, where the objective
% is the RMSE of out-of-fold predictions using the existing MOF-based folds
% of trainData only; save the best hyperparameters and the minimum objective
% trace after each model."
%
% EXPECTED OUTPUT: bayesopt table rows for each trial (Iter, Eval result,
% Objective = CV RMSE mmol/g, time and hyperparameters), and at the end of each
% model a "Best CV RMSE = ... | settings: ..." line. Intermediate files are
% written to the STEP5_inter folder; when re-run, finished models are skipped.

for g = gases
    G     = gasData.(g);
    sel   = cellstr(G.selectedFeatures);
    Xtr   = G.trainData{:, sel};    ytr = G.trainData.(targetVar);
    mofTr = string(G.trainMeta.MOF_ID);
    fold  = G.fold;
    p     = numel(sel);
    fprintf('\n=== 5.1 %s – %d inputs, %d training rows ===\n', g, p, numel(ytr));

    for i = 1:numel(tuneModels)
        t = tuneModels(i);
        interFile = mofPath(fullfile(interFolder, sprintf('%s_%s.mat', g, fileTags(i))));
        if isfile(interFile)
            R = loadInterFile(interFile);
            gasData.(g).step5.(t) = R;
            fprintf('%-8s | loaded from intermediate file | best CV RMSE = %.4f mmol/g\n', t, R.bestCV);
            continue
        end

        switch t
            case "RF"
                variables = [ ...
                    optimizableVariable('MinLeafSize', [1 50], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('NumVariablesToSample', [1 p], 'Type', 'integer')];
            case "LSBoost"
                variables = [ ...
                    optimizableVariable('NumLearningCycles', [100 1500], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('LearnRate', [0.01 0.3], 'Transform', 'log'), ...
                    optimizableVariable('MaxNumSplits', [5 200], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('MinLeafSize', [1 50], 'Type', 'integer', 'Transform', 'log')];
            case "ANN"
                variables = [ ...
                    optimizableVariable('Hidden1', [16 256], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('Hidden2', [8 128], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('L2', [1e-6 1e-2], 'Transform', 'log'), ...
                    optimizableVariable('LearnRate', [1e-4 1e-2], 'Transform', 'log'), ...
                    optimizableVariable('Target', {'raw', 'log'}, 'Type', 'categorical')];
        end

        objective = @(prm) cvScore(makeTrainer(t, prm, rfTrees, annOpt), Xtr, ytr, mofTr, fold);
        rng(42);
        tic;
        result = bayesopt(objective, variables, ...
            'MaxObjectiveEvaluations', numEvals.(t), ...
            'AcquisitionFunctionName', 'expected-improvement-plus', ...
            'IsObjectiveDeterministic', true, ...          % rng(42) fixed in every evaluation
            'UseParallel', false, 'PlotFcn', [], 'Verbose', 1);
        optTime    = toc;
        bestParams = result.XAtMinObjective;
        bestCV     = result.MinObjective;
        trace      = result.ObjectiveMinimumTrace;         % for the convergence curve
        save(interFile, 'bestParams', 'bestCV', 'trace', 'optTime');
        gasData.(g).step5.(t) = struct('bestParams', bestParams, 'bestCV', bestCV, ...
                                       'trace', trace, 'optTime', optTime);
        fprintf('%-8s | Best CV RMSE = %.4f mmol/g | time = %.0f s | settings:\n', t, bestCV, optTime);
        disp(bestParams);
    end
end

%% 5.2 Retraining with the best settings and testing (once)
% THEORY: The best CV score found by Bayesian optimization is slightly optimistic:
% we picked "the luckiest" of 30 settings (selection bias).
% Therefore with the best setting (1) the OOF predictions are recomputed with the
% same folds (for the CV columns of benchmarkTable) and (2) the model is trained
% on ALL of trainData and predicts testData only once. This test result is the
% honest measure of the true generalisation performance.
%
% Copilot: "Refit each tuned model with its best hyperparameters, compute
% out-of-fold predictions with the same MOF folds, then train on all of
% trainData and predict testData once."
%
% EXPECTED OUTPUT: A "CV RMSE = ... | Test RMSE = ..." line for each gas and
% model (the CV value should equal the best value from 5.1).

for g = gases
    G     = gasData.(g);
    sel   = cellstr(G.selectedFeatures);
    Xtr   = G.trainData{:, sel};    ytr = G.trainData.(targetVar);
    Xte   = G.testData{:, sel};     yte = G.testData.(targetVar);
    mofTr = string(G.trainMeta.MOF_ID);
    fold  = G.fold;
    nT    = numel(tuneModels);
    oof   = nan(numel(ytr), nT);   tst = nan(numel(yte), nT);
    models = cell(1, nT);
    fprintf('\n=== 5.2 %s – retraining the tuned models ===\n', g);
    for i = 1:nT
        t   = tuneModels(i);
        trn = makeTrainer(t, gasData.(g).step5.(t).bestParams, rfTrees, annOpt);
        [~, oof(:, i)] = cvScore(trn, Xtr, ytr, mofTr, fold);
        rng(42);
        mdl = trn(Xtr, ytr, mofTr);
        tst(:, i) = predictModel(mdl, Xte);
        if isobject(mdl) && ismethod(mdl, 'compact'), mdl = compact(mdl); end
        models{i} = mdl;
        fprintf('%-28s | CV RMSE = %.4f | Test RMSE = %.4f mmol/g\n', tuneNames(i), ...
                sqrt(mean((oof(:, i) - ytr).^2)), sqrt(mean((tst(:, i) - yte).^2)));
    end
    gasData.(g).step5.oof    = oof;
    gasData.(g).step5.test   = tst;
    gasData.(g).step5.models = models;
end

%% 5.3 benchmarkTable – default (STEP 4) and tuned models
% THEORY: The table holds the 6 default models of STEP 4, the 3 tuned models and
% the STEP 3 linear baseline together. "Gain (%)" is again relative to the baseline.
% Sorting is by CV RMSE; bestModel is the first row of this ranking.
%
% Copilot: "Combine the default step-4 models, the tuned models and the
% linear baseline into benchmarkTable with CV and test metrics, sort by CV
% RMSE and save as CSV."
%
% EXPECTED OUTPUT: A 10-row table per gas and the "Model selected by CV".
% STEP 4 best ones for comparison: CH4 LSBoost 1.026; CO2 RF 0.436 mmol/g.

for g = gases
    G   = gasData.(g);
    A4  = G.step4;   A5 = G.step5;   B = G.step3;
    ytr = G.trainData.(targetVar);   yte = G.testData.(targetVar);
    Pte = G.testMeta.P_bar;          pressures = unique(Pte)';

    act     = find(A4.active);
    mB      = find(step3ModelNames(B) == B.best);
    names   = [nlNames(act) + " (default)", tuneNames, "Baseline: " + B.best];
    oofAll  = [A4.oof(:, act), A5.oof, B.oof(:, mB)];
    testAll = [A4.test(:, act), A5.test, B.test(:, mB)];
    rmseB   = sqrt(mean((B.oof(:, mB) - ytr).^2));

    benchmarkTable = table();
    for m = 1:numel(names)
        cvM = metrics(ytr, oofAll(:, m));
        te  = metrics(yte, testAll(:, m));
        r2P = arrayfun(@(q) metrics(yte(Pte == q), testAll(Pte == q, m)) * [0; 0; 1], pressures);
        benchmarkTable = [benchmarkTable; table(names(m), cvM(1), cvM(2), cvM(3), te(1), te(2), te(3), ...
                      r2P(1), r2P(end), sum(testAll(:, m) < 0), 100 * (rmseB - cvM(1)) / rmseB, ...
             'VariableNames', {'Model', 'CV_RMSE', 'CV_MAE', 'CV_R2', 'Test_RMSE', 'Test_MAE', ...
                               'Test_R2', 'Test_R2_lowP', 'Test_R2_highP', 'NegativePred', ...
                               'Gain_pct'})]; %#ok<AGROW>
    end
    benchmarkTable = sortrows(benchmarkTable, 'CV_RMSE');
    gasData.(g).step5.benchmarkTable = benchmarkTable;
    gasData.(g).step5.names   = names;
    gasData.(g).step5.testAll = testAll;
    gasData.(g).step5.best    = benchmarkTable.Model(1);
    writetable(benchmarkTable, mofPath("STEP5_benchmarkTable_" + g + ".csv"));

    % Also save the tuned hyperparameters (for the presentation)
    paramTab = table();
    for t = tuneModels
        a = A5.(t).bestParams;
        txt = strjoin(string(a.Properties.VariableNames) + " = " + ...
                      string(cellfun(@(v) char(string(v)), table2cell(a), 'UniformOutput', false)), ", ");
        paramTab = [paramTab; table(t, txt, A5.(t).bestCV, A5.(t).optTime, ...
                   'VariableNames', {'Model', 'BestParams', 'BestCV_RMSE', 'OptTime_s'})]; %#ok<AGROW>
    end
    writetable(paramTab, mofPath("STEP5_hyperparameters_" + g + ".csv"));

    fprintf('\n=== 5.3 %s – benchmarkTable (sorted by CV RMSE) ===\n', g);
    disp(benchmarkTable);
    disp(paramTab);
    fprintf('Model selected by CV: %s\n', benchmarkTable.Model(1));
end

%% 5.4 Figures
% THEORY:
%  (a) Convergence curve: best CV RMSE so far versus the number of trials.
%      If the curve flattens early, the number of trials is sufficient.
%  (b) CV RMSE bar chart of the default and tuned models.
%  (c) Test parity plot for bestModel (coloured by pressure).
%
% Copilot: "Plot the minimum objective trace of each tuned model, a grouped
% bar chart comparing default and tuned CV RMSE, and a parity plot of the
% best model on testData colored by pressure."
%
% EXPECTED OUTPUT: 3 files per gas in the figures folder:
% STEP5_convergence_<gas>.png, STEP5_CV_comparison_<gas>.png, STEP5_parity_<gas>.png

for g = gases
    G  = gasData.(g);   A5 = G.step5;   S = A5.benchmarkTable;
    yte = G.testData.(targetVar);
    Pts = string(G.testMeta.P_bar) + " bar";

    % (a) convergence
    fig = figure('Name', "STEP5_convergence_" + g, 'Color', 'w', 'Position', [30 30 1300 400]);
    tl  = tiledlayout(fig, 1, numel(tuneModels), 'TileSpacing', 'compact');
    for i = 1:numel(tuneModels)
        nexttile(tl);
        trace = A5.(tuneModels(i)).trace;
        plot(1:numel(trace), trace, '-o', 'LineWidth', 1.2, 'MarkerSize', 4);
        xlabel('Number of trials (–)'); ylabel('Best CV RMSE (mmol/g)');
        title(tuneNames(i)); grid on
    end
    title(tl, sprintf('%s – Bayesian optimization convergence curves (per-MOF CV)', g));
    saveFigure(fig, "STEP5_convergence_" + g + ".png", outFolder);

    % (b) default vs tuned
    pairs = ["N3 Random Forest", "N4 LSBoost", "N6 ANN (trainnet)"];
    V = nan(numel(pairs), 2);
    for i = 1:numel(pairs)
        V(i, 1) = S.CV_RMSE(S.Model == pairs(i) + " (default)");
        V(i, 2) = S.CV_RMSE(S.Model == tuneNames(i));
    end
    fig = figure('Name', "STEP5_CV_" + g, 'Color', 'w', 'Position', [30 30 800 450]);
    b = bar(categorical(["Random Forest", "LSBoost", "ANN (trainnet)"]), V);
    legend(b, {'Default (STEP 4)', 'Tuned (STEP 5)'}, 'Location', 'northeast');
    iB = startsWith(S.Model, "Baseline");
    yline(S.CV_RMSE(iB), 'k--', 'linear baseline', 'HandleVisibility', 'off');
    ylabel('CV RMSE (mmol/g)');
    title(sprintf('%s – effect of hyperparameter tuning (lower = better)', g)); grid on
    saveFigure(fig, "STEP5_CV_comparison_" + g + ".png", outFolder);

    % (c) bestModel parity
    m  = find(A5.names == A5.best);
    yh = A5.testAll(:, m);
    te = metrics(yte, yh);
    lim = [0, max([yte; yh]) * 1.05];
    fig = figure('Name', "STEP5_parity_" + g, 'Color', 'w', 'Position', [30 30 650 600]);
    gscatter(yte, yh, Pts, [], '.', 10);
    hold on; plot(lim, lim, 'k--', 'HandleVisibility', 'off'); hold off
    xlim(lim); ylim([min(0, min(yh)), lim(2)]); axis square; grid on
    xlabel('Actual uptake (mmol/g)'); ylabel('Predicted (mmol/g)');
    title(sprintf('%s – bestModel: %s\nTest RMSE = %.3f mmol/g, R² = %.3f', g, A5.best, te(1), te(3)), ...
          'Interpreter', 'none');
    legend('Location', 'northwest');
    saveFigure(fig, "STEP5_parity_" + g + ".png", outFolder);
end

%% 5.5 Summary across gases, bestModel and saving
% Copilot: "Print the CV-selected model of each gas with its CV and test
% metrics next to the step-4 best and the linear baseline, put benchmarkTable
% and bestModel of the active gas into the workspace and save MOF_STEP5.mat."
%
% EXPECTED OUTPUT: A one-row summary per gas, "bestModel (CH4): ..." and
% "MOF_STEP5.mat saved."

summaryTab = table();
for g = gases
    A4 = gasData.(g).step4;   A5 = gasData.(g).step5;   S = A5.benchmarkTable;
    iB = find(startsWith(S.Model, "Baseline"));
    % bestModel object
    iT = find(tuneNames == S.Model(1));
    iN = find(nlNames + " (default)" == S.Model(1));
    if ~isempty(iT)
        gasData.(g).step5.bestModel = A5.models{iT};
    elseif ~isempty(iN)
        gasData.(g).step5.bestModel = A4.models{iN};
    else
        gasData.(g).step5.bestModel = S.Model(1);          % STEP 3 linear model
    end
    S4 = A4.benchmarkTable;
    summaryTab = [summaryTab; table(g, S.Model(1), S.CV_RMSE(1), S.Test_RMSE(1), S.Test_R2(1), ...
                        S.Test_R2_lowP(1), S.Test_R2_highP(1), S.NegativePred(1), ...
                        S4.Model(1), S4.CV_RMSE(1), S.CV_RMSE(iB), S.Gain_pct(1), ...
            'VariableNames', {'Gas', 'BestModel', 'CV_RMSE', 'Test_RMSE', 'Test_R2', ...
                              'Test_R2_lowP', 'Test_R2_highP', 'NegativePred', ...
                              'STEP4_Best', 'STEP4_CV_RMSE', 'Baseline_CV_RMSE', 'Gain_pct'})]; %#ok<AGROW>
end
fprintf('\n=== 5.5 Model selected by CV per gas ===\n');
disp(summaryTab);
writetable(summaryTab, mofPath("STEP5_summary.csv"));

activeGas        = "CH4";                                 % change this for CO2
trainData        = gasData.(activeGas).trainData;
testData         = gasData.(activeGas).testData;
selectedFeatures = gasData.(activeGas).selectedFeatures;
benchmarkTable   = gasData.(activeGas).step5.benchmarkTable;
bestModel        = gasData.(activeGas).step5.bestModel;
fprintf('bestModel (%s): %s\n', activeGas, gasData.(activeGas).step5.best);

save(mofPath('MOF_STEP5.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold', ...
     'nlNames', 'annOpt', 'tuneModels', 'tuneNames', 'numEvals', 'rfTrees', '-v7.3');
fprintf('MOF_STEP5.mat saved. Next step: STEP 6 (model interpretation / variable importance).\n');

%% ======================================================================
% LOCAL FUNCTIONS
% ======================================================================
function f = makeTrainer(kind, prm, rfTrees, annOpt)
% Builds a training function from a hyperparameter row (bayesopt table).
% All training functions have the same signature: mdl = f(X, y, mof).
    switch kind
        case "RF"
            f = @(X, y, mof) fitrensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', rfTrees, ...
                    'Learners', templateTree('MinLeafSize', prm.MinLeafSize, ...
                    'NumVariablesToSample', prm.NumVariablesToSample));
        case "LSBoost"
            f = @(X, y, mof) fitrensemble(X, y, 'Method', 'LSBoost', ...
                    'NumLearningCycles', prm.NumLearningCycles, 'LearnRate', prm.LearnRate, ...
                    'Learners', templateTree('MaxNumSplits', prm.MaxNumSplits, ...
                    'MinLeafSize', prm.MinLeafSize));
        case "ANN"
            s = annOpt;
            s.Hidden    = [prm.Hidden1, prm.Hidden2];
            s.L2        = prm.L2;
            s.LearnRate = prm.LearnRate;
            s.Target    = char(prm.Target);
            f = @(X, y, mof) trainANN(X, y, mof, s);
        otherwise
            error('Unknown model type: %s', kind);
    end
end

function R = loadInterFile(file)
% Loads an intermediate result; also converts files saved by the older
% (Turkish-named) version of this script to the current names.
    S = load(file);
    if isfield(S, 'bestParams')
        R = struct('bestParams', S.bestParams, 'bestCV', S.bestCV, 'trace', S.trace, 'optTime', S.optTime);
        return
    end
    a = S.enIyiAyar;                                       % older file
    oldNames = {'Gizli1', 'Gizli2', 'OgrenmeHizi', 'Hedef'};
    newNames = {'Hidden1', 'Hidden2', 'LearnRate', 'Target'};
    for k = 1:numel(oldNames)
        if ismember(oldNames{k}, a.Properties.VariableNames)
            a = renamevars(a, oldNames{k}, newNames{k});
        end
    end
    if ismember('Target', a.Properties.VariableNames)
        a.Target = categorical(replace(string(a.Target), "ham", "raw"), {'raw', 'log'});
    end
    R = struct('bestParams', a, 'bestCV', S.enIyiCV, 'trace', S.iz, 'optTime', S.sureOpt);
end

function [rmse, oof] = cvScore(trainFn, X, y, mof, fold)
% Out-of-fold (OOF) prediction and CV RMSE with the per-MOF folds.
% rng(42) in every fold: the same setting always gives the same score (deterministic objective).
    oof = nan(size(y));
    for k = unique(fold(:))'
        te  = fold == k;
        rng(42);
        mdl = trainFn(X(~te, :), y(~te), mof(~te));
        oof(te) = predictModel(mdl, X(te, :));
    end
    rmse = sqrt(mean((oof - y).^2));
end

function mdl = trainANN(X, y, mof, s)
% Feedforward network with trainnet. The validation set is split per MOF from
% the training MOFs. Target transform (s.Target): 'raw' or 'log' = log(1 + y).
    if ~isfield(s, 'Target'), s.Target = 'raw'; end
    mofU   = unique(mof);
    nVal   = max(1, round(s.ValRatio * numel(mofU)));
    valMOF = mofU(randperm(numel(mofU), nVal));
    va     = ismember(mof, valMOF);

    if strcmp(s.Target, 'log'), yd = log1p(max(y, 0)); else, yd = y; end
    yMu = mean(yd(~va));   ySd = std(yd(~va));            % only from the training part
    Xt  = X(~va, :);       yt  = (yd(~va) - yMu) / ySd;
    Xv  = X(va, :);        yv  = (yd(va)  - yMu) / ySd;

    layers = featureInputLayer(size(X, 2), 'Normalization', 'none');
    for h = s.Hidden
        layers = [layers; fullyConnectedLayer(h); reluLayer]; %#ok<AGROW>
    end
    layers = [layers; fullyConnectedLayer(1)];

    options = trainingOptions('adam', ...
        'MaxEpochs', s.MaxEpoch, 'MiniBatchSize', s.MiniBatch, ...
        'InitialLearnRate', s.LearnRate, 'L2Regularization', s.L2, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {Xv, yv}, ...
        'ValidationFrequency', max(1, floor(size(Xt, 1) / s.MiniBatch)), ...
        'ValidationPatience', s.Patience, ...
        'Verbose', false, 'Plots', 'none');
    try
        options.OutputNetwork = 'best-validation';
    catch
        options.OutputNetwork = 'best-validation-loss';
    end
    net = trainnet(Xt, yt, layers, 'mse', options);
    mdl = struct('type', 'ANN', 'net', net, 'yMu', yMu, 'ySd', ySd, 'target', s.Target);
end

function yhat = predictModel(mdl, X)
% Common prediction: if it is an ANN struct, run the network and undo the scaling
% and the log transform; otherwise use predict.
% (Also accepts ANN structs saved by the older version: 'tur'/'YSA', 'hedef'.)
    if isANN(mdl)
        try
            z = minibatchpredict(mdl.net, X);
        catch
            z = predict(mdl.net, X);
        end
        if isa(z, 'dlarray'), z = extractdata(z); end
        yhat = double(z(:)) * mdl.ySd + mdl.yMu;
        if (isfield(mdl, 'target') && strcmp(mdl.target, 'log')) || ...
           (isfield(mdl, 'hedef')  && strcmp(mdl.hedef, 'log'))
            yhat = expm1(yhat);
        end
    else
        yhat = predict(mdl, X);
    end
end

function tf = isANN(mdl)
    tf = isstruct(mdl) && ((isfield(mdl, 'type') && strcmp(mdl.type, 'ANN')) || ...
                           (isfield(mdl, 'tur')  && strcmp(mdl.tur, 'YSA')));
end

function names = step3ModelNames(B)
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
