%% MOF GAS ADSORPTION – STEP 3: LINEAR BASELINE MODEL
% Course      : Artificial Intelligence in Chemical Engineering
% Prerequisite: MOF_Projesi_STEP2.m has been run and MOF_STEP2.mat exists.
% Output      : Cross-validation (CV) and test results of the linear models for
%               each gas, figures (Figures\STEP3_*.png), MOF_STEP3.mat
%
% CONTENTS
%   3.0 Load the data, parameters, per-MOF 5-fold CV split
%   3.1 M1 – Multiple linear regression (MLR, Chapter 2 baseline)
%   3.2 M2 – MLR + pressure interaction;  M5 – same model, log10(target)
%   3.3 M3 – Ridge, M4 – Lasso (λ selected with per-MOF CV)
%   3.4 Comparison table (model selection by CV, test reported once)
%   3.5 Figures: parity, residual analysis, λ curves, Lasso coefficients
%   3.6 Summary across gases and saving
%
% GOLDEN RULE (Chapter 2): Model and hyperparameter (λ) selection is done ONLY
% with cross-validation on trainData. testData is used ONCE, at the very end,
% only to report the selected models.

%% 3.0 Load the data and parameters
% THEORY: The linear model is the "bar to clear" for the later non-linear
% models (tree, SVM, ensemble, GPR). If a complex model does not clearly beat
% this bar, the complexity is not worth it.
% The CV split is also done PER MOF as in STEP 1B: the two pressure rows of the
% same MOF always stay in the same fold; otherwise the CV score is optimistic
% due to leakage.
%
% Copilot: "Load gasData and target from MOF_STEP2.mat, set rng(42), and
% assign every training MOF to one of 5 folds so that both pressure rows of
% a MOF are always in the same fold."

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
cd(dataFolder);
needLoad = ~exist('gasData', 'var');
if ~needLoad
    fn = fieldnames(gasData);
    needLoad = ~isfield(gasData.(fn{1}), 'selectedFeatures');
end
if needLoad
    load(mofPath('MOF_STEP2.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames');
    fprintf('MOF_STEP2.mat loaded.\n');
end
gases     = string(fieldnames(gasData))';
targetVar = char(target);
outFolder = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)

kFold      = 5;                           % per-MOF k-fold CV
ridgeGrid  = logspace(-3, 5, 50);         % Ridge penalty coefficient k
lassoGrid  = logspace(-5, 0, 50);         % Lasso λ
modelNames = ["M1 MLR", "M2 MLR+P interaction", "M3 Ridge", "M4 Lasso", "M5 MLR+P (log target)"];

fprintf('Gases: %s | %d-fold per-MOF CV | models: %s\n', ...
        strjoin(gases, ', '), kFold, strjoin(modelNames, ' / '));

for g = gases
    rng(42);                                              % same folds for each gas
    mofTr   = unique(gasData.(g).trainMeta.MOF_ID);
    foldMOF = mod(randperm(numel(mofTr)), kFold) + 1;     % one fold number per MOF
    [~, loc] = ismember(gasData.(g).trainMeta.MOF_ID, mofTr);
    gasData.(g).fold = foldMOF(loc)';
    fprintf('%s: %d training MOFs -> ~%d MOFs per fold\n', g, numel(mofTr), round(numel(mofTr) / kFold));
end

%% 3.1 – 3.3 Building the models (for each gas)
% THEORY:
%  M1 MLR      : y = b0 + Σ b_j x_j. The fitlm baseline from Chapter 2.
%  M2 MLR+P    : y = b0 + Σ b_j x_j + Σ c_j (x_j · log10P). The pressure effect
%                is not the same for every MOF: at 65 bar pore VOLUME dominates,
%                at 5.8 bar surface area/chemistry. The interaction term lets the
%                slope of each variable change with pressure (it is still linear
%                regression: linear in the coefficients).
%  M3 Ridge    : min ||y – Xb||² + k·||b||²  -> under multicollinearity (VIF = 67
%                for CO2) it shrinks the coefficients and stabilises them.
%  M4 Lasso    : min (1/2n)||y – Xb||² + λ·||b||₁ -> sets some coefficients exactly
%                to 0, i.e. performs embedded variable selection.
%  M5 log target: fits M2 on log10(y) and back-transforms with 10^ŷ.
%                The target is right-skewed (CO2 skewness 2.8) and uptake must be
%                positive; the log model cannot produce negative predictions.
% M3–M5 use the same design matrix as M2 (main effects + interactions).
%
% Copilot: "For each gas build a main-effects design matrix and one with
% feature-by-log10P interactions, compute grouped 5-fold out-of-fold
% predictions for OLS, OLS with interactions, ridge and lasso over a lambda
% grid and OLS on log10 target, pick lambda with the lowest CV MSE, refit on
% all training data and predict the test set."

olsFit     = @(X, y) [ones(size(X, 1), 1), X] \ y;
linPredict = @(b, X) [ones(size(X, 1), 1), X] * b;          % b: (p+1) x L
ridgeFit   = @(X, y) ridge(y, X, ridgeGrid, 0);              % 0 -> coefficients on the original scale
lassoFit   = @(X, y) lassoCoef(X, y, lassoGrid);

for g = gases
    G    = gasData.(g);
    sel  = string(G.selectedFeatures);
    feat = sel(sel ~= "log10P");
    ytr  = G.trainData.(targetVar);   yte = G.testData.(targetVar);
    fold = G.fold;

    [XtrA, namesA] = designMatrix(G.trainData, sel, feat, false);   XteA = designMatrix(G.testData, sel, feat, false);
    [XtrE, namesE] = designMatrix(G.trainData, sel, feat, true);    XteE = designMatrix(G.testData, sel, feat, true);

    % ---- M1: MLR (fitlm, for interpretation) ----
    mdlMLR = fitlm(XtrA, ytr, 'VarNames', [cellstr(namesA), {targetVar}]);
    oof    = zeros(numel(ytr), 5);
    tst    = zeros(numel(yte), 5);
    nCoef  = zeros(1, 5);
    oof(:, 1) = oofPredict(XtrA, ytr, fold, olsFit, linPredict);
    tst(:, 1) = predict(mdlMLR, XteA);
    nCoef(1)  = numel(namesA);

    % ---- M2: MLR + pressure interaction ----
    oof(:, 2) = oofPredict(XtrE, ytr, fold, olsFit, linPredict);
    bM2       = olsFit(XtrE, ytr);
    tst(:, 2) = linPredict(bM2, XteE);
    nCoef(2)  = numel(namesE);

    % ---- M3: Ridge ----
    Yr        = oofPredict(XtrE, ytr, fold, ridgeFit, linPredict);
    rmseR     = sqrt(mean((Yr - ytr).^2, 1));
    [~, iR]   = min(rmseR);
    kBest     = ridgeGrid(iR);
    bRidge    = ridge(ytr, XtrE, kBest, 0);
    oof(:, 3) = Yr(:, iR);
    tst(:, 3) = linPredict(bRidge, XteE);
    nCoef(3)  = numel(namesE);

    % ---- M4: Lasso ----
    Yl        = oofPredict(XtrE, ytr, fold, lassoFit, linPredict);
    rmseL     = sqrt(mean((Yl - ytr).^2, 1));
    [~, iL]   = min(rmseL);
    lBest     = lassoGrid(iL);
    bLasso    = lassoCoef(XtrE, ytr, lBest);
    oof(:, 4) = Yl(:, iL);
    tst(:, 4) = linPredict(bLasso, XteE);
    nCoef(4)  = nnz(bLasso(2:end));

    % ---- M5: M2 design, log10 target ----
    oof(:, 5) = 10.^oofPredict(XtrE, log10(ytr), fold, olsFit, linPredict);
    bM5       = olsFit(XtrE, log10(ytr));
    tst(:, 5) = 10.^linPredict(bM5, XteE);
    nCoef(5)  = numel(namesE);

    gasData.(g).step3 = struct('oof', oof, 'test', tst, 'nCoef', nCoef, ...
        'namesA', namesA, 'namesE', namesE, 'mdlMLR', mdlMLR, 'bM2', bM2, 'bM5', bM5, ...
        'kBest', kBest, 'bRidge', bRidge, 'rmseRidgeCV', rmseR, ...
        'lBest', lBest, 'bLasso', bLasso, 'rmseLassoCV', rmseL);

    fprintf('\n=== 3.1–3.3 %s ===\n', g);
    fprintf('M1 MLR: %d inputs | adjusted R² (training) = %.3f\n', numel(namesA), mdlMLR.Rsquared.Adjusted);
    K = mdlMLR.Coefficients(2:end, :);
    K = sortrows(K, 'tStat', 'descend', 'ComparisonMethod', 'abs');
    fprintf('M1 – 8 coefficients with the largest |t| (z-scaled input -> mmol/g per 1 std):\n');
    disp(K(1:min(8, height(K)), {'Estimate', 'SE', 'tStat', 'pValue'}));
    fprintf('M3 Ridge: best k = %.3g | M4 Lasso: best λ = %.3g, non-zero coefficients %d / %d\n', ...
            kBest, lBest, nCoef(4), numel(namesE));
end

%% 3.4 Comparison table
% THEORY: Model SELECTION is based on CV RMSE (without looking at testData).
% The test columns are for reporting only. Because the two pressure levels put
% the target in very different ranges, the pooled R² is optimistic (knowing
% the pressure difference alone raises R²). Therefore R² is also given
% SEPARATELY AT EACH PRESSURE: that is the real answer to "can it tell the
% MOFs apart at the same pressure?". The number of negative predictions is a
% physical consistency check (uptake cannot be < 0).
%
% Copilot: "For every model compute CV and test RMSE, MAE and R², the test
% R² separately at each pressure level and the number of negative
% predictions; put them in a table, sort by CV RMSE and save it as CSV."

for g = gases
    G   = gasData.(g);
    A   = G.step3;
    ytr = G.trainData.(targetVar);   yte = G.testData.(targetVar);
    Pte = G.testMeta.P_bar;          pressures = unique(Pte)';

    S = table();
    for m = 1:numel(modelNames)
        cvM = metrics(ytr, A.oof(:, m));
        te  = metrics(yte, A.test(:, m));
        r2P = arrayfun(@(p) metrics(yte(Pte == p), A.test(Pte == p, m)) * [0; 0; 1], pressures);
        S = [S; table(modelNames(m), A.nCoef(m), cvM(1), cvM(2), cvM(3), te(1), te(2), te(3), ...
                      r2P(1), r2P(end), sum(A.test(:, m) < 0), ...
             'VariableNames', {'Model', 'NumCoef', 'CV_RMSE', 'CV_MAE', 'CV_R2', ...
                               'Test_RMSE', 'Test_MAE', 'Test_R2', ...
                               'Test_R2_lowP', 'Test_R2_highP', 'NegativePred'})]; %#ok<AGROW>
    end
    fprintf('\n(%s: low P = %g bar, high P = %g bar)', g, pressures(1), pressures(end));
    S = sortrows(S, 'CV_RMSE');
    gasData.(g).step3.results = S;
    gasData.(g).step3.best    = S.Model(1);
    writetable(S, mofPath("STEP3_results_" + g + ".csv"));

    fprintf('\n=== 3.4 %s – linear models (target: mmol/g, sorted by CV RMSE) ===\n', g);
    disp(S);
    fprintf('Linear baseline selected by CV: %s\n', S.Model(1));
end

%% 3.5 Figures
% THEORY:
%  (a) Parity plot: test actual vs predicted; an ideal model lies on y = x.
%      Colouring by pressure shows at which pressure the error grows.
%  (b) Residual analysis (selected model): a funnel (heteroscedasticity) or
%      curved (non-linear relationship) pattern in the residual vs predicted
%      plot shows where the linear model falls short -> the rationale for STEP 4.
%  (c) λ curves: variation of the CV RMSE with the penalty coefficient.
%  (d) Lasso coefficients: the terms that were not set to zero.
%
% Copilot: "For each gas draw parity plots of the test set for all models
% colored by pressure with a y = x line, a residual analysis panel for the
% model chosen by CV (residual vs predicted, histogram, QQ plot, boxchart by
% pressure), the CV RMSE versus lambda curves for ridge and lasso, and a
% horizontal bar chart of the non-zero lasso coefficients."

for g = gases
    G   = gasData.(g);
    A   = G.step3;
    yte = G.testData.(targetVar);
    Pte = categorical(G.testMeta.P_bar);
    Pts = string(G.testMeta.P_bar) + " bar";

    % (a) Parity
    fig = figure('Name', "STEP3_parity_" + g, 'Color', 'w', 'Position', [30 30 1300 800]);
    tl  = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact');
    lim = [0, max([yte; A.test(:)]) * 1.05];
    for m = 1:numel(modelNames)
        nexttile(tl);
        gscatter(yte, A.test(:, m), Pts, [], '.', 8);
        hold on; plot(lim, lim, 'k--', 'LineWidth', 1, 'HandleVisibility', 'off'); hold off
        xlim(lim); ylim([min(0, min(A.test(:, m))), lim(2)]);
        te = metrics(yte, A.test(:, m));
        title(sprintf('%s\nTest RMSE = %.3f, R² = %.3f', modelNames(m), te(1), te(3)));
        xlabel('Actual uptake (mmol/g)'); ylabel('Predicted (mmol/g)');
        legend('Location', 'northwest'); grid on; axis square
    end
    title(tl, sprintf('%s – linear models, testData parity plots', g));
    saveFigure(fig, "STEP3_parity_" + g + ".png", outFolder);

    % (b) Residual analysis – model selected by CV
    m     = find(modelNames == A.best);
    yh    = A.test(:, m);
    resid = yte - yh;
    fig = figure('Name', "STEP3_residual_" + g, 'Color', 'w', 'Position', [30 30 1200 800]);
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
    saveFigure(fig, "STEP3_residual_" + g + ".png", outFolder);

    % (c) λ curves
    fig = figure('Name', "STEP3_lambda_" + g, 'Color', 'w', 'Position', [30 30 1100 420]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
    nexttile(tl);
    semilogx(ridgeGrid, A.rmseRidgeCV, 'o-', 'MarkerSize', 4); xline(A.kBest, 'r--', 'selected k');
    xlabel('Ridge penalty coefficient k (–)'); ylabel('CV RMSE (mmol/g)'); title('M3 Ridge'); grid on
    nexttile(tl);
    semilogx(lassoGrid, A.rmseLassoCV, 'o-', 'MarkerSize', 4); xline(A.lBest, 'r--', 'selected λ');
    xlabel('Lasso λ (–)'); ylabel('CV RMSE (mmol/g)'); title('M4 Lasso'); grid on
    title(tl, sprintf('%s – selection of the penalty coefficient with per-MOF %d-fold CV', g, kFold));
    saveFigure(fig, "STEP3_lambda_" + g + ".png", outFolder);

    % (d) Lasso coefficients
    b  = A.bLasso(2:end);
    nz = find(b ~= 0);
    [~, s] = sort(abs(b(nz)), 'descend');
    nz = nz(s(1:min(25, numel(s))));
    fig = figure('Name', "STEP3_lasso_" + g, 'Color', 'w', 'Position', [30 30 850 700]);
    barh(flipud(b(nz)), 'FaceColor', [0.20 0.45 0.70], 'EdgeColor', 'none');
    yticks(1:numel(nz)); yticklabels(flipud(A.namesE(nz)'));
    set(gca, 'TickLabelInterpreter', 'none', 'Box', 'off', 'TickDir', 'out');
    xlabel('Lasso coefficient (mmol/g per 1 std)');
    title(sprintf('%s – non-zero Lasso coefficients (λ = %.2g, %d terms)', g, A.lBest, nnz(b)));
    grid on
    saveFigure(fig, "STEP3_lasso_coef_" + g + ".png", outFolder);
end

%% 3.6 Summary across gases and saving
% Copilot: "Print the CV-selected linear baseline of each gas with its test
% metrics, and save gasData to MOF_STEP3.mat."

summaryTab = table();
for g = gases
    S = gasData.(g).step3.results;
    summaryTab = [summaryTab; [table(g, 'VariableNames', {'Gas'}), S(1, :)]]; %#ok<AGROW>
end
fprintf('\n=== 3.6 Linear baseline selected by CV per gas ===\n');
disp(summaryTab);
writetable(summaryTab, mofPath("STEP3_summary.csv"));

activeGas        = "CH4";                         % change this for CO2
trainData        = gasData.(activeGas).trainData;
testData         = gasData.(activeGas).testData;
selectedFeatures = gasData.(activeGas).selectedFeatures;

save(mofPath('MOF_STEP3.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', ...
     'kFold', 'modelNames', 'ridgeGrid', 'lassoGrid', '-v7.3');
fprintf('MOF_STEP3.mat saved. Next step: STEP 4 (non-linear models).\n');

%% ======================================================================
% LOCAL FUNCTIONS
% ======================================================================
function [X, names] = designMatrix(T, sel, feat, interaction)
% Main-effects design matrix; if interaction = true, the product of each
% variable with log10P is also added.
    X     = T{:, cellstr(sel)};
    names = sel;
    if interaction
        X     = [X, T{:, cellstr(feat)} .* T.log10P];
        names = [names, feat + "_x_log10P"];
    end
end

function Yhat = oofPredict(X, y, fold, fitFn, predictFn)
% Out-of-fold predictions. predictFn may return predictions column by column
% for several λ values (n x L).
    Yhat = [];
    for k = unique(fold(:))'
        te = fold == k;
        mdl = fitFn(X(~te, :), y(~te));
        p   = predictFn(mdl, X(te, :));
        if isempty(Yhat), Yhat = nan(numel(y), size(p, 2)); end
        Yhat(te, :) = p;
    end
end

function b = lassoCoef(X, y, lambda)
% Converts the lasso output to the form [intercept; coefficients] (λ in ascending order).
    [B, FI] = lasso(X, y, 'Lambda', sort(lambda));
    b = [FI.Intercept; B];
end

function m = metrics(y, yhat)
% [RMSE, MAE, R²]
    e = y - yhat;
    m = [sqrt(mean(e.^2)), mean(abs(e)), 1 - sum(e.^2) / sum((y - mean(y)).^2)];
end

function saveFigure(fig, fileName, folder) %#ok<INUSD>
% Hides the axes toolbars and saves the figure as a 300 dpi .png.
    try
        theme(fig, 'light');          % white-background export even in the dark MATLAB theme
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
