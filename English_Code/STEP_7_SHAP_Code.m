%% MOF GAS ADSORPTION – STEP 7: EXPLAINABILITY (SHAP AND A SAGE ALTERNATIVE)
% Course      : Artificial Intelligence in Chemical Engineering
% Prerequisite: MOF_Projesi_STEP6.m has been run and MOF_STEP6.mat exists
%               (MOF_STEP5.mat is also enough if it does not).
% Output      : For each gas local SHAP (single test sample), global SHAP importance
%               (20 test points), permutation importance (20 repeats, 95% CI),
%               variable group shares, figures (Figures\STEP7_*.png),
%               CSV tables and MOF_STEP7.mat
%
% CONTENTS
%   7.0 Load the data, turn bestModel into a prediction function
%   7.1 Local SHAP: single test sample
%   7.2 Global SHAP: mean |SHAP| over 20 test points
%   7.3 Permutation importance (SAGE alternative), 20 repeats, 95% confidence interval
%   7.4 Variable group shares and summary for the chemical engineering interpretation
%   7.5 Saving
%
% LEAKAGE NOTE: The model is not retrained in the explanation step. The SHAP
% background data is taken from trainData; the explained points and the
% permutation importance are on testData (reporting only).

%% 7.0 Load the data
% THEORY: SHAP (SHapley Additive exPlanations) uses the Shapley value from game
% theory: a prediction is decomposed additively as "mean prediction + the
% contribution of each variable". The contribution of a variable is the average
% change it causes in the prediction when added to all possible variable subsets.
% In MATLAB the shapley function does this; since a prediction function (function
% handle) can be given instead of a model, the same code applies to tree
% ensembles and to the ANN.
%
% Copilot: "Load gasData from MOF_STEP6.mat (or MOF_STEP5.mat), and for each
% gas wrap the best model in a prediction function handle that works for
% both MATLAB regression models and the trainnet network structure."
%
% EXPECTED OUTPUT: "... loaded." and the bestModel name per gas.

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
    if isfile(mofPath('MOF_STEP6.mat')),     source = mofPath('MOF_STEP6.mat');
    elseif isfile(mofPath('MOF_STEP5.mat')), source = mofPath('MOF_STEP5.mat');
    else, error('MOF_STEP6.mat / MOF_STEP5.mat not found. Run STEPS 5–6 first.');
    end
    load(source, 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold');
    fprintf('%s loaded.\n', source);
end
if ~exist('shapley', 'file'), error('shapley not found (Statistics and Machine Learning Toolbox, R2021a+).'); end
gases     = string(fieldnames(gasData))';
targetVar = char(target);
outFolder = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)

nBackground = 200;  % SHAP background data: 200 rows from trainData (for speed)
nPoints     = 20;   % number of test points explained for global SHAP
nRepeats    = 20;   % number of permutation importance repeats
nShow       = 15;   % number of most important variables shown in the figures

for g = gases
    A5 = gasData.(g).step5;
    if ~(isobject(A5.bestModel) || isstruct(A5.bestModel))
        error(['bestModel for %s is the linear baseline (%s); this step requires a model object. ' ...
               'Check the STEP 5 results.'], g, A5.best);
    end
    fprintf('%s – bestModel: %s\n', g, A5.best);
end

%% 7.1 Local SHAP – single test sample
% THEORY: A local explanation answers "why is this prediction so for this MOF?".
% A positive SHAP value pushes the prediction above the mean, a negative one pulls
% it down. Sum: prediction = E[f(X)] + Σ SHAP.
% Selected sample: the first of the 20 test points chosen with rng(42).
%
% Copilot: "For each gas, pick 20 test points with rng(42), explain the first
% one with shapley using 200 training rows as background, and plot its top
% Shapley values as a signed horizontal bar chart."
%
% EXPECTED OUTPUT: A "Local SHAP: MOF ..., P = ... bar, actual ..., predicted
% ..., E[f] ..." line per gas and Figures\STEP7_local_SHAP_<gas>.png

for g = gases
    G    = gasData.(g);   A5 = G.step5;
    sel  = cellstr(G.selectedFeatures);
    Xtr  = G.trainData{:, sel};
    Xte  = G.testData{:, sel};   yte = G.testData.(targetVar);
    f    = @(X) predictModel(A5.bestModel, X);

    rng(42);
    background = Xtr(randperm(size(Xtr, 1), min(nBackground, size(Xtr, 1))), :);
    points     = randperm(size(Xte, 1), min(nPoints, size(Xte, 1)));
    gasData.(g).step7.points     = points;
    gasData.(g).step7.background = background;

    i0  = points(1);
    ex  = shapley(f, background, 'QueryPoint', Xte(i0, :));
    sv  = shapValues(ex);
    Ef  = mean(f(background));
    yh0 = f(Xte(i0, :));
    [~, order] = sort(abs(sv), 'descend');
    top = order(1:min(nShow, numel(sv)));

    fig = figure('Name', "STEP7_local_" + g, 'Color', 'w', 'Position', [30 30 900 560]);
    b = barh(flipud(sv(top)), 'FaceColor', 'flat', 'EdgeColor', 'none');
    b.CData = repmat([0.20 0.45 0.70], numel(top), 1);
    b.CData(flipud(sv(top)) < 0, :) = repmat([0.80 0.30 0.25], sum(sv(top) < 0), 1);
    yticks(1:numel(top)); yticklabels(flipud(string(sel(top)')));
    set(gca, 'TickLabelInterpreter', 'none'); grid on
    xlabel('SHAP value (mmol/g): contribution to the prediction');
    title(sprintf('%s – local SHAP (%s)\nMOF %s, P = %g bar | actual %.3f, predicted %.3f, E[f] = %.3f mmol/g', ...
          g, A5.best, string(G.testMeta.MOF_ID(i0)), G.testMeta.P_bar(i0), yte(i0), yh0, Ef), ...
          'Interpreter', 'none');
    saveFigure(fig, "STEP7_local_SHAP_" + g + ".png", outFolder);

    fprintf('\n=== 7.1 %s – local SHAP ===\n', g);
    fprintf('MOF %s, P = %g bar | actual %.4f | predicted %.4f | E[f] %.4f | E[f]+ΣSHAP = %.4f mmol/g\n', ...
            string(G.testMeta.MOF_ID(i0)), G.testMeta.P_bar(i0), yte(i0), yh0, Ef, Ef + sum(sv));
    Tl = table(string(sel(top)'), sv(top), 'VariableNames', {'Variable', 'SHAP_mmolg'});
    disp(Tl);
    writetable(Tl, mofPath("STEP7_local_SHAP_" + g + ".csv"));
    gasData.(g).step7.local = struct('index', i0, 'shap', sv, 'Ef', Ef, 'pred', yh0);
end

%% 7.2 Global SHAP – mean |SHAP| over 20 test points
% THEORY: The mean of the absolute SHAP values over the points shows how much a
% variable affects the model OVERALL (global importance). The sign is lost; look
% at the local explanations for the direction.
%
% Copilot: "Compute Shapley values for the 20 selected test points and plot
% the mean absolute Shapley value of each feature as a sorted bar chart."
%
% EXPECTED OUTPUT: A progress line for each point, a table of the top 15 variables
% and Figures\STEP7_global_SHAP_<gas>.png

for g = gases
    G    = gasData.(g);   A5 = G.step5;   A7 = G.step7;
    sel  = cellstr(G.selectedFeatures);
    Xte  = G.testData{:, sel};
    f    = @(X) predictModel(A5.bestModel, X);

    S = zeros(numel(A7.points), numel(sel));
    tic;
    for j = 1:numel(A7.points)
        ex = shapley(f, A7.background, 'QueryPoint', Xte(A7.points(j), :));
        S(j, :) = shapValues(ex)';
        fprintf('   %s – SHAP point %d/%d (%.0f s)\n', g, j, numel(A7.points), toc);
    end
    meanAbs = mean(abs(S), 1)';
    Tg = sortrows(table(string(sel'), meanAbs, 100 * meanAbs / sum(meanAbs), ...
         'VariableNames', {'Variable', 'MeanAbsSHAP_mmolg', 'Share_pct'}), 'MeanAbsSHAP_mmolg', 'descend');
    writetable(Tg, mofPath("STEP7_global_SHAP_" + g + ".csv"));
    gasData.(g).step7.S = S;
    gasData.(g).step7.globalSHAP = Tg;

    k = min(nShow, height(Tg));
    fig = figure('Name', "STEP7_global_" + g, 'Color', 'w', 'Position', [30 30 900 560]);
    barh(flipud(Tg.MeanAbsSHAP_mmolg(1:k)), 'FaceColor', [0.20 0.45 0.70], 'EdgeColor', 'none');
    yticks(1:k); yticklabels(flipud(Tg.Variable(1:k)));
    set(gca, 'TickLabelInterpreter', 'none'); grid on
    xlabel('Mean |SHAP| (mmol/g)');
    title(sprintf('%s – global SHAP importance (%s, %d test points)', g, A5.best, numel(A7.points)), 'Interpreter', 'none');
    saveFigure(fig, "STEP7_global_SHAP_" + g + ".png", outFolder);

    fprintf('\n=== 7.2 %s – global SHAP (top %d) ===\n', g, k);
    disp(Tg(1:k, :));
end

%% 7.3 Permutation importance (SAGE alternative) – 20 repeats, 95% CI
% THEORY: The test values of one variable are shuffled randomly (permutation) and
% the increase in RMSE is observed. If the increase is large, the model relies on
% that variable. Like SAGE it measures the contribution to the overall model
% performance; unlike SHAP it explains the ERROR, not the prediction. The mean of
% the 20 repeats and a 95% confidence interval (CI) from the t distribution are given.
%
% Copilot: "For each feature, shuffle its test values 20 times, record the
% increase in test RMSE of the best model, and report the mean with a 95%
% t-based confidence interval as an error-bar chart."
%
% EXPECTED OUTPUT: ΔRMSE table of the top 15 variables and
% Figures\STEP7_permutation_<gas>.png

for g = gases
    G    = gasData.(g);   A5 = G.step5;
    sel  = cellstr(G.selectedFeatures);
    Xte  = G.testData{:, sel};   yte = G.testData.(targetVar);
    f    = @(X) predictModel(A5.bestModel, X);
    rmse0 = sqrt(mean((yte - f(Xte)).^2));

    rng(42);
    D = zeros(nRepeats, numel(sel));
    for j = 1:numel(sel)
        for r = 1:nRepeats
            Xp = Xte;
            Xp(:, j) = Xp(randperm(size(Xp, 1)), j);
            D(r, j) = sqrt(mean((yte - f(Xp)).^2)) - rmse0;
        end
    end
    avg = mean(D, 1)';   hw = tinv(0.975, nRepeats - 1) * std(D, 0, 1)' / sqrt(nRepeats);
    Tp = sortrows(table(string(sel'), avg, avg - hw, avg + hw, ...
         'VariableNames', {'Variable', 'dRMSE_mean', 'CI95_low', 'CI95_high'}), 'dRMSE_mean', 'descend');
    writetable(Tp, mofPath("STEP7_permutation_" + g + ".csv"));
    gasData.(g).step7.perm  = Tp;
    gasData.(g).step7.rmse0 = rmse0;

    k = min(nShow, height(Tp));
    fig = figure('Name', "STEP7_perm_" + g, 'Color', 'w', 'Position', [30 30 900 560]);
    v = flipud(Tp.dRMSE_mean(1:k));   e = flipud(Tp.dRMSE_mean(1:k) - Tp.CI95_low(1:k));
    barh(v, 'FaceColor', [0.35 0.60 0.45], 'EdgeColor', 'none'); hold on
    errorbar(v, 1:k, e, 'horizontal', 'k.', 'LineWidth', 1); hold off
    yticks(1:k); yticklabels(flipud(Tp.Variable(1:k)));
    set(gca, 'TickLabelInterpreter', 'none'); grid on
    xlabel('Increase in test RMSE (mmol/g), 95% CI');
    title(sprintf('%s – permutation importance (%s, %d repeats, base RMSE = %.3f mmol/g)', ...
          g, A5.best, nRepeats, rmse0), 'Interpreter', 'none');
    saveFigure(fig, "STEP7_permutation_" + g + ".png", outFolder);

    fprintf('\n=== 7.3 %s – permutation importance (base test RMSE = %.4f mmol/g) ===\n', g, rmse0);
    disp(Tp(1:k, :));
end

%% 7.4 Variable group shares and summary for the literature comparison
% THEORY: The variables are aggregated into physical groups: X1 geometry (pore
% diameters LCD/PLD, surface area, pore volume, void fraction, density),
% X4 pressure (log10P), RAC groups (metal, linker atom, linker, functional
% group). Group share = sum of the mean |SHAP| of the variables in the group /
% total. Caution when comparing with the literature: this data is a GCMC
% simulation at a single temperature (298 K); the T effect cannot be measured
% and pressure has only two levels. The comparison asks "are we in the same
% direction/order of magnitude?".
%
% Copilot: "Sum the mean absolute SHAP values and the permutation importances
% by physical feature group for each gas, print the shares in percent and
% save them as CSV."
%
% EXPECTED OUTPUT: A table of group shares per gas (SHAP % and permutation %)
% and the share of log10P in the total SHAP.

groupSummary = table();
for g = gases
    A7 = gasData.(g).step7;
    Tg = A7.globalSHAP;   Tp = A7.perm;
    grpS = string(arrayfun(@(d) char(variableGroup(d, X1)), Tg.Variable, 'UniformOutput', false));
    grpP = string(arrayfun(@(d) char(variableGroup(d, X1)), Tp.Variable, 'UniformOutput', false));
    groups = unique([grpS; grpP]);
    shareS = arrayfun(@(q) sum(Tg.MeanAbsSHAP_mmolg(grpS == q)), groups);
    shareP = arrayfun(@(q) sum(max(Tp.dRMSE_mean(grpP == q), 0)), groups);
    Tgr = table(repmat(g, numel(groups), 1), groups, 100 * shareS / sum(shareS), 100 * shareP / max(sum(shareP), eps), ...
          'VariableNames', {'Gas', 'Group', 'SHAP_share_pct', 'Permutation_share_pct'});
    Tgr = sortrows(Tgr, 'SHAP_share_pct', 'descend');
    groupSummary = [groupSummary; Tgr]; %#ok<AGROW>
    gasData.(g).step7.group = Tgr;
    fprintf('\n=== 7.4 %s – variable group shares ===\n', g);
    disp(Tgr);
    iP = Tg.Variable == "log10P";
    if any(iP)
        fprintf('log10P: global SHAP share %.1f%%, rank %d/%d\n', Tg.Share_pct(iP), find(iP), height(Tg));
    end
end
writetable(groupSummary, mofPath("STEP7_group_shares.csv"));

%% 7.5 Saving
% EXPECTED OUTPUT: "MOF_STEP7.mat saved."
save(mofPath('MOF_STEP7.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold', ...
     'nBackground', 'nPoints', 'nRepeats', '-v7.3');
fprintf('MOF_STEP7.mat saved. Next step: STEP 8 (Regression Learner App).\n');

%% ======================================================================
% LOCAL FUNCTIONS
% ======================================================================
function sv = shapValues(ex)
% Returns the SHAP values from a shapley object as a column vector in variable
% order (robust against version differences).
    T = ex.ShapleyValues;
    if istable(T)
        names = T.Properties.VariableNames;
        col = names{find(contains(names, 'Shapley'), 1)};
        sv = double(T.(col));
        sv = sv(:, 1);
    else
        sv = double(T(:));
    end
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

function grp = variableGroup(name, X1)
% Returns the physical group of a variable from its name (same rules as STEP 2).
    name = string(name);
    if ismember(name, string(X1)),         grp = "X1 geometry";
    elseif name == "log10P",               grp = "X4 pressure";
    elseif startsWith(name, "D_mc_"),      grp = "D_mc (metal difference)";
    elseif startsWith(name, "D_lc_"),      grp = "D_lc (linker difference)";
    elseif startsWith(name, "D_func_"),    grp = "D_func (func. group difference)";
    elseif startsWith(name, "f_lig_"),     grp = "f-lig (linker)";
    elseif startsWith(name, "func_"),      grp = "func (functional group)";
    elseif startsWith(name, "mc_"),        grp = "mc (metal)";
    elseif startsWith(name, "lc_"),        grp = "lc (linker atom)";
    elseif startsWith(name, "f_"),         grp = "f (whole structure)";
    else,                                  grp = "other";
    end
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
