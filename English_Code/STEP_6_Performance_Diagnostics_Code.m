%% MOF GAS ADSORPTION – STEP 6: PERFORMANCE DIAGNOSTICS (bestModel)
% Course      : Artificial Intelligence in Chemical Engineering
% Prerequisite: MOF_Projesi_STEP5.m has been run and MOF_STEP5.mat exists.
% Output      : Diagnostic figures of bestModel for each gas (Figures\STEP6_*.png),
%               residual statistics (STEP6_diagnosis_<gas>.csv), MOF_STEP6.mat
%
% CONTENTS
%   6.0 Load the data
%   6.1 Two-panel figure: parity (y = x) and predicted–residual (y = 0)
%   6.2 Residual histogram + normal curve, normal probability plot (normplot)
%   6.3 Mean residual (bias), standard deviation and heteroscedasticity test
%   6.4 Summary across gases and saving
%
% NOTE: No new model is trained in this step; the testData predictions of the
% bestModel selected by CV in STEP 5 are examined. testData is for reporting only.

%% 6.0 Load the data
% THEORY: The residuals (actual – predicted) of a good regression model (1) are
% centred around zero (no bias), (2) their spread does not change as the
% prediction grows (equal variance, homoscedasticity) and (3) are roughly normal.
% A violation of these three conditions shows in which region the model is weak.
%
% Copilot: "Load gasData and target from MOF_STEP5.mat if they are not in the
% workspace and, for each gas, take the test predictions of the CV-selected
% best model."
%
% EXPECTED OUTPUT: "MOF_STEP5.mat loaded." and the bestModel name per gas.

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
    if ~isfile(mofPath('MOF_STEP5.mat'))
        error('MOF_STEP5.mat not found. Run MOF_Projesi_STEP5.m first.');
    end
    load(mofPath('MOF_STEP5.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold');
    fprintf('MOF_STEP5.mat loaded.\n');
end
gases     = string(fieldnames(gasData))';
targetVar = char(target);
outFolder = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)

for g = gases
    A5 = gasData.(g).step5;
    fprintf('%s – bestModel: %s\n', g, A5.best);
end

%% 6.1 Parity and predicted–residual plots (two panels)
% THEORY: In the parity plot, the closer the points are to the y = x line, the
% better the prediction; points below the line show that the model under-predicts
% that MOF. In the predicted–residual plot the points are expected to form a band
% of the same width around y = 0 at every prediction level.
% A funnel shape is a sign of heteroscedasticity.
%
% Copilot: "For each gas, draw a two-panel figure: actual vs predicted with a
% y = x line, and predicted vs residual with a y = 0 line, colored by pressure."
%
% EXPECTED OUTPUT: Figures\STEP6_parity_residual_<gas>.png

for g = gases
    G     = gasData.(g);   A5 = G.step5;
    yte   = G.testData.(targetVar);
    yh    = A5.testAll(:, A5.names == A5.best);
    resid = yte - yh;
    Pts   = string(G.testMeta.P_bar) + " bar";

    fig = figure('Name', "STEP6_parity_residual_" + g, 'Color', 'w', 'Position', [30 30 1200 520]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
    nexttile(tl);
    lim = [min(0, min([yte; yh])), max([yte; yh]) * 1.05];
    gscatter(yte, yh, Pts, [], '.', 10);
    hold on; plot(lim, lim, 'k--', 'LineWidth', 1.2, 'DisplayName', 'y = x'); hold off
    xlim(lim); ylim(lim); axis square; grid on
    xlabel('Actual uptake (mmol/g)'); ylabel('Predicted (mmol/g)');
    title('Actual vs predicted (parity)'); legend('Location', 'northwest');
    nexttile(tl);
    gscatter(yh, resid, Pts, [], '.', 10);
    yline(0, 'k--', 'LineWidth', 1.2, 'HandleVisibility', 'off');
    grid on; xlabel('Predicted (mmol/g)'); ylabel('Residual = actual – predicted (mmol/g)');
    title('Predicted vs residual'); legend('Location', 'best');
    title(tl, sprintf('%s – bestModel: %s (testData)', g, A5.best), 'Interpreter', 'none');
    saveFigure(fig, "STEP6_parity_residual_" + g + ".png", outFolder);
end

%% 6.2 Residual histogram and normal probability plot
% THEORY: A normal curve with the same mean and standard deviation is drawn over
% the histogram. In normplot, if the points lie on the straight line the residuals
% are close to normal; departures at the ends mean "heavy tails" (large errors
% are more frequent than under a normal distribution). Tree models do not assume
% normality, but heavy tails show that the model clearly misses for some MOFs.
%
% Copilot: "Plot a histogram of the test residuals with a fitted normal curve
% and a normal probability plot (normplot) side by side for each gas."
%
% EXPECTED OUTPUT: Figures\STEP6_residual_distribution_<gas>.png

for g = gases
    G     = gasData.(g);   A5 = G.step5;
    yte   = G.testData.(targetVar);
    resid = yte - A5.testAll(:, A5.names == A5.best);

    fig = figure('Name', "STEP6_residual_distribution_" + g, 'Color', 'w', 'Position', [30 30 1200 480]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
    nexttile(tl);
    histogram(resid, 50, 'Normalization', 'pdf'); hold on
    xx = linspace(min(resid), max(resid), 300);
    plot(xx, normpdf(xx, mean(resid), std(resid)), 'LineWidth', 1.5);
    hold off; grid on
    xlabel('Residual (mmol/g)'); ylabel('Probability density (1/(mmol/g))');
    title(sprintf('Residual histogram (mean = %.3f, std = %.3f mmol/g)', mean(resid), std(resid)));
    legend({'residuals', 'normal curve'}, 'Location', 'northeast');
    nexttile(tl);
    normplot(resid); grid on
    xlabel('Residual (mmol/g)'); title('Normal probability plot (normplot)');
    title(tl, sprintf('%s – residual distribution: %s', g, A5.best), 'Interpreter', 'none');
    saveFigure(fig, "STEP6_residual_distribution_" + g + ".png", outFolder);
end

%% 6.3 Bias, standard deviation and heteroscedasticity
% THEORY:
%  Bias = mean residual. If positive, the model generally UNDER-predicts.
%  Std  = standard deviation of the residuals (the bias-free part of the RMSE).
%  Heteroscedasticity: Spearman correlation between |residual| and prediction
%  (if significant and positive, the error grows with the prediction) and a
%  Breusch–Pagan-like test: residual² regressed on the prediction, n·R² ~ χ²(1).
%  In addition, the residual std is given for each of the four prediction
%  quartiles and for each pressure separately.
%
% Copilot: "Compute mean residual, residual standard deviation, the Spearman
% correlation between absolute residual and prediction, a Breusch-Pagan style
% test of squared residuals on predictions, and the residual standard deviation
% per prediction quartile and per pressure; save them as a CSV."
%
% EXPECTED OUTPUT: One diagnostic table and two small tables per gas (std by
% quartile and by pressure); Figures\STEP6_diagnosis_<gas>.csv

summaryTab = table();
for g = gases
    G     = gasData.(g);   A5 = G.step5;
    yte   = G.testData.(targetVar);
    yh    = A5.testAll(:, A5.names == A5.best);
    resid = yte - yh;
    n     = numel(resid);
    P     = G.testMeta.P_bar;

    bias = mean(resid);   sd = std(resid);   rmse = sqrt(mean(resid.^2));
    seBias = sd / sqrt(n);
    [rhoS, pS] = corr(abs(resid), yh, 'Type', 'Spearman');
    mdlBP = fitlm(yh, resid.^2);                     % Breusch–Pagan-like
    BP    = n * mdlBP.Rsquared.Ordinary;
    pBP   = 1 - chi2cdf(BP, 1);

    bin = discretize(yh, unique(quantile(yh, 0:0.25:1)));
    quart = groupsummary(table(bin, yh, resid), 'bin', {'mean', 'std'}, {'yh', 'resid'});
    quart = renamevars(quart, {'bin', 'mean_yh', 'mean_resid', 'std_resid'}, ...
                       {'Quartile', 'MeanPred_mmolg', 'Bias_mmolg', 'StdResid_mmolg'});
    quart = quart(:, {'Quartile', 'GroupCount', 'MeanPred_mmolg', 'Bias_mmolg', 'StdResid_mmolg'});
    byP = groupsummary(table(P, yte, resid), 'P', {'mean', 'std'}, {'yte', 'resid'});
    byP = renamevars(byP, {'P', 'mean_yte', 'mean_resid', 'std_resid'}, ...
                     {'P_bar', 'MeanActual_mmolg', 'Bias_mmolg', 'StdResid_mmolg'});
    byP = byP(:, {'P_bar', 'GroupCount', 'MeanActual_mmolg', 'Bias_mmolg', 'StdResid_mmolg'});

    T = table(g, A5.best, n, bias, seBias, sd, rmse, skewness(resid), kurtosis(resid), ...
              rhoS, pS, BP, pBP, ...
        'VariableNames', {'Gas', 'bestModel', 'n_test', 'Bias_mmolg', 'Bias_SE', 'StdResid_mmolg', ...
                          'RMSE_mmolg', 'Skewness', 'Kurtosis', 'Spearman_absResid_pred', ...
                          'p_Spearman', 'BP_statistic', 'p_BP'});
    summaryTab = [summaryTab; T]; %#ok<AGROW>
    writetable(T,     mofPath("STEP6_diagnosis_" + g + ".csv"));
    writetable(quart, mofPath("STEP6_quartile_" + g + ".csv"));
    writetable(byP,   mofPath("STEP6_pressure_" + g + ".csv"));
    gasData.(g).step6 = struct('diagnosis', T, 'quartile', quart, 'pressure', byP);

    fprintf('\n=== 6.3 %s – %s ===\n', g, A5.best);
    fprintf('Bias = %.4f ± %.4f mmol/g (mean ± SE) | std = %.4f | RMSE = %.4f mmol/g\n', bias, seBias, sd, rmse);
    fprintf('Spearman(|residual|, prediction) = %.3f (p = %.2g) | BP = %.1f (p = %.2g)\n', rhoS, pS, BP, pBP);
    if pBP < 0.05 && rhoS > 0
        fprintf('-> Heteroscedasticity PRESENT: the error grows as the prediction grows.\n');
    elseif pBP < 0.05
        fprintf('-> Heteroscedasticity PRESENT (residual variance changes with the prediction).\n');
    else
        fprintf('-> No clear heteroscedasticity (at the 5%% level).\n');
    end
    disp(quart); disp(byP);
end

%% 6.4 Summary across gases and saving
% Copilot: "Print the diagnostic summary of both gases, save it as a CSV and
% save gasData to MOF_STEP6.mat."
%
% EXPECTED OUTPUT: A two-row summary table and "MOF_STEP6.mat saved."

disp(summaryTab);
writetable(summaryTab, mofPath("STEP6_summary.csv"));
save(mofPath('MOF_STEP6.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', 'kFold', '-v7.3');
fprintf('MOF_STEP6.mat saved. Next step: STEP 7 (SHAP and permutation importance).\n');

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
