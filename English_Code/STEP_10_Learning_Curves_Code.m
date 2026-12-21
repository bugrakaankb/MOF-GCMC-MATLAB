%% MOF Project – EXTRA STEP 10: Learning curves and overfitting analysis
% Goal  : (1) Plot the epoch–loss curves of the artificial neural network (ANN)
%             for the training and validation data together,
%         (2) plot the training / validation error versus the number of trees
%             for LSBoost and Random Forest,
%         (3) plot the learning curve versus training set size for LSBoost,
%         (4) summarise numerically from these curves whether there is overfitting.
% Input : MOF_STEP5.mat (gasData, annOpt, the best hyperparameters of STEP 5)
% Output: Figures\STEP10_*.png, Figures\STEP10_*.csv, MOF_STEP10.mat
%
% Sections:
%   10.0 Loading and common split (per MOF: folds 1–4 training, fold 5 validation)
%   10.1 ANN epoch–loss curves (default N6 and tuned T6)
%   10.2 LSBoost and RF: training / validation error versus number of trees
%   10.3 LSBoost: learning curve versus training set size
%   10.4 Summary table and saving
%
% LEAKAGE NOTE: testData is NOT used AT ALL in this step. The validation data is
% the 5th MOF fold of the training set (same as STEP 8). The MOFs in fold 5 are
% not in folds 1–4.

%% 10.0 Loading and common split
% THEORY: To see overfitting we need a validation set that the model has not seen
% but that is not the test set either. If the training error keeps decreasing while
% the validation error starts to rise, the model is memorising the training data.
% If the two pressure rows of the same MOF fall into different sets the validation
% error is optimistic; therefore the split is done with per-MOF folds.
%
% Copilot: "Load MOF_STEP5.mat, and for each gas split trainData into folds
% 1-4 for training and fold 5 for validation using the stored MOF-based fold
% vector; verify that no MOF appears in both sets."
%
% EXPECTED OUTPUT: A "training 3840 rows | validation 960 rows | shared MOFs: 0"
% line for each gas.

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
if ~isfile(mofPath('MOF_STEP5.mat'))
    error('MOF_STEP5.mat not found. Run MOF_Projesi_STEP5.m first.');
end
load(mofPath('MOF_STEP5.mat'), 'gasData', 'target', 'annOpt', 'rfTrees');
fprintf('MOF_STEP5.mat loaded.\n');
if ~exist('trainnet', 'file'), error('trainnet not found (Deep Learning Toolbox).'); end
if ~exist('fitrensemble', 'file'), error('fitrensemble not found (Statistics and ML Toolbox).'); end

gases     = string(fieldnames(gasData))';
targetVar = char(target);
outFolder = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)
validFold = 5;
maxEpoch  = 200;              % same upper limit as STEP 4/5
patience  = annOpt.Patience;  % 15: early stopping patience (only for marking)
summaryTab = table();

split = struct();
for g = gases
    G   = gasData.(g);
    sel = cellstr(G.selectedFeatures);
    dv  = G.fold == validFold;
    split.(g).Xt = G.trainData{~dv, sel};  split.(g).yt = G.trainData.(targetVar)(~dv);
    split.(g).Xv = G.trainData{dv, sel};   split.(g).yv = G.trainData.(targetVar)(dv);
    split.(g).mofT = string(G.trainMeta.MOF_ID(~dv));
    common = intersect(split.(g).mofT, string(G.trainMeta.MOF_ID(dv)));
    fprintf('%s: training %d rows | validation %d rows | shared MOFs: %d\n', ...
            g, numel(split.(g).yt), numel(split.(g).yv), numel(common));
    if ~isempty(common), error('Folds 1–4 and fold 5 share MOFs: leakage!'); end
end

%% 10.1 ANN epoch–loss curves
% THEORY: An epoch is one pass of the whole training data through the network.
% trainnet records the training loss after every mini-batch and the validation
% loss once per epoch. The loss is the mean squared error (MSE) on the z-scaled
% target; here it is converted to RMSE in mmol/g with sqrt(MSE)·σ_y. To see
% overfitting clearly, training runs for 200 epochs with early stopping OFF
% (ValidationPatience = Inf); the figure marks where the early stopping of
% STEP 4/5 (patience 15) would kick in and at which epoch the lowest validation
% error occurs. Two settings are compared: N6 (default: 64–32 neurons, learning
% rate 1e-3, L2 = 1e-4) and T6 (the setting found by Bayesian optimization in STEP 5).
%
% Copilot: "Train a trainnet regression network for 200 epochs without
% early stopping, with fold 5 as validation data validated once per epoch,
% return the TrainingInfo object, and plot per-epoch training and
% validation RMSE in mmol/g with the best-validation epoch marked."
%
% EXPECTED OUTPUT: For each gas and setting a "best validation epoch = ... |
% stop epoch with patience 15 = ... | training/validation RMSE (best) = ... |
% (last epoch) = ..." line and Figures\STEP10_ANN_epoch_<gas>.png.

for g = gases
    B  = split.(g);
    T6 = gasData.(g).step5.ANN.bestParams;
    configs = struct( ...
        'name',   {'N6 ANN (default)', 'T6 ANN (tuned)'}, ...
        'hidden', {annOpt.Hidden, [T6.Hidden1, T6.Hidden2]}, ...
        'lr',     {annOpt.LearnRate, T6.LearnRate}, ...
        'L2',     {annOpt.L2, T6.L2}, ...
        'target', {'raw', char(T6.Target)});

    fig = figure('Color', 'w', 'Position', [80 80 1250 480]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    for a = 1:numel(configs)
        s = configs(a);
        if strcmp(s.target, 'log'), ydT = log1p(max(B.yt, 0)); ydV = log1p(max(B.yv, 0));
        else, ydT = B.yt; ydV = B.yv; end
        yMu = mean(ydT);  ySd = std(ydT);                 % only from the training part
        zT = (ydT - yMu) / ySd;   zV = (ydV - yMu) / ySd;

        layers = featureInputLayer(size(B.Xt, 2), 'Normalization', 'none');
        for h = s.hidden
            layers = [layers; fullyConnectedLayer(h); reluLayer]; %#ok<AGROW>
        end
        layers = [layers; fullyConnectedLayer(1)];
        itersPerEpoch = floor(size(B.Xt, 1) / annOpt.MiniBatch);
        options = trainingOptions('adam', ...
            'MaxEpochs', maxEpoch, 'MiniBatchSize', annOpt.MiniBatch, ...
            'InitialLearnRate', s.lr, 'L2Regularization', s.L2, ...
            'Shuffle', 'every-epoch', ...
            'ValidationData', {B.Xv, zV}, ...
            'ValidationFrequency', itersPerEpoch, ...  % one validation per epoch
            'ValidationPatience', Inf, ...             % early stopping off
            'Verbose', false, 'Plots', 'none');
        rng(42);
        tic;
        [net, info] = trainnet(B.Xt, zT, layers, 'mse', options); %#ok<ASGLU>
        time = toc;

        % --- per-epoch RMSE (mmol/g) from the history tables ---
        TH = info.TrainingHistory;   VH = info.ValidationHistory;
        kT = TH.Properties.VariableNames{find(contains(TH.Properties.VariableNames, 'Loss'), 1)};
        kV = VH.Properties.VariableNames{find(contains(VH.Properties.VariableNames, 'Loss'), 1)};
        if ismember('Epoch', TH.Properties.VariableNames)
            epT = TH.Epoch;
        else
            epT = ceil(TH.Iteration / itersPerEpoch);
        end
        [eU, ~, ix] = unique(epT);
        lossT  = accumarray(ix, TH.(kT), [], @mean);      % mean over the mini-batches of the epoch
        VH = VH(~isnan(VH.(kV)), :);
        if ismember('Epoch', VH.Properties.VariableNames)
            epV = VH.Epoch;
        else
            epV = VH.Iteration / itersPerEpoch;
        end
        lossV = VH.(kV);
        rmseT = sqrt(lossT) * ySd;   rmseV = sqrt(lossV) * ySd;
        if strcmp(s.target, 'log')
            unit = 'log(1+y) units';
        else
            unit = 'mmol/g';
        end

        % best validation epoch and stop epoch with patience = 15
        [vMin, iMin] = min(rmseV);
        epBest = epV(iMin);
        bestSoFar = inf; count = 0; epStop = epV(end);
        for k = 1:numel(rmseV)
            if rmseV(k) < bestSoFar, bestSoFar = rmseV(k); count = 0;
            else, count = count + 1; end
            if count >= patience, epStop = epV(k); break; end
        end
        tBest = interp1(double(eU), rmseT, double(epBest), 'nearest', 'extrap');
        tLast = rmseT(end);  vLast = rmseV(end);

        fprintf('%s | %-20s | best validation epoch = %g | stop epoch with patience %d = %g | time %.1f s\n', ...
                g, s.name, epBest, patience, epStop, time);
        fprintf('     training/validation RMSE (%s): at best epoch %.4f / %.4f | at last epoch %.4f / %.4f\n', ...
                unit, tBest, vMin, tLast, vLast);

        writetable(table(double(eU), rmseT, 'VariableNames', {'Epoch', 'Train_RMSE'}), ...
            mofPath(sprintf('STEP10_ANN_training_history_%s_%s.csv', g, extractBefore(s.name, ' '))));
        writetable(table(double(epV), rmseV, 'VariableNames', {'Epoch', 'Valid_RMSE'}), ...
            mofPath(sprintf('STEP10_ANN_validation_history_%s_%s.csv', g, extractBefore(s.name, ' '))));

        summaryTab = [summaryTab; table(string(g), string(s.name), "epoch", epBest, epStop, maxEpoch, ...
                tBest, vMin, tLast, vLast, vLast / vMin, string(unit), ...
                'VariableNames', {'Gas', 'Model', 'Axis', 'Best', 'Patience15_Stop', 'Last', ...
                'Train_RMSE_Best', 'Valid_RMSE_Best', 'Train_RMSE_Last', ...
                'Valid_RMSE_Last', 'Valid_Last_Best_Ratio', 'Unit'})]; %#ok<AGROW>

        ax = nexttile(tl);
        plot(ax, eU, rmseT, '-', 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); hold(ax, 'on');
        plot(ax, epV, rmseV, '-', 'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]);
        xline(ax, epBest, '--k', sprintf('best validation: epoch %g', epBest), ...
              'LabelVerticalAlignment', 'top', 'LabelOrientation', 'horizontal');
        if epStop < maxEpoch
            xline(ax, epStop, ':', sprintf('stop with patience %d: epoch %g', patience, epStop), ...
                  'Color', [0.4 0.4 0.4], 'LabelVerticalAlignment', 'bottom', ...
                  'LabelOrientation', 'horizontal');
        end
        set(ax, 'YScale', 'log'); grid(ax, 'on');
        xlabel(ax, 'Epoch'); ylabel(ax, sprintf('RMSE (%s, log scale)', unit));
        title(ax, sprintf('%s – %s (%s neurons)', g, s.name, mat2str(s.hidden)));
        legend(ax, {'Training (folds 1–4)', 'Validation (fold 5 MOFs)'}, 'Location', 'northeast');
    end
    title(tl, sprintf('%s – ANN epoch–loss curves (early stopping off, %d epochs)', g, maxEpoch));
    saveFigure(fig, sprintf('STEP10_ANN_epoch_%s.png', g), outFolder);
end

%% 10.2 LSBoost and RF: training / validation error versus number of trees
% THEORY: In ensemble models the number of trees plays the role of the "epoch".
% LSBoost keeps reducing the training error with every new tree; if the validation
% error flattens or rises after some point, the extra trees have started to
% memorise. In MATLAB loss(mdl, X, y, 'Mode', 'cumulative') gives the error for
% every number of trees from a single training run. In RF (bagging) the trees are
% independent; adding trees lowers the variance but does not increase overfitting.
% For RF the out-of-bag (OOB) error is also plotted. For LSBoost the number of
% trees is extended up to ~3 times the value found in STEP 5 (at most 1500).
%
% Copilot: "Train LSBoost with the tuned hyperparameters on folds 1-4 with
% up to three times the tuned number of trees, and plot cumulative training
% and fold-5 validation RMSE versus number of trees; do the same for the
% tuned random forest and add its out-of-bag RMSE."
%
% EXPECTED OUTPUT: For each gas an "LSBoost: tuned N = ..., validation minimum
% N = ..., RMSE ..." line and Figures\STEP10_tree_curve_<gas>.png.

for g = gases
    B  = split.(g);
    T4 = gasData.(g).step5.LSBoost.bestParams;
    T3 = gasData.(g).step5.RF.bestParams;
    nTuned = double(T4.NumLearningCycles);
    nMax   = min(1500, 3 * nTuned);

    rng(42);
    mB = fitrensemble(B.Xt, B.yt, 'Method', 'LSBoost', 'NumLearningCycles', nMax, ...
            'LearnRate', T4.LearnRate, 'Learners', templateTree( ...
            'MaxNumSplits', T4.MaxNumSplits, 'MinLeafSize', T4.MinLeafSize));
    bT = sqrt(resubLoss(mB, 'Mode', 'cumulative'));
    bV = sqrt(loss(mB, B.Xv, B.yv, 'Mode', 'cumulative'));
    [bVmin, nBmin] = min(bV);

    rng(42);
    mR = fitrensemble(B.Xt, B.yt, 'Method', 'Bag', 'NumLearningCycles', rfTrees, ...
            'Learners', templateTree('MinLeafSize', T3.MinLeafSize, ...
            'NumVariablesToSample', T3.NumVariablesToSample));
    rT = sqrt(resubLoss(mR, 'Mode', 'cumulative'));
    rV = sqrt(loss(mR, B.Xv, B.yv, 'Mode', 'cumulative'));
    rO = sqrt(oobLoss(mR, 'Mode', 'cumulative'));

    fprintf('%s | LSBoost: tuned N = %d | validation minimum N = %d (RMSE %.4f) | N=%d: training %.4f / validation %.4f | N=%d: training %.4f / validation %.4f mmol/g\n', ...
            g, nTuned, nBmin, bVmin, nTuned, bT(nTuned), bV(nTuned), nMax, bT(end), bV(end));
    fprintf('%s | RF (%d trees): training %.4f / OOB %.4f / validation %.4f mmol/g\n', ...
            g, rfTrees, rT(end), rO(end), rV(end));

    writetable(table((1:nMax)', bT(:), bV(:), 'VariableNames', {'NumTrees', 'Train_RMSE', 'Valid_RMSE'}), ...
        mofPath(sprintf('STEP10_LSBoost_trees_%s.csv', g)));
    writetable(table((1:rfTrees)', rT(:), rO(:), rV(:), 'VariableNames', {'NumTrees', 'Train_RMSE', 'OOB_RMSE', 'Valid_RMSE'}), ...
        mofPath(sprintf('STEP10_RF_trees_%s.csv', g)));

    summaryTab = [summaryTab; table(string(g), "T4 LSBoost (tuned)", "trees", nBmin, nTuned, nMax, ...
            bT(nTuned), bV(nTuned), bT(end), bV(end), bV(end) / bVmin, "mmol/g", ...
            'VariableNames', summaryTab.Properties.VariableNames)]; %#ok<AGROW>
    summaryTab = [summaryTab; table(string(g), "T3 Random Forest (tuned)", "trees", NaN, rfTrees, rfTrees, ...
            rT(end), rV(end), rT(end), rV(end), 1, "mmol/g", ...
            'VariableNames', summaryTab.Properties.VariableNames)]; %#ok<AGROW>

    fig = figure('Color', 'w', 'Position', [80 80 1250 480]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    ax = nexttile(tl);
    plot(ax, 1:nMax, bT, 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); hold(ax, 'on');
    plot(ax, 1:nMax, bV, 'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]);
    xline(ax, nTuned, '--k', sprintf('STEP 5 setting: %d trees', nTuned), 'LabelOrientation', 'horizontal');
    xline(ax, nBmin, ':', sprintf('validation min.: %d', nBmin), 'Color', [0.4 0.4 0.4], ...
          'LabelVerticalAlignment', 'bottom', 'LabelOrientation', 'horizontal');
    set(ax, 'YScale', 'log'); grid(ax, 'on');
    xlabel(ax, 'Number of trees'); ylabel(ax, 'RMSE (mmol/g, log scale)');
    title(ax, sprintf('%s – T4 LSBoost (learning rate %.3g, MaxNumSplits %d)', g, T4.LearnRate, T4.MaxNumSplits));
    legend(ax, {'Training (folds 1–4)', 'Validation (fold 5)'}, 'Location', 'northeast');

    ax = nexttile(tl);
    plot(ax, 1:rfTrees, rT, 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); hold(ax, 'on');
    plot(ax, 1:rfTrees, rO, 'LineWidth', 1.6, 'Color', [0.47 0.67 0.19]);
    plot(ax, 1:rfTrees, rV, 'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]);
    grid(ax, 'on'); xlabel(ax, 'Number of trees'); ylabel(ax, 'RMSE (mmol/g)');
    title(ax, sprintf('%s – T3 Random Forest (MinLeafSize %d)', g, T3.MinLeafSize));
    legend(ax, {'Training (folds 1–4)', 'Out-of-bag (OOB)', 'Validation (fold 5)'}, 'Location', 'northeast');
    title(tl, sprintf('%s – training and validation error versus number of trees', g));
    saveFigure(fig, sprintf('STEP10_tree_curve_%s.png', g), outFolder);
end

%% 10.3 LSBoost: learning curve versus training set size
% THEORY: The model is trained with 10%, 20%, ..., 100% of the training MOFs and
% each time the same validation fold (fold 5) is predicted. If the gap between the
% training and validation errors is large and closes as the data grows, the model
% is variance (overfitting) limited: more data helps. If both curves meet at a high
% level, the model is limited by bias or by input information: more data helps
% little, new inputs are needed. Subsampling is done per MOF (the two pressure rows
% of a MOF are taken together).
%
% Copilot: "For fractions 0.1 to 1.0 of the training MOFs (sampled by MOF),
% train the tuned LSBoost and record training and fold-5 validation RMSE;
% plot both against the number of training MOFs."
%
% EXPECTED OUTPUT: A 10-row table for each gas and
% Figures\STEP10_learning_curve_<gas>.png.

fractions = 0.1:0.1:1.0;
for g = gases
    B  = split.(g);
    T4 = gasData.(g).step5.LSBoost.bestParams;
    mofU = unique(B.mofT);
    rng(42);
    order = mofU(randperm(numel(mofU)));
    LC = table('Size', [numel(fractions), 4], 'VariableTypes', repmat({'double'}, 1, 4), ...
               'VariableNames', {'Fraction', 'NumMOF', 'Train_RMSE', 'Valid_RMSE'});
    for i = 1:numel(fractions)
        nM  = max(10, round(fractions(i) * numel(order)));
        sel = ismember(B.mofT, order(1:nM));
        rng(42);
        m = fitrensemble(B.Xt(sel, :), B.yt(sel), 'Method', 'LSBoost', ...
                'NumLearningCycles', T4.NumLearningCycles, 'LearnRate', T4.LearnRate, ...
                'Learners', templateTree('MaxNumSplits', T4.MaxNumSplits, 'MinLeafSize', T4.MinLeafSize));
        LC{i, :} = [fractions(i), nM, sqrt(resubLoss(m)), sqrt(loss(m, B.Xv, B.yv))];
    end
    fprintf('\n%s – LSBoost learning curve (mmol/g):\n', g);
    disp(LC);
    writetable(LC, mofPath(sprintf('STEP10_learning_curve_%s.csv', g)));

    fig = figure('Color', 'w', 'Position', [80 80 720 480]);
    plot(LC.NumMOF, LC.Train_RMSE, '-o', 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); hold on;
    plot(LC.NumMOF, LC.Valid_RMSE, '-s', 'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]);
    grid on; xlabel('Number of MOFs in training'); ylabel('RMSE (mmol/g)');
    title(sprintf('%s – T4 LSBoost learning curve (by data size)', g));
    legend({'Training', 'Validation (fold 5)'}, 'Location', 'northeast');
    saveFigure(fig, sprintf('STEP10_learning_curve_%s.png', g), outFolder);
end

%% 10.4 Summary table and saving
% Copilot: "Write the overfitting summary table to CSV and save the results."
% EXPECTED OUTPUT: The summary table printed on screen, STEP10_overfitting_summary.csv
% and MOF_STEP10.mat.
disp(summaryTab);
writetable(summaryTab, mofPath('STEP10_overfitting_summary.csv'));
save(mofPath('MOF_STEP10.mat'), 'summaryTab', 'fractions');
fprintf('MOF_STEP10.mat saved.\n');

%% ======================================================================
% LOCAL FUNCTIONS
% ======================================================================
function saveFigure(fig, fileName, folder) %#ok<INUSD>
% Saves the figure in the light theme as a 300 dpi .png.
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
