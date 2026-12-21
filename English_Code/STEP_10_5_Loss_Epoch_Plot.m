%% MOF Project – STEP 10.5: Loss (L) – epoch plot (the blackboard sketch)
% Goal  : Draw the plot sketched on the blackboard in class using the real
%         training history of our own ANN: training (train) and validation
%         loss on the same axes, the best validation epoch as a vertical line,
%         and the overfitting region where the validation loss rises.
% Input : the epoch history tables saved by STEP 10.1 (NO RETRAINING)
%           Tables\STEP_10.1_ANN_training_history_<gas>_<model>.csv
%           Tables\STEP_10.1_ANN_validation_history_<gas>_<model>.csv
% Output: Figures\STEP_10.5_L_epoch_<gas>_<model>.png
%
% DATA SPLIT (no leakage):
%   All data  -> 80% trainData  +  20% testData   (STEP 1B, per MOF, rng(42))
%   trainData -> folds 1–4 = TRAINING (80%)  +  fold 5 = VALIDATION (20%)  (per MOF)
%   testData is NOT used AT ALL in this plot; it is only for the final performance.
%   STEP 10.1 log: "training 3840 rows | validation 960 rows | shared MOFs: 0"

%% 10.5.0 Settings and file check
% THEORY: The loss function L is the error the network minimises at every
% epoch. In our network L = mean squared error (MSE). STEP 10.1 saved the
% history as RMSE (mmol/g); we convert it back to MSE in (mmol/g)^2 with
% L = RMSE^2. So the y axis is exactly the "L" on the blackboard.
%
% Copilot: "Read the saved per-epoch training and validation RMSE CSV files
% of STEP 10.1 for a given gas and model, convert them to MSE loss, and
% check that both files exist before plotting."

clc; close all;
% --- Find the project root: mofPath.m (file path resolver) lives in the project root folder ---
if ~exist('mofPath', 'file')
    p = fileparts(mfilename('fullpath'));
    while ~isempty(p) && ~isfile(fullfile(p, 'mofPath.m'))
        q = fileparts(p); if strcmp(q, p), p = ''; break; end; p = q;
    end
    if isempty(p)
        error('mofPath.m not found. Select the project root folder as the Current Folder in MATLAB.');
    end
    addpath(p);
end

gases     = ["CH4", "CO2"];   % STEP 10.1 saved histories for these two gases
models    = ["N6", "T6"];     % N6: default ANN (64–32), T6: ANN tuned in STEP 5
modelName = containers.Map({'N6', 'T6'}, {'N6 ANN (default)', 'T6 ANN (tuned)'});
threshold = 1.10;   % if last validation loss / lowest validation loss > 1.10
                    % we call it "clear overfitting" (L in MSE)

%% 10.5.1 L–epoch plot (a separate figure for each gas and model)
% THEORY: The training loss (blue) is measured on the data the network uses
% to update its weights, so it keeps falling as the epochs increase. The
% validation loss (red) is measured on the fold-5 MOFs the network has never
% seen. At first both fall together (the network learns the general
% structure–adsorption relationship). If after the epoch with the lowest
% validation loss the training loss keeps falling while the validation loss
% starts to rise, the network is memorising the noise of the training MOFs:
% overfitting. Early stopping stops exactly at this point.
%
% Copilot: "Plot training and validation MSE loss versus epoch on the same
% axes like a textbook overfitting sketch, mark the minimum-validation
% epoch with a vertical dashed line, shade the region after it if the
% validation loss rises, and export as png with exportgraphics."
%
% EXPECTED OUTPUT: In the Command Window, for each gas/model
%   "<gas> <model>: best validation epoch = ... | L_val(min) = ... |
%    L_val(last) = ... | ratio = ..."
% and Figures\STEP_10.5_L_epoch_<gas>_<model>.png (4 files).

for g = gases
    for m = models
        fT = mofPath(sprintf('STEP10_ANN_training_history_%s_%s.csv', g, m));
        fV = mofPath(sprintf('STEP10_ANN_validation_history_%s_%s.csv', g, m));
        if ~isfile(fT) || ~isfile(fV)
            warning('No history file for %s %s, skipping. Run STEP 10.1 first.', g, m);
            continue
        end
        TT = readtable(fT);   VV = readtable(fV);

        % RMSE (mmol/g) -> L = MSE ((mmol/g)^2)
        % (column names: new English ones, or the old Turkish ones in earlier CSVs)
        epT = pickColumn(TT, {'Epoch', 'Epok'});
        LT  = pickColumn(TT, {'Train_RMSE', 'Egitim_RMSE'}).^2;
        epV = pickColumn(VV, {'Epoch', 'Epok'});
        LV  = pickColumn(VV, {'Valid_RMSE', 'Dogrulama_RMSE'}).^2;
        LV = LV(epV >= 1);  epV = epV(epV >= 1);   % epoch 0 = loss before training (random network)

        % Best validation epoch and overfitting ratio
        [LVmin, iMin] = min(LV);
        epBest  = epV(iMin);
        ratio   = LV(end) / LVmin;
        LTbest  = LT(epT == epBest);
        fprintf('%s %s: best validation epoch = %d | L_train(that epoch) = %.4f | L_val(min) = %.4f | L_train(last) = %.4f | L_val(last) = %.4f | ratio = %.3f (mmol/g)^2\n', ...
                g, m, epBest, LTbest, LVmin, LT(end), LV(end), ratio);

        % ---- Plot ----
        fig = figure('Color', 'w', 'Position', [100 100 820 520]);
        ax  = axes(fig); hold(ax, 'on');
        blue = [0.00 0.45 0.74];  red = [0.85 0.20 0.10];

        % Y-axis upper limit: so that the very large loss of the first epochs
        % does not squash the plot, we cut it at 4 times the lowest validation
        % loss. (In the first epochs the curves come down from above this limit.)
        yTop = 4 * LVmin;

        % Shade the overfitting region (only if it is clear)
        if ratio > threshold
            patch(ax, [epBest epV(end) epV(end) epBest], [0 0 yTop yTop], ...
                  [1 0.85 0.80], 'EdgeColor', 'none', 'FaceAlpha', 0.5, ...
                  'HandleVisibility', 'off');
            text(ax, (epBest + epV(end))/2, 0.93*yTop, 'overfitting region', ...
                 'HorizontalAlignment', 'center', 'Color', [0.6 0.1 0.05], 'FontWeight', 'bold');
        end

        pT = plot(ax, epT, LT, '-', 'LineWidth', 2.0, 'Color', blue);
        pV = plot(ax, epV, LV, '-', 'LineWidth', 2.0, 'Color', red);
        plot(ax, epBest, LVmin, 'ko', 'MarkerFaceColor', 'y', 'MarkerSize', 8, ...
             'HandleVisibility', 'off');
        xline(ax, epBest, '--k', sprintf('lowest validation loss: epoch %d', epBest), ...
              'LineWidth', 1.2, 'LabelVerticalAlignment', 'middle', ...
              'LabelOrientation', 'aligned', 'HandleVisibility', 'off');

        % Labels at the curve ends, as on the blackboard ("train", "val")
        text(ax, epT(end), LT(end), '  train', 'Color', blue, ...
             'FontWeight', 'bold', 'VerticalAlignment', 'top', 'HorizontalAlignment', 'right');
        text(ax, epV(end), LV(end), '  val', 'Color', red, ...
             'FontWeight', 'bold', 'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'right');

        xlim(ax, [0 epV(end)]);  ylim(ax, [0 yTop]);
        grid(ax, 'on');  box(ax, 'off');
        xlabel(ax, 'Epoch');
        ylabel(ax, 'Loss L = MSE  [(mmol/g)^2]');
        title(ax, sprintf('%s – %s: loss (L) – epoch curve', g, modelName(char(m))));
        subtitle(ax, sprintf(['Training: trainData folds 1–4 (%%80) | Validation: fold 5 MOFs (%%20) | ' ...
                 'testData not used | early stopping off']));
        legend(ax, [pT pV], {'Training loss (folds 1–4)', 'Validation loss (fold 5)'}, ...
               'Location', 'northeast');

        saveFigure(fig, mofPath(sprintf('STEP10_L_epoch_%s_%s.png', g, m)));
    end
end

%% 10.5.2 Interpretation (to be filled in after obtaining the output)
% Based on the saved STEP 10.1 history (N6 model, computed with RMSE^2):
%  - CO2 N6: the validation loss is lowest at epoch 18 (~0.223 (mmol/g)^2),
%    ~0.291 at epoch 200. Over the same range the training loss keeps falling
%    from ~0.156 to ~0.100. This is an exact example of the blackboard sketch:
%    after epoch 18 the network memorises the CO2 data. Physical
%    interpretation: CO2 uptake depends largely on chemistry (OMS, functional
%    group, metal) and the selected inputs carry this effect only partly; the
%    network starts memorising the MOF-specific differences it cannot explain
%    as noise.
%  - CH4 N6: best validation epoch 186, last/best ratio ~1.02. No clear
%    overfitting; the validation loss flattens after ~epoch 60. CH4 physical
%    adsorption depends more on pore geometry (ASA, PV, VF, LCD) and since
%    these inputs are in the model the network keeps generalising; the
%    remaining error (gap) comes from bias / missing information.
% These numbers should be confirmed against your own MATLAB output.

%% ======================================================================
% LOCAL FUNCTIONS
% ======================================================================
function v = pickColumn(T, candidates)
% Returns the first column of T whose name is in candidates.
    for k = 1:numel(candidates)
        if ismember(candidates{k}, T.Properties.VariableNames)
            v = T.(candidates{k});
            return
        end
    end
    error('None of the columns %s found in the table.', strjoin(candidates, ', '));
end

function saveFigure(fig, filePath)
% Saves the figure with a white background as a 300 dpi .png at the full path filePath.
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
    drawnow;
    exportgraphics(fig, filePath, 'Resolution', 300, 'BackgroundColor', 'white');
    fprintf('  saved: %s\n', filePath);
end
