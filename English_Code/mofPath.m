function p = mofPath(name)
% mofPath  Converts a short (flat) output file name into its full path in the organized folder structure.
%
%   p = mofPath("MOF_STEP3.mat")
%       -> ...\MOF_Project_Organized\STEP_03_Linear_Model\Data_mat\STEP_3.6_MOF_STEP3.mat
%   p = mofPath("STEP4_parity_CH4.png")
%       -> ...\STEP_04_Nonlinear_Models\Figures\STEP_4.3_parity_CH4.png
%   p = mofPath(fullfile("STEP4_inter", "CH4_N1.mat"))
%       -> ...\STEP_04_Nonlinear_Models\Data_mat\Intermediate_Results\STEP_4.1_CH4_N1.mat
%
% The scripts request files by short names; this function routes each name to the
% correct folder using the number of the sub-section that produces it (e.g. STEP_1.6_...).
% The target folder is created if it does not exist. The function lives in the
% project root folder (MOF_Project_Organized).

    root = string(fileparts(mfilename('fullpath')));      % project root
    name = string(name);
    [parentFolder, baseName, ext] = fileparts(name);
    fileName = baseName + ext;
    [~, parentName] = fileparts(parentFolder);

    % Step number -> folder name
    stepFolder = containers.Map( ...
        {'0','1','1B','2','3','4','5','6','7','8','9','10'}, ...
        {'STEP_00_Raw_Data','STEP_01_EDA','STEP_01B_Leakage_Free_Split','STEP_02_MI_Feature_Selection', ...
         'STEP_03_Linear_Model','STEP_04_Nonlinear_Models','STEP_05_Hyperparameter_Optimization', ...
         'STEP_06_Performance_Diagnostics','STEP_07_Explainability_SHAP','STEP_08_Regression_Learner', ...
         'STEP_09_Literature_Comparison','STEP_10_Learning_Curves'});

    % Rules: {regular expression, step, sub-section, prefix to strip}
    rules = {
        '^(geometric_properties|overall_process|RACs|methane|post_comb_vsa-CO2)\.csv$', '0', '', ''
        '^EDA_(DB_source_distribution|descriptive_stats)',                      '1',  '1.2',  ''
        '^EDA_missing_data',                                                    '1',  '1.3',  ''
        '^EDA_(X1_boxchart|target_boxchart)',                                   '1',  '1.4',  ''
        '^EDA_(X1_X4_histogram|target_histogram|gas_comparison|RAC_distribution)', '1', '1.5', ''
        '^EDA_(scatter_matrix|correlation_Pearson|Spearman_target|all_inputs)', '1',  '1.6',  ''
        '^EDA_(pressure_comparison|scatter_geometry)',                          '1',  '1.7',  ''
        '^RACs_selected\.mat$',                                                 '1',  '1.0b', ''
        '^MOF_data_merged\.mat$',                                               '1',  '1.0d', ''
        '^MOF_data_EDA\.mat$',                                                  '1',  '1.8',  ''
        '^STEP1B_split',                                                        '1B', '1B.4', 'STEP1B_'
        '^MOF_split\.mat$',                                                     '1B', '1B.5', ''
        '^STEP2_MI_ranking',                                                    '2',  '2.2',  'STEP2_'
        '^STEP2_MI_table',                                                      '2',  '2.3',  'STEP2_'
        '^STEP2_(selected_correlation|VIF)',                                    '2',  '2.4',  'STEP2_'
        '^STEP2_group',                                                         '2',  '2.5',  'STEP2_'
        '^MOF_STEP2\.mat$',                                                     '2',  '2.6',  ''
        '^STEP3_results',                                                       '3',  '3.4',  'STEP3_'
        '^STEP3_(parity|residual|lambda|lasso)',                                '3',  '3.5',  'STEP3_'
        '^STEP3_summary',                                                       '3',  '3.6',  'STEP3_'
        '^MOF_STEP3\.mat$',                                                     '3',  '3.6',  ''
        '^STEP4_(benchmark|results)',                                           '4',  '4.2',  'STEP4_'
        '^STEP4_(CV|parity|residual)',                                          '4',  '4.3',  'STEP4_'
        '^STEP4_summary',                                                       '4',  '4.4',  'STEP4_'
        '^MOF_STEP4\.mat$',                                                     '4',  '4.4',  ''
        '^STEP5_(benchmark|hyperparameters)',                                   '5',  '5.3',  'STEP5_'
        '^STEP5_(convergence|CV|parity)',                                       '5',  '5.4',  'STEP5_'
        '^STEP5_summary',                                                       '5',  '5.5',  'STEP5_'
        '^MOF_STEP5\.mat$',                                                     '5',  '5.5',  ''
        '^STEP6_parity_residual',                                               '6',  '6.1',  'STEP6_'
        '^STEP6_residual_distribution',                                         '6',  '6.2',  'STEP6_'
        '^STEP6_(diagnosis|quartile|pressure)',                                 '6',  '6.3',  'STEP6_'
        '^STEP6_summary',                                                       '6',  '6.4',  'STEP6_'
        '^MOF_STEP6\.mat$',                                                     '6',  '6.4',  ''
        '^STEP7_local',                                                         '7',  '7.1',  'STEP7_'
        '^STEP7_global',                                                        '7',  '7.2',  'STEP7_'
        '^STEP7_permutation',                                                   '7',  '7.3',  'STEP7_'
        '^STEP7_group',                                                         '7',  '7.4',  'STEP7_'
        '^MOF_STEP7\.mat$',                                                     '7',  '7.5',  ''
        '^STEP8_RL',                                                            '8',  '8.2K', 'STEP8_'
        '^STEP8_(benchmark|parity)',                                            '8',  '8.3',  'STEP8_'
        '^MOF_STEP8\.mat$',                                                     '8',  '8.4',  ''
        '^STEP9_literature',                                                    '9',  '9.3',  'STEP9_'
        '^STEP9_importance',                                                    '9',  '9.4',  'STEP9_'
        '^STEP9_R2',                                                            '9',  '9.5',  'STEP9_'
        '^MOF_STEP9\.mat$',                                                     '9',  '9.5',  ''
        '^STEP10_ANN',                                                          '10', '10.1', 'STEP10_'
        '^STEP10_(tree|LSBoost|RF)',                                            '10', '10.2', 'STEP10_'
        '^STEP10_learning',                                                     '10', '10.3', 'STEP10_'
        '^STEP10_overfitting',                                                  '10', '10.4', 'STEP10_'
        '^MOF_STEP10\.mat$',                                                    '10', '10.4', ''
        '^STEP10_L_epoch',                                                      '10', '10.5', 'STEP10_'
    };

    % Sub-folder by file type
    switch lower(ext)
        case ".png", kind = "Figures";
        case ".csv", kind = "Tables";
        case ".mat", kind = "Data_mat";
        otherwise,   kind = "Other";
    end

    if parentName == "STEP4_inter" || parentName == "STEP5_inter"
        % Intermediate results (one file per model): sections 4.1 and 5.1
        step = extractBetween(parentName, "STEP", "_inter");
        sub  = step + ".1";
        folder = fullfile(root, stepFolder(char(step)), "Data_mat", "Intermediate_Results");
        newName = "STEP_" + sub + "_" + fileName;
    else
        found = false;
        for k = 1:size(rules, 1)
            if ~isempty(regexp(fileName, rules{k,1}, 'once'))
                found = true; break
            end
        end
        if ~found
            warning('mofPath:unknown', ...
                'No rule for "%s"; writing to the Other folder of the project root.', fileName);
            folder = fullfile(root, "Other");
            newName = fileName;
        elseif rules{k,2} == "0"
            folder = fullfile(root, stepFolder('0'));        % raw data: name unchanged
            newName = fileName;
        else
            folder = fullfile(root, stepFolder(rules{k,2}), kind);
            rest   = fileName;
            prefix = string(rules{k,4});
            if strlength(prefix) > 0 && startsWith(rest, prefix)
                rest = extractAfter(rest, strlength(prefix));
            end
            newName = "STEP_" + string(rules{k,3}) + "_" + rest;
        end
    end

    if ~isfolder(folder), mkdir(folder); end
    p = string(fullfile(folder, newName));
end
