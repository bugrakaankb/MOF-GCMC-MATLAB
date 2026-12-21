%% MOF GAS ADSORPTION – MATLAB REGRESSION PROJECT (COMBINED CODE)
% Course  : Artificial Intelligence in Chemical Engineering
% Status  : STEP 0 – STEP 2 completed (last update: 03.12.2026)
% Data    : ARC-MOF (Zenodo 10818822, v5) – GCMC simulation data, 298 K
%           CH4 : pure methane storage (5.8 and 65 bar)
%           CO2 : flue gas CO2/N2 mixture (CO2 partial pressure 0.015 and 0.15 bar)
%           H2 and SO2: skipped because the dataset has no suitable data (see STEP 0)
%
% CONTENTS
%   STEP 1  Part 1 : 1.0 data merging, 1.1 structure check, 1.2 descriptive statistics
%   STEP 1  Part 2 : 1.3 missing data, 1.4 outliers, 1.5 distributions, 1.6 correlation/VIF,
%                    1.7 pressure plots, 1.8 EDA summary
%   STEP 1B        : MOF-based 80%/20% split and training-only preprocessing
%   STEP 2         : Conditional Mutual Information, redundancy filter (|r| > 0.90),
%                    at most 20 variables, correlation and VIF
%   Local functions (at the end of the file)
%
% REQUIRED FILES (in the Desktop\BelgelerMATLABMOF_Projesi folder; the code
% changes to that folder by itself):
%   geometric_properties.csv, RACs.csv (or RACs_selected.mat),
%   methane.csv + post_comb_vsa-CO2.csv  OR  overall_process.csv
%
% INTERMEDIATE FILES (each step can load the .mat file of the previous one):
%   MOF_data_merged.mat -> MOF_data_EDA.mat -> MOF_split.mat -> MOF_STEP2.mat
%
% RUNNING: run everything at once with "Run" (F5), or run the sections in
% order with Ctrl+Enter (Run Section).


%% ======================================================================
% STEP 1 – PART 1: DATA MERGING + 1.1 + 1.2
% ======================================================================

%% STEP 1 – Exploratory Data Analysis (EDA) | Part 1: Data merging + 1.1 + 1.2
% Project : Regression-based prediction of CH4 and CO2 adsorption in MOFs
% Data    : ARC-MOF (Burner et al., 2023) – GCMC SIMULATION data, T = 298 K
%           CH4 : pure methane storage (5.8 and 65 bar)
%           CO2 : flue gas CO2/N2 mixture (CO2 partial pressure 0.015 and 0.15 bar)
% Note    : This file is written as a sectioned .m file. You can open it in MATLAB
%           and convert it to a Live Script via "Save As > MATLAB Live Code File (.mlx)".
% Version : Requires R2020b or later (VariableNamingRule, renamevars).
%           trainnet will later require R2023b or later.
%
% REQUIRED FILES (all must be in MATLAB's Current Folder):
%   1) geometric_properties.csv   -> X1 (pore/geometry)
%   2) RACs_selected.mat            -> X3 (chemistry). If missing, read automatically from RACs.csv.
%   3) methane.csv                -> CH4 target + pressure
%   4) post_comb_vsa-CO2.csv      -> CO2 target + pressure
%   If files 3-4 are missing, the targets are derived from overall_process.csv (1.0c).

%% 1.0 Parameters
% THEORY: All constants (file names, sample size, seed) are collected in one
% place. This follows the instructor's "reproducibility" principle:
% whoever runs the code with the same rng(42) selects the same MOFs.
%
% Copilot: "Create a parameter struct holding file names, list of gases,
% number of MOFs to sample and an output folder; set rng(42)."

% --- White figure theme (figures have a white background even in the dark MATLAB theme) ---
set(groot, 'defaultFigureColor', 'w');   % white background for new figures
try
    graphicsSettings = settings;         % R2025a+ : set the graphics theme to light for this session
    graphicsSettings.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
catch
end

clear; clc; close all;
rng(42);                                  % reproducibility (same seed as the course notes)

% --- Data folder: all CSVs are in this folder on the desktop. The code changes
%     to it, so no manual import / Current Folder setting is needed. Intermediate
%     .mat files and figure folders are also saved here.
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
    error('Data folder not found: %s', dataFolder);
end
cd(dataFolder);
fprintf('Working folder: %s\n', pwd);

par.geoFile = mofPath("geometric_properties.csv");
par.racFile = mofPath("RACs.csv");
par.racMat  = mofPath("RACs_selected.mat");
par.gasFile = struct('CH4', mofPath("methane.csv"), ...
                     'CO2', mofPath("post_comb_vsa-CO2.csv"));
par.gases   = ["CH4", "CO2"];             % H2 and SO2 were excluded in STEP 0 with justification
par.nMOF    = 3000;                       % number of MOFs SHARED by both gases
                                          % (3000 MOFs x 2 pressures = 6000 rows per gas;
                                          %  a reasonable size for GPR/SVR/SHAP)
par.outDir  = "EDA_output";               % all EDA figures and tables go here
% if ~isfolder(par.outDir), mkdir(par.outDir); end   % (folders are now created by mofPath)

% Helper function that reduces file names to a common key:
% geometry/RACs: "XXX.cif", gas files: "XXX_repeat"  ->  "XXX"
keyFn = @(s) regexprep(regexprep(string(s), "_repeat$", ""), "\.cif$", "");

fprintf('Parameters ready. Number of shared MOFs to sample: %d\n', par.nMOF);

%% 1.0a Read the geometry file (X1 – pore and geometry)
% THEORY: We take 7 descriptors computed with Zeo++. We do NOT take the
% absolute values tied to the unit cell (UC_volume, ASA [Å²], AVA [Å³]); they
% depend on the cell size and are not an intrinsic (intensive) property of the
% material. We only keep MOFs that are in ARC-MOF (target computed) and in the
% geometric diversity subset (bool_geo).
%
% Copilot: "Read only the columns filename, ARC-MOF, bool_geo, Density, gASA,
% vASA, Di, Df, POAVAg, POAVAf from geometric_properties.csv keeping original
% names, and keep rows where ARC-MOF and bool_geo are True."

if ~isfile(par.geoFile)
    error('%s not found. Put the file in the Current Folder.', par.geoFile);
end

X1 = ["Density", "gASA", "vASA", "Di", "Df", "POAVAg", "POAVAf"];
geoCols = ["filename", "ARC-MOF", "bool_geo", X1];

optsG = detectImportOptions(par.geoFile, 'VariableNamingRule', 'preserve');
missingCols = setdiff(geoCols, string(optsG.VariableNames));
if ~isempty(missingCols)
    error('Column(s) missing from the geometry file: %s', strjoin(missingCols, ', '));
end
optsG.SelectedVariableNames = cellstr(geoCols);
optsG = setvartype(optsG, {'filename', 'ARC-MOF', 'bool_geo'}, 'string');
G = readtable(par.geoFile, optsG);

G.MOF_ID = keyFn(G.filename);
G = G(G.("ARC-MOF") == "True" & G.bool_geo == "True", :);
G = removevars(G, {'filename', 'ARC-MOF', 'bool_geo'});
[~, ia] = unique(G.MOF_ID, 'stable');      % remove possible duplicate rows
G = G(ia, :);

fprintf('Geometry: %d MOFs (ARC-MOF and bool_geo = True)\n', height(G));

%% 1.0b Read the chemical descriptors (X3 – RACs)
% THEORY: RACs (Revised Autocorrelations) turn the chemistry of the metal
% centre (mc), linker (lc, f-lig) and functional groups (func) into numbers.
% 'D_' prefixed ones are difference RACs (e.g. metal–neighbour electronegativity difference).
% We take all 176 columns as CANDIDATES; Mutual Information will do the
% selection in STEP 2. The '-' characters in the column names cause problems in
% MATLAB model functions, so we replace them with '_'.
%
% Copilot: "Load RACs table from RACs_selected.mat, keep numeric descriptor
% columns except order_* columns, and rename them to valid MATLAB names."

if isfile(par.racMat)
    S = load(par.racMat, 'RACs');
    RACs = S.RACs;
    clear S
    fprintf('%s loaded.\n', par.racMat);
elseif isfile(par.racFile)
    % --- If there is no .mat: read RACs.csv in chunks, keep only the MOFs in G ---
    fprintf('%s not found; reading %s in chunks (may take a few minutes)...\n', ...
            par.racMat, par.racFile);
    ds = tabularTextDatastore(par.racFile, 'VariableNamingRule', 'preserve', ...
                              'TextType', 'string');
    ds.ReadSize = 20000;
    ds.SelectedVariableNames = ds.VariableNames(~startsWith(ds.VariableNames, "Var"));
    chunks = {};
    reset(ds);
    while hasdata(ds)
        P = read(ds);
        keep = ismember(keyFn(P.filename), G.MOF_ID);
        if any(keep), chunks{end+1} = P(keep, :); end %#ok<SAGROW>
    end
    RACs = vertcat(chunks{:});
    clear chunks P ds
    save(par.racMat, 'RACs', '-v7.3');      % fast loading next time
    fprintf('RACs read and saved as %s.\n', par.racMat);
else
    error('Neither %s nor %s was found.', par.racMat, par.racFile);
end

if ~ismember("filename", string(RACs.Properties.VariableNames))
    error('The RACs table has no "filename" column.');
end

RACs.MOF_ID = keyFn(RACs.filename);
names   = string(RACs.Properties.VariableNames);
isNum   = varfun(@isnumeric, RACs, 'OutputFormat', 'uniform');
% Descriptor = numeric AND NOT 'order_' (sampling order) or 'Var' (index)
racOriginal = names(isNum & ~startsWith(names, ["order_", "Var"]));
fprintf('Number of RAC descriptors: %d (expected: 176)\n', numel(racOriginal));

keepCols = [racOriginal, "MOF_ID"];
if ismember("DB_num", names), keepCols = [keepCols, "DB_num"]; end
R = RACs(:, cellstr(keepCols));
clear RACs

% Valid MATLAB names: 'mc-chi-0-all' -> 'mc_chi_0_all'
X3 = string(matlab.lang.makeValidName(strrep(racOriginal, "-", "_")));
R  = renamevars(R, cellstr(racOriginal), cellstr(X3));
racNames = table(racOriginal(:), X3(:), 'VariableNames', {'OriginalName', 'MATLABName'});

[~, ia] = unique(R.MOF_ID, 'stable');
R = R(ia, :);
fprintf('RACs: %d MOFs x %d descriptors\n', height(R), numel(X3));

%% 1.0c Read the gas files (target Y and pressure X4)
% THEORY: Each gas file has 2 rows per MOF (two pressure points).
% Target = 'mmol/g' (gas held by 1 g of MOF at that pressure). 'stdev' = GCMC
% simulation uncertainty; it is NOT AN INPUT, it is kept only to interpret the
% "lowest achievable error". Columns such as v/v, wt%, molc/uc, hoa, C_v, S(g1)
% are outputs of the same simulation and are NOT READ (risk of data leakage).
%
% Copilot: "For each gas file read filename, T/K, p/bar, mmol/g and the first
% stdev column, rename them to valid names and add a Gas label column."

gasTab = struct();
% If the gas files (methane.csv, post_comb_vsa-CO2.csv) are NOT in the folder,
% the targets are derived from overall_process.csv. In ARC-MOF:
%   working capacity = uptake(adsorption pressure) - uptake(desorption pressure)
% so the value at low pressure = uptake - working capacity.
%   CH4: methane-storage-psa  -> 65 bar (ads.) and 5.8 bar (des.)
%   CO2: post-combustion-vsa  -> CO2 partial pressure 0.15 bar and 0.015 bar
% This route has no GCMC uncertainty (stdev) -> Uptake_std = NaN (not an input).
par.opFile = mofPath("overall_process.csv");
par.process = struct( ...
    'CH4', struct('name', "methane-storage-psa", 'pHigh', 65,   'pLow', 5.8), ...
    'CO2', struct('name', "post-combustion-vsa", 'pHigh', 0.15, 'pLow', 0.015));
OP = [];                                   % overall_process.csv is read ONCE if needed

for g = par.gases
    f = par.gasFile.(g);
    if isfile(f)
        % --- (a) Raw gas file exists: original route ---
        opts = detectImportOptions(f, 'VariableNamingRule', 'preserve');
        required = ["filename", "T/K", "p/bar", "mmol/g", "stdev"];
        missingCols = setdiff(required, string(opts.VariableNames));
        if ~isempty(missingCols)
            error('Column(s) missing from %s: %s', f, strjoin(missingCols, ', '));
        end
        opts.SelectedVariableNames = cellstr(required);
        opts = setvartype(opts, 'filename', 'string');
        A = readtable(f, opts);
        A = renamevars(A, {'T/K', 'p/bar', 'mmol/g', 'stdev'}, ...
                          {'T_K', 'P_bar', 'Uptake_mmol_g', 'Uptake_std'});
    else
        % --- (b) No gas file: derive from overall_process.csv ---
        if isempty(OP)
            if ~isfile(par.opFile)
                error('Neither %s nor %s was found.', f, par.opFile);
            end
            fprintf('%s not found -> deriving targets from %s (may take 1-2 min)...\n', ...
                    f, par.opFile);
            optsO = detectImportOptions(par.opFile, 'VariableNamingRule', 'preserve');
            optsO.SelectedVariableNames = {'filename', 'process', ...
                                           'mmol/g_uptake', 'mmol/g_working_capacity'};
            optsO = setvartype(optsO, {'filename', 'process'}, 'string');
            optsO = setvartype(optsO, {'mmol/g_uptake', 'mmol/g_working_capacity'}, 'double');
            OP = readtable(par.opFile, optsO);
        end
        s = par.process.(g);
        B = OP(OP.process == s.name, :);
        high = B.("mmol/g_uptake");
        low  = high - B.("mmol/g_working_capacity");
        ok   = ~isnan(high) & ~isnan(low);           % MOFs that have both points
        B = B(ok, :); high = high(ok); low = low(ok);
        n = height(B);
        A = table([B.filename; B.filename], repmat(298, 2*n, 1), ...
                  [repmat(s.pLow, n, 1); repmat(s.pHigh, n, 1)], ...
                  [low; high], nan(2*n, 1), ...
                  'VariableNames', {'filename', 'T_K', 'P_bar', 'Uptake_mmol_g', 'Uptake_std'});
    end
    A.MOF_ID = keyFn(A.filename);
    A = removevars(A, 'filename');
    A.Gas = repmat(g, height(A), 1);
    gasTab.(g) = A;

    fprintf('%s: %d rows, %d MOFs | T values: %s K | P values: %s bar\n', ...
        g, height(A), numel(unique(A.MOF_ID)), ...
        strjoin(string(unique(A.T_K))', ', '), strjoin(string(unique(A.P_bar))', ', '));
end
clear OP B

%% 1.0d Common MOF set, sampling and merging
% THEORY: We use the SAME MOFs for both gases. This way the difference between
% the CH4 and CO2 models comes only from the physics of the gas.
% Common set = MOFs that have geometry + RACs AND exactly 2 pressure points
% in both gas files. par.nMOF of them are selected with rng(42).
% Note: This step is NOT the train/test split; no statistic is computed, so
% there is no leakage. The split is done per MOF in STEP 1B.
%
% Copilot: "Find MOF_IDs present in geometry, RACs and in both gas tables with
% exactly two rows, randomly sample 3000 of them and join everything into one
% long table with a Gas column."

common = intersect(G.MOF_ID, R.MOF_ID);
for g = par.gases
    counts = groupcounts(gasTab.(g), 'MOF_ID');
    twoPoints = counts.MOF_ID(counts.GroupCount == 2);
    common = intersect(common, twoPoints);
end
fprintf('Number of common MOFs (geometry + RAC + 2 points for both gases): %d\n', numel(common));

nPick = min(par.nMOF, numel(common));
rng(42);
selected = common(randperm(numel(common), nPick));

MOFtab = innerjoin(G, R, 'Keys', 'MOF_ID');
MOFtab = MOFtab(ismember(MOFtab.MOF_ID, selected), :);

parts = cell(1, numel(par.gases));
for k = 1:numel(par.gases)
    A = gasTab.(par.gases(k));
    A = A(ismember(A.MOF_ID, selected), :);
    parts{k} = innerjoin(A, MOFtab, 'Keys', 'MOF_ID');
end
data = vertcat(parts{:});
clear parts A MOFtab gasTab

% Types: Gas -> categorical, single -> double (fitlm etc. require double)
data.Gas = categorical(data.Gas);
if ismember("DB_num", string(data.Properties.VariableNames))
    data.DB_num = categorical(data.DB_num);
end
data = convertvars(data, @(v) isa(v, 'single'), 'double');

% X4: add the log10(P) term (adsorption grows roughly logarithmically with pressure)
data.log10P = log10(data.P_bar);

% Is T constant? If so it does NOT enter X4 (guideline rule)
X4 = ["P_bar", "log10P"];
for g = par.gases
    Tg = unique(data.T_K(data.Gas == g));
    if numel(Tg) > 1
        X4 = unique([X4, "T_K"], 'stable');
        fprintf('%s: T varies -> added to X4.\n', g);
    else
        fprintf('%s: T constant (%.0f K) -> will NOT be USED as an input.\n', g, Tg);
    end
end

target = "Uptake_mmol_g";

% Reorder columns: identity | X4 | X1 | X3 | target
idCols = intersect(["MOF_ID", "Gas", "DB_num", "T_K"], ...
                   string(data.Properties.VariableNames), 'stable');
data = data(:, cellstr(unique([idCols, X4, X1, X3, target, "Uptake_std"], 'stable')));

save(mofPath('MOF_data_merged.mat'), 'data', 'X1', 'X3', 'X4', 'target', 'par', 'racNames', '-v7.3');
fprintf('Merged data: %d rows x %d columns -> MOF_data_merged.mat\n', ...
        height(data), width(data));

%% 1.1 Import and structure check
% THEORY: Before modelling, check (i) size, (ii) data types and
% (iii) unit consistency. A column that should be numeric but is read as
% text makes the models fail silently.
%
% Copilot: "Show size, head and summary of the merged table; check that all
% predictor columns are numeric and report the unit of the target."

if ~exist('data', 'var'), error('Run section 1.0d first.'); end

fprintf('\n===== 1.1 STRUCTURE CHECK =====\n');
fprintf('Size: %d rows x %d columns\n', size(data, 1), size(data, 2));
fprintf('Number of inputs -> X1: %d | X3: %d | X4: %d | Total: %d\n', ...
        numel(X1), numel(X3), numel(X4), numel(X1) + numel(X3) + numel(X4));

% Rows per gas and pressure
disp(groupcounts(data, {'Gas', 'P_bar'}));
fprintf('Number of unique MOFs: %d\n', numel(unique(data.MOF_ID)));

% First rows (only X1, X4 and target for readability)
disp(head(data(:, cellstr(["MOF_ID", "Gas", X4, X1, target]))));

% Data type summary
types = varfun(@class, data, 'OutputFormat', 'cell');
disp(groupcounts(table(string(types(:)), 'VariableNames', {'Type'}), 'Type'));

% Are the input columns numeric? If not, convert to numbers and report
allX = [X1, X3, X4];
for v = allX
    if ~isnumeric(data.(v))
        warning('%s is not numeric (%s) -> converting with str2double.', v, class(data.(v)));
        data.(v) = str2double(string(data.(v)));
    end
end
fprintf('All %d input columns are numeric: OK\n', numel(allX));

% Unit check
fprintf(['Target unit: mmol/g (read from the same "mmol/g" column in both gas files).\n' ...
         'No unit conversion was NEEDED. (Reference: 1 mmol/g = 22.414 cm3(STP)/g)\n']);

summary(data(:, cellstr([X4, X1, target])));

%% 1.2 Descriptive statistics (separately for each gas)
% THEORY: The mean–median difference and skewness show the asymmetry of the
% distribution, kurtosis shows tail weight. For a normal distribution skewness
% = 0, kurtosis = 3. If the target is strongly right-skewed we will try a log
% transform in 1.5. Note: X1 and X3 are MOF properties, so each MOF repeats
% in two rows (two pressures); this does not change the statistics.
%
% Copilot: "For each gas compute mean, median, std, min, max, skewness,
% kurtosis and missing count for all numeric predictors and the target;
% display X1, X4 and target, and save the full table to CSV."

if ~exist('data', 'var'), error('Run section 1.0d first.'); end

fprintf('\n===== 1.2 DESCRIPTIVE STATISTICS =====\n');
for g = par.gases
    dg = data(data.Gas == g, :);
    statsFull = descriptiveStats(dg, [X4, X1, X3, target]);
    writetable(statsFull, mofPath("EDA_descriptive_stats_" + g + ".csv"), ...
               'WriteRowNames', true);
    fprintf('\n--- %s (X4, X1 and target; full table in the CSV) ---\n', g);
    disp(statsFull(cellstr([X4, X1, target]), :));
end

% Constant (never changing) RAC columns: they add no information to the model.
% Here we ONLY REPORT them; the decision to drop them is made in STEP 1B on the training set.
isConst = varfun(@(x) std(x, 'omitnan') == 0, data(:, cellstr(X3)), 'OutputFormat', 'uniform');
fprintf('\nNumber of constant RAC columns: %d / %d\n', sum(isConst), numel(X3));
if any(isConst), disp(X3(isConst)'); end

% Categorical variable: source database (DB_num). NOT AN INPUT; used to
% understand data origin (experimental/hypothetical source distribution).
if ismember("DB_num", string(data.Properties.VariableNames))
    mofDB = unique(data(:, {'MOF_ID', 'DB_num'}), 'rows');
    freq  = groupcounts(mofDB, 'DB_num');
    freq  = sortrows(freq, 'GroupCount', 'descend');
    disp(freq);
    fewSamples = freq.DB_num(freq.GroupCount < 30);
    if ~isempty(fewSamples)
        fprintf('Sources with fewer than 30 MOFs: %s\n', strjoin(string(fewSamples), ', '));
    end

    fig = figure('Name', 'EDA_DB_source');
    bar(categorical(string(freq.DB_num), string(freq.DB_num)), freq.GroupCount);
    xlabel('Source database (DB\_num)');
    ylabel('Number of MOFs (count)');
    title(sprintf('CH4 and CO2 common sample – source database distribution (n = %d MOFs)', ...
          height(mofDB)));
    grid on
    try, theme(fig, 'light'); catch, end   % white theme
    set(fig, 'Color', 'w');
    exportgraphics(fig, mofPath("EDA_DB_source_distribution.png"), 'Resolution', 300, 'BackgroundColor', 'white');
end

fprintf('\nPart 1 completed. Outputs: %s folder and MOF_data_merged.mat\n', par.outDir);

%% ======================================================================
% STEP 1 – PART 2: 1.3 – 1.8
% ======================================================================

%% STEP 1 – Exploratory Data Analysis (EDA) | Part 2: 1.3 – 1.8
% Prerequisite : Part 1 has been run and MOF_data_merged.mat exists.
% Scope        : Missing data, outliers, distributions, correlation/VIF, pressure
%                comparison and EDA summary. All figures are saved as .png
%                with the "EDA_" prefix.
% RULE         : In this part NO value is imputed/scaled/selected.
%                EDA only REPORTS. Imputation, scaling and column dropping
%                are done in STEP 1B, AFTER the split and ONLY with the training set.
%                (Single exception: physically IMPOSSIBLE values – these are
%                measurement/computation errors carrying no target information; they are deleted here.)

%% 1.3-0 Load the data
% Copilot: "If the table 'data' is not in the workspace, load it together with
% X1, X3, X4, target, par and racNames from MOF_data_merged.mat."

clc; close all;
if ~exist('data', 'var') || ~istable(data)
    if isfile(mofPath('MOF_data_merged.mat'))
        load(mofPath('MOF_data_merged.mat'), 'data', 'X1', 'X3', 'X4', 'target', 'par', 'racNames');
        fprintf('MOF_data_merged.mat loaded: %d rows x %d columns\n', height(data), width(data));
    else
        error('MOF_data_merged.mat not found. Run Part 1 first.');
    end
end
% if ~isfolder(par.outDir), mkdir(par.outDir); end   % (folders are now created by mofPath)
gases = par.gases;

% Axis labels (with units) – reused many times in the figures
label = containers.Map( ...
    cellstr([X1, "P_bar", "log10P", target]), ...
    {'Density (g/cm^3)', 'gASA – surface area (m^2/g)', 'vASA – volumetric surface area (m^2/cm^3)', ...
     'Di = LCD (Å)', 'Df = PLD (Å)', 'POAVAg = pore volume (cm^3/g)', 'POAVAf = void fraction (–)', ...
     'Pressure P (bar)', 'log_{10}(P / bar) (–)', 'Uptake (mmol/g)'});

%% 1.3 Missing data analysis
% THEORY: The number and percentage of missing values in each column is reported;
% the missingness pattern (random, or concentrated in certain rows/columns) is visualised.
% Strategy: columns with > 40% missing are candidates for removal; the others
% will be imputed in STEP 1B with the median computed ONLY from the training set.
% Rows with a missing target are deleted (a row without a target teaches nothing).
%
% Copilot: "Count missing values and their percentage for every predictor and
% the target in 'data', save the table as CSV, list columns with more than 40%
% missing, delete rows with missing target and plot the missingness pattern
% of ismissing(data) with imagesc."

if ~exist('data', 'var'), error('Table ''data'' not found.'); end

allCols        = [X4, X1, X3, target];
missingCount   = varfun(@(x) sum(ismissing(x)), data(:, cellstr(allCols)), 'OutputFormat', 'uniform');
missingPercent = 100 * missingCount / height(data);
missingTable = table(allCols(:), missingCount(:), missingPercent(:), ...
                     'VariableNames', {'Variable', 'MissingCount', 'MissingPercent'});
missingTable = sortrows(missingTable, 'MissingCount', 'descend');
writetable(missingTable, mofPath("EDA_missing_data_table.csv"));

fprintf('\n===== 1.3 MISSING DATA =====\n');
fprintf('Number of columns with missing values: %d / %d\n', sum(missingCount > 0), numel(allCols));
if any(missingCount > 0)
    disp(missingTable(missingTable.MissingCount > 0, :));
else
    disp('No missing values in any input or target column.');
end

highMissing = missingTable.Variable(missingTable.MissingPercent > 40);
if ~isempty(highMissing)
    fprintf('More than 40%% missing -> candidates for removal: %s\n', strjoin(highMissing, ', '));
else
    fprintf('No column exceeds the 40%% threshold -> no need to drop columns.\n');
end

targetMissing = ismissing(data.(target));
if any(targetMissing)
    fprintf('Deleting %d rows with a missing target.\n', sum(targetMissing));
    data(targetMissing, :) = [];
else
    fprintf('No rows with a missing target.\n');
end
fprintf(['Imputation strategy (STEP 1B, trainData only): numeric -> median.\n' ...
         'No categorical inputs (RACs are numeric), so no most-frequent imputation is needed.\n']);

% Missingness pattern plot
M = ismissing(data(:, cellstr(allCols)));
fig = figure('Name', 'EDA_missing_pattern', 'Position', [100 100 1100 450]);
imagesc(M);
colormap(gca, [1 1 1; 0.85 0.10 0.10]);           % white = present, red = missing
set(gca, 'CLim', [0 1]);
xlabel(sprintf('Variable index (1–%d: X4, then X1, then %d RACs, last column: target)', ...
       numel(X4), numel(X3)));
ylabel('Row (observation) number');
title('Missing data pattern – combined CH4 and CO2 data (red = missing)');
saveFigure(fig, "EDA_missing_data_pattern.png", par.outDir);

% EXPECTED OUTPUT: in table 1.2 of Part 1, X1, X4 and the target had 0 missing.
% This part shows whether the RACs have any missing values.

%% 1.4 Outliers and physical consistency
% THEORY: Two kinds of "extreme values" are distinguished:
%  (1) Physically IMPOSSIBLE values (negative density, VF > 1, PLD > LCD,
%      negative adsorption...) -> computation errors, DELETED.
%  (2) Statistically extreme but physically POSSIBLE values (e.g. a MOF with
%      very large pores) -> real materials, KEPT.
% Statistical extremes are counted with isoutlier (median ± 3 scaled MAD).
% Note: X1 and X3 are MOF properties; each MOF appears 4 times in the data
% (2 gases x 2 pressures), so X1 analyses are done at MOF level (each MOF once).
%
% Copilot: "Build a one-row-per-MOF table, check physical rules (density > 0,
% 0 <= void fraction <= 1, PLD <= LCD, non-negative surface area, pore volume
% and uptake), delete MOFs that violate them, count isoutlier (median/MAD)
% outliers and draw boxcharts of geometry and of the target grouped by gas
% and pressure."

if ~exist('data', 'var'), error('Table ''data'' not found.'); end
fprintf('\n===== 1.4 OUTLIERS AND PHYSICAL CONSISTENCY =====\n');

[~, ia] = unique(data.MOF_ID, 'stable');
mofTab  = data(ia, cellstr(["MOF_ID", X1, X3]));

% --- (1) Physical rules (geometry, MOF level) ---
ruleName = ["Density <= 0"; "gASA < 0"; "vASA < 0"; "Di (LCD) <= 0"; "Df (PLD) <= 0"; ...
            "Df > Di (PLD > LCD)"; "POAVAf < 0 or > 1"; "POAVAg < 0"];
violation = [mofTab.Density <= 0, mofTab.gASA < 0, mofTab.vASA < 0, mofTab.Di <= 0, ...
             mofTab.Df <= 0, mofTab.Df > mofTab.Di + 1e-6, ...
             mofTab.POAVAf < 0 | mofTab.POAVAf > 1, mofTab.POAVAg < 0];
physicsTable = table(ruleName, sum(violation, 1)', 'VariableNames', {'PhysicalRule', 'ViolatingMOFs'});
disp(physicsTable);
impossibleMOF = mofTab.MOF_ID(any(violation, 2));

% --- Physical rules for target and pressure (row level) ---
targetViolation = data.(target) < 0 | data.P_bar <= 0;
fprintf('Rows with negative uptake or P <= 0: %d\n', sum(targetViolation));
impossibleMOF = unique([impossibleMOF; data.MOF_ID(targetViolation)]);

% --- Consistency check: PV = VF / density must hold (by definition) ---
porous    = mofTab.POAVAg > 0;
deviation = abs(mofTab.POAVAg(porous) - mofTab.POAVAf(porous) ./ mofTab.Density(porous)) ...
            ./ mofTab.POAVAg(porous);
fprintf('Largest relative deviation between POAVAg and POAVAf/Density: %.2e\n', max(deviation));
fprintf(['  -> If the deviation is ~0, POAVAg, POAVAf and Density are DERIVED from each other\n' ...
         '     (redundant information; multicollinearity expected, see 1.6 VIF).\n']);

% --- Non-porous MOFs (physically POSSIBLE; kept and reported) ---
zeroPoreMOF = mofTab.MOF_ID(mofTab.gASA == 0 & mofTab.POAVAg == 0);
fprintf('MOFs with zero accessible surface area AND pore volume: %d (%.1f%%)\n', ...
        numel(zeroPoreMOF), 100 * numel(zeroPoreMOF) / height(mofTab));
for g = gases
    for p = unique(data.P_bar(data.Gas == g))'
        sel = data.Gas == g & data.P_bar == p & ismember(data.MOF_ID, zeroPoreMOF);
        fprintf('  %s, P = %g bar: uptake = 0 in %d / %d of these MOFs\n', ...
                g, p, sum(data.(target)(sel) == 0), sum(sel));
    end
end

% --- DELETE MOFs with impossible values (from both gases -> the common set is preserved) ---
if ~isempty(impossibleMOF)
    fprintf('Deleting %d MOFs containing physically impossible values.\n', numel(impossibleMOF));
    data(ismember(data.MOF_ID, impossibleMOF), :) = [];
    [~, ia] = unique(data.MOF_ID, 'stable');
    mofTab  = data(ia, cellstr(["MOF_ID", X1, X3]));
else
    fprintf('NO physically impossible values -> no MOFs deleted.\n');
end

% --- (2) Statistical extremes: isoutlier (median/MAD) ---
outlierX1 = varfun(@(x) sum(isoutlier(x, 'median')), mofTab(:, cellstr(X1)), 'OutputFormat', 'uniform');
outlierTable = table(X1(:), outlierX1(:), 100 * outlierX1(:) / height(mofTab), ...
                     'VariableNames', {'Variable', 'OutlierCount', 'OutlierPercent'});
fprintf('\nX1 – isoutlier counts at MOF level (median ± 3 MAD):\n');
disp(outlierTable);

fprintf('Target – isoutlier counts by gas and pressure:\n');
for g = gases
    for p = unique(data.P_bar(data.Gas == g))'
        y = data.(target)(data.Gas == g & data.P_bar == p);
        fprintf('  %s, P = %g bar: %d / %d (%.1f%%)\n', g, p, ...
                sum(isoutlier(y, 'median')), numel(y), 100 * mean(isoutlier(y, 'median')));
    end
end
fprintf(['Decision: physically possible extreme values are KEPT. They are real\n' ...
         '(e.g. very large-pore or very dense) MOFs; if deleted, the model could not\n' ...
         'learn to predict exactly the most interesting materials.\n']);

% --- Boxchart: X1 (MOF level) ---
fig = figure('Name', 'EDA_X1_boxchart', 'Position', [50 50 1300 600]);
tl  = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact');
for k = 1:numel(X1)
    nexttile(tl);
    boxchart(mofTab.(X1(k)));
    ylabel(label(char(X1(k))));
    set(gca, 'XTick', []);
    grid on
end
title(tl, sprintf('X1 geometry variables – CH4 and CO2 common MOF sample (n = %d MOFs)', height(mofTab)));
saveFigure(fig, "EDA_X1_boxchart.png", par.outDir);

% --- Boxchart: target by gas and pressure (each gas on its own scale) ---
fig = figure('Name', 'EDA_target_boxchart', 'Position', [50 50 1000 450]);
tl  = tiledlayout(fig, 1, numel(gases), 'TileSpacing', 'compact');
for g = gases
    nexttile(tl);
    dg = data(data.Gas == g, :);
    boxchart(categorical(dg.P_bar), dg.(target));
    xlabel('Pressure P (bar)');
    ylabel(label(char(target)));
    title(sprintf('%s – uptake', g));
    grid on
end
title(tl, 'Distribution of the target variable by pressure (298 K, GCMC)');
saveFigure(fig, "EDA_target_boxchart_gas_pressure.png", par.outDir);

%% 1.5 Distribution visualisation and target transformation
% THEORY: Histograms show the shape of the distribution (symmetric, right-skewed,
% multimodal). With a right-skewed target the model over-weights the few
% large values; a log transform makes the distribution symmetric. Because the
% target has zero values, we use ln(1 + y) (log1p) instead of log(y).
% Note: separate histograms for all 176 RACs are unreadable; for the RACs we plot
% the distribution of their skewness values and 6 representative RACs.
%
% Copilot: "Plot histograms of the geometry and pressure variables in one
% tiledlayout figure. For each gas plot histograms of the target for each
% pressure before and after log1p transformation and report skewness."

if ~exist('mofTab', 'var'), error('Run section 1.4 first.'); end
fprintf('\n===== 1.5 DISTRIBUTIONS =====\n');

% --- X1 (MOF level) and X4 histograms ---
fig = figure('Name', 'EDA_X1_X4_hist', 'Position', [50 50 1300 650]);
tl  = tiledlayout(fig, 'flow', 'TileSpacing', 'compact');
for v = X1
    nexttile(tl);
    histogram(mofTab.(v), 40);
    xlabel(label(char(v)));
    ylabel('Number of MOFs (count)');
    grid on
end
for v = ["P_bar", "log10P"]
    for g = gases
        nexttile(tl);
        histogram(categorical(data.(v)(data.Gas == g)));
        xlabel(label(char(v)));
        ylabel('Number of rows (count)');
        title(char(g));
    end
end
title(tl, 'Distribution of input variables (X1: MOF level, X4: per gas) – CH4 and CO2');
saveFigure(fig, "EDA_X1_X4_histogram.png", par.outDir);

% --- Target: raw and log1p, by gas and pressure ---
skewTable = table();
for g = gases
    dg = data(data.Gas == g, :);
    pressures = unique(dg.P_bar)';
    fig = figure('Name', "EDA_target_hist_" + g, 'Position', [50 50 1000 650]);
    tl  = tiledlayout(fig, 2, numel(pressures), 'TileSpacing', 'compact');
    for k = 1:numel(pressures)                             % top row: raw
        y = dg.(target)(dg.P_bar == pressures(k));
        nexttile(tl, k);
        histogram(y, 50);
        xlabel(label(char(target))); ylabel('Number of MOFs (count)');
        title(sprintf('%s, P = %g bar – raw (skewness = %.2f)', g, pressures(k), skewness(y)));
        grid on
        nexttile(tl, k + numel(pressures));                % bottom row: log1p
        histogram(log1p(y), 50);
        xlabel('ln(1 + uptake [mmol/g]) (–)'); ylabel('Number of MOFs (count)');
        title(sprintf('%s, P = %g bar – log1p (skewness = %.2f)', g, pressures(k), skewness(log1p(y))));
        grid on
        skewTable = [skewTable; table(g, pressures(k), skewness(y), skewness(log1p(y)), ...
            'VariableNames', {'Gas', 'P_bar', 'Skewness_raw', 'Skewness_log1p'})]; %#ok<AGROW>
    end
    title(tl, sprintf('%s – target before/after log transform', g));
    saveFigure(fig, "EDA_target_histogram_log_" + g + ".png", par.outDir);
end
disp(skewTable);
fprintf(['Interpretation rule: |skewness| < 0.5 roughly symmetric; 0.5–1 moderate; > 1 strongly skewed.\n' ...
         'The transformation decision will be made in STEP 3 (by looking at the MLR residuals).\n']);

% --- Comparison between gases (single axis: to show the difference in magnitude) ---
group = categorical(string(data.Gas) + " – " + string(data.P_bar) + " bar");
fig = figure('Name', 'EDA_gas_comparison', 'Position', [50 50 900 450]);
boxchart(group, data.(target));
xlabel('Gas – pressure');
ylabel(label(char(target)));
title('Comparison of CH4 and CO2 uptake (298 K)');
grid on
saveFigure(fig, "EDA_gas_comparison_boxchart.png", par.outDir);

% --- RACs: skewness distribution of the non-constant ones + 6 representative RACs ---
constRAC = X3(varfun(@(x) std(x, 'omitnan') == 0, mofTab(:, cellstr(X3)), 'OutputFormat', 'uniform'));
X3var    = setdiff(X3, constRAC, 'stable');             % for EDA: varying RACs
racSkew  = varfun(@(x) skewness(x(~isnan(x))), mofTab(:, cellstr(X3var)), 'OutputFormat', 'uniform');
fprintf('Number of non-constant RACs: %d | with |skewness| > 1: %d\n', numel(X3var), sum(abs(racSkew) > 1));

representative = intersect(["mc_chi_0_all", "mc_chi_1_all", "D_mc_chi_1_all", ...
                            "lc_alpha_0_all", "func_chi_0_all", "f_lig_chi_0"], X3var, 'stable');
fig = figure('Name', 'EDA_RAC_distribution', 'Position', [50 50 1300 600]);
tl  = tiledlayout(fig, 'flow', 'TileSpacing', 'compact');
nexttile(tl);
histogram(racSkew, 40);
xlabel('Skewness of the RAC column (–)'); ylabel('Number of RAC columns (count)');
title(sprintf('Skewness distribution of %d varying RACs', numel(X3var)));
grid on
for v = representative
    nexttile(tl);
    histogram(mofTab.(v), 40);
    xlabel(sprintf('%s (RAC, dimensionless)', strrep(v, '_', '\_')));
    ylabel('Number of MOFs (count)');
    grid on
end
title(tl, 'X3 chemical descriptors (RAC) – CH4 and CO2 common MOF sample');
saveFigure(fig, "EDA_RAC_distribution.png", par.outDir);

%% 1.6 Pairwise relationships, correlation and VIF
% THEORY: Pearson correlation measures the LINEAR relationship, Spearman
% correlation the rank-based (MONOTONIC) relationship. If Spearman is clearly
% larger than Pearson, the relationship is non-linear but monotonic -> a sign
% that non-linear models (trees, GPR, neural networks) are needed. VIF
% (variance inflation factor) shows how much an input is explained by the
% others; VIF > 10 is strong multicollinearity and makes MLR coefficients
% unstable.
% IMPORTANT: The correlations here are for EXPLORATION only. Variable selection
% is done in STEP 2 using ONLY trainData.
%
% Copilot: "For each gas draw a gplotmatrix of geometry variables and the
% target grouped by pressure, plot lower-triangle Pearson and Spearman
% correlation heatmaps side by side with values in the cells, show the
% absolute correlation matrix of all varying predictors, plot the 15
% predictors with the largest |Spearman| correlation to the target, and
% compute VIF for the geometry variables."

if ~exist('X3var', 'var'), error('Run section 1.5 first.'); end
fprintf('\n===== 1.6 CORRELATION AND VIF =====\n');

% --- P_bar and log10P: perfectly linked with 2 levels ---
for g = gases
    dg = data(data.Gas == g, :);
    fprintf('%s: corr(P_bar, log10P) = %.4f\n', g, corr(dg.P_bar, dg.log10P));
end
fprintf(['  -> With only 2 pressure levels, log10P is a linear function of P;\n' ...
         '     both carry the SAME information. Only log10P is used in the correlation/VIF analysis.\n']);

short = [X1, "log10P", target];                 % small readable set
shortName = [X1, "log10P", "Uptake"];

for g = gases
    dg = data(data.Gas == g, :);

    % (a) Scatter matrix – coloured by pressure
    fig = figure('Name', "EDA_scatter_matrix_" + g, 'Position', [30 30 1200 1000]);
    Xs  = dg{:, cellstr([X1, target])};
    grp = categorical(dg.P_bar);
    [H, ~, BigAx] = gplotmatrix(Xs, [], grp, [], '.', 4, [], 'grpbars', ...
                                cellstr(strrep([X1, "Uptake (mmol/g)"], '_', '\_')));
    legend(squeeze(H(1, 2, :)), strcat(categories(grp), " bar"), 'Location', 'eastoutside');
    title(BigAx, sprintf('%s – X1 and uptake, coloured by pressure', g));
    saveFigure(fig, "EDA_scatter_matrix_" + g + ".png", par.outDir);

    % (b) Pearson and Spearman – side by side, lower triangle
    A  = dg{:, cellstr(short)};
    Cp = corr(A, 'Type', 'Pearson',  'Rows', 'pairwise');
    Cs = corr(A, 'Type', 'Spearman', 'Rows', 'pairwise');
    fig = figure('Name', "EDA_correlation_" + g, 'Position', [30 30 1400 620]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
    plotCorrelation(nexttile(tl), Cp, shortName, sprintf('%s – Pearson (linear)', g));
    plotCorrelation(nexttile(tl), Cs, shortName, sprintf('%s – Spearman (monotonic)', g));
    saveFigure(fig, "EDA_correlation_Pearson_Spearman_" + g + ".png", par.outDir);

    diffSP = Cs(end, 1:end-1) - Cp(end, 1:end-1);
    fprintf('%s: 3 inputs with the largest |Spearman| – |Pearson| difference with the target:\n', g);
    [~, o] = sort(abs(Cs(end, 1:end-1)) - abs(Cp(end, 1:end-1)), 'descend');
    for k = o(1:3)
        fprintf('   %-8s Pearson = %+.2f | Spearman = %+.2f | difference = %+.2f\n', ...
                shortName(k), Cp(end, k), Cs(end, k), diffSP(k));
    end

    % (c) 15 inputs with the strongest monotonic relation to the target (all varying inputs)
    candidates = [X1, X3var, "log10P"];
    rs = corr(dg{:, cellstr(candidates)}, dg.(target), 'Type', 'Spearman', 'Rows', 'pairwise');
    [~, o] = sort(abs(rs), 'descend');
    top15 = o(1:min(15, numel(o)));
    fig = figure('Name', "EDA_spearman_top15_" + g, 'Position', [30 30 800 600]);
    barh(rs(flip(top15)));
    set(gca, 'YTick', 1:numel(top15), 'YTickLabel', candidates(flip(top15)), 'TickLabelInterpreter', 'none');
    xlabel('Spearman correlation with the target \rho (–)');
    title(sprintf('%s – 15 inputs most strongly related to the target (exploration only)', g));
    grid on
    saveFigure(fig, "EDA_Spearman_target_top15_" + g + ".png", par.outDir);
end

% (d) |Pearson| correlation between all varying inputs (MOF level)
Call  = corr(mofTab{:, cellstr([X1, X3var])}, 'Rows', 'pairwise');
upperTri = triu(true(size(Call)), 1);
fprintf('\nAll input pairs (%d inputs): number of pairs with |r| > 0.95 = %d / %d\n', ...
        size(Call, 1), sum(abs(Call(upperTri)) > 0.95), sum(upperTri(:)));
fig = figure('Name', 'EDA_all_correlation', 'Position', [30 30 800 700]);
imagesc(abs(Call)); colormap(gca, parula); colorbar; set(gca, 'CLim', [0 1]);
axis square
xlabel(sprintf('Input index (1–%d: X1, then: RAC)', numel(X1)));
ylabel(sprintf('Input index (1–%d: X1, then: RAC)', numel(X1)));
title('|Pearson r| between all inputs – CH4 and CO2 common MOF sample');
saveFigure(fig, "EDA_all_inputs_correlation.png", par.outDir);

% (e) VIF – X1 (MOF level). log10P is independent of X1 by design
%     (every MOF appears at both pressures) -> VIF(log10P) = 1 is expected.
Xv = rmmissing(mofTab{:, cellstr(X1)});
R  = corrcoef(Xv);
if rcond(R) < 1e-12
    warning('The correlation matrix is nearly singular; VIF values may be very large.');
end
VIF = diag(inv(R));
vifTable = sortrows(table(X1(:), VIF, 'VariableNames', {'Variable', 'VIF'}), 'VIF', 'descend');
disp(vifTable);
fprintf('X1 variables with VIF > 10: %s\n', strjoin(vifTable.Variable(vifTable.VIF > 10), ', '));

%% 1.7 MOF-specific visualisations
% THEORY: An adsorption isotherm is the change of uptake with pressure at
% constant temperature. In this data each MOF has only 2 pressure points, so
% the lines are not true isotherms but the "slope between two points". Still,
% they show which MOF is more pressure-sensitive (pore-filling behaviour).
% The log10(P) axis puts pressures of different orders of magnitude side by side.
% Temperature is constant (298 K), so isotherms at different temperatures are NOT PLOTTED.
%
% Copilot: "Pick 6 porous MOFs spanning the range of gASA, plot uptake versus
% pressure for each gas on linear and log10 pressure axes, and draw scatter
% plots of uptake versus gASA, POAVAg, Di and Df colored by pressure."

if ~exist('mofTab', 'var'), error('Run section 1.4 first.'); end
fprintf('\n===== 1.7 MOF-SPECIFIC PLOTS =====\n');
fprintf('Temperature is constant (298 K) -> no comparison across temperatures is possible.\n');

% 6 representative MOFs: among porous ones, spread over the 5%–95% range of gASA
porousTab = sortrows(mofTab(mofTab.gASA > 0, cellstr(["MOF_ID", "gASA"])), 'gASA');
idx       = round(linspace(0.05, 0.95, 6) * height(porousTab));
selMOF    = porousTab(idx, :);
selMOF.Label = "MOF " + (1:6)' + " (gASA = " + round(selMOF.gASA) + " m^2/g)";
disp(selMOF);

fig = figure('Name', 'EDA_pressure', 'Position', [30 30 1200 800]);
tl  = tiledlayout(fig, numel(gases), 2, 'TileSpacing', 'compact');
for g = gases
    for scale = ["linear", "log"]
        ax = nexttile(tl); hold(ax, 'on');
        for k = 1:height(selMOF)
            s = data(data.Gas == g & data.MOF_ID == selMOF.MOF_ID(k), :);
            s = sortrows(s, 'P_bar');
            plot(ax, s.P_bar, s.(target), '-o', 'LineWidth', 1.5, 'DisplayName', selMOF.Label(k));
        end
        set(ax, 'XScale', scale);
        if scale == "linear"
            xlabel(ax, 'Pressure P (bar)');
        else
            xlabel(ax, 'Pressure P (bar, log scale)');
        end
        ylabel(ax, label(char(target)));
        title(ax, sprintf('%s – %s pressure axis', g, scale));
        grid(ax, 'on');
        if g == gases(1) && scale == "linear"
            legend(ax, 'Location', 'northwest', 'FontSize', 7);
        end
    end
end
title(tl, 'Effect of pressure for 6 representative MOFs (2 points, 298 K)');
saveFigure(fig, "EDA_pressure_comparison.png", par.outDir);

% Uptake – geometry scatter plots (row: gas, colour: pressure)
geoSel = ["gASA", "POAVAg", "Di", "Df"];
fig = figure('Name', 'EDA_scatter_geometry', 'Position', [30 30 1400 700]);
tl  = tiledlayout(fig, numel(gases), numel(geoSel), 'TileSpacing', 'compact');
for g = gases
    dg = data(data.Gas == g, :);
    pressures = unique(dg.P_bar)';
    for v = geoSel
        ax = nexttile(tl); hold(ax, 'on');
        for p = pressures
            s = dg.P_bar == p;
            scatter(ax, dg.(v)(s), dg.(target)(s), 6, 'filled', 'MarkerFaceAlpha', 0.35, ...
                    'DisplayName', sprintf('%g bar', p));
        end
        xlabel(ax, label(char(v)));
        ylabel(ax, label(char(target)));
        title(ax, sprintf('%s vs %s', g, v));
        grid(ax, 'on');
        if v == geoSel(1), legend(ax, 'Location', 'northwest'); end
    end
end
title(tl, 'Relation of uptake to pore properties – CH4 (top) and CO2 (bottom)');
saveFigure(fig, "EDA_scatter_geometry_target.png", par.outDir);

%% 1.8 EDA summary and saving
% THEORY: The purpose of EDA is to gather, before modelling, data quality,
% apparently important variables, multicollinearity and the needed
% transformations in one place. The numbers below are computed BY THE CODE;
% the interpretation will be written based on these numbers.
%
% Copilot: "Print a bullet-point EDA summary with data size, removed MOFs,
% missing values, constant RAC columns, highly correlated pairs, VIF > 10
% variables and target skewness, then save the cleaned table."

if ~exist('vifTable', 'var'), error('Run section 1.6 first.'); end
fprintf('\n===== 1.8 EDA SUMMARY =====\n');
fprintf('• Data: %d rows, %d MOFs, gases: %s\n', height(data), numel(unique(data.MOF_ID)), strjoin(gases, ', '));
fprintf('• MOFs deleted due to physically impossible values: %d\n', numel(impossibleMOF));
fprintf('• Columns with missing values: %d | above 40%%: %d\n', sum(missingCount > 0), numel(highMissing));
fprintf('• Non-porous (gASA = PV = 0) MOFs: %d (kept)\n', numel(zeroPoreMOF));
fprintf('• Constant RAC columns: %d -> will be dropped in STEP 1B based on trainData\n', numel(constRAC));
fprintf('• Input pairs with |r| > 0.95: %d\n', sum(abs(Call(upperTri)) > 0.95));
fprintf('• X1 with VIF > 10: %s\n', strjoin(vifTable.Variable(vifTable.VIF > 10), ', '));
fprintf('• P_bar and log10P perfectly linked (2 levels) -> only log10P is recommended in the model\n');
for k = 1:height(skewTable)
    fprintf('• %s, P = %g bar: target skewness raw = %.2f | log1p = %.2f\n', ...
            skewTable.Gas(k), skewTable.P_bar(k), ...
            skewTable.Skewness_raw(k), skewTable.Skewness_log1p(k));
end

save(mofPath('MOF_data_EDA.mat'), 'data', 'X1', 'X3', 'X4', 'target', 'par', 'racNames', ...
     'constRAC', 'X3var', 'impossibleMOF', 'zeroPoreMOF', '-v7.3');
fprintf('\nCleaned data saved as MOF_data_EDA.mat. Figures: %s\n', par.outDir);

%% ======================================================================
% STEP 1B – LEAKAGE-FREE SPLIT AND PREPROCESSING
% ======================================================================

%% STEP 1B – Leakage-free split (per MOF) and preprocessing
% Prerequisite : STEP 1 Part 2 has been run and MOF_data_EDA.mat exists.
% Output       : trainData / testData for each gas (same names as Chapter 2),
%                MOF_split.mat file.
%
% GOLDEN RULE (Chapter 2): The parameters of every operation done AFTER the split
% (constant column list, median, mean, standard deviation) are computed ONLY
% from trainData and applied UNCHANGED to testData.

%% 1B.0 Load the data
% Copilot: "Load data, X1, X3, X4, target, par and constRAC from MOF_data_EDA.mat
% if they are not in the workspace, and create an output folder 'Figures'."

clc; close all;
if ~exist('data', 'var') || ~exist('constRAC', 'var')
    if isfile(mofPath('MOF_data_EDA.mat'))
        load(mofPath('MOF_data_EDA.mat'), 'data', 'X1', 'X3', 'X4', 'target', 'par', 'racNames', 'constRAC');
        fprintf('MOF_data_EDA.mat loaded: %d rows, %d MOFs\n', height(data), numel(unique(data.MOF_ID)));
    else
        error('MOF_data_EDA.mat not found. Run STEP 1 Part 2 first.');
    end
end
gases     = par.gases;
outFolder = "Figures";                     % figures of STEP 1B and later
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)

%% 1B.1 Per-MOF 80% training / 20% test split
% THEORY: We use the "Random Holdout (cvpartition)" method of Chapter 2,
% but we split at MOF level, not ROW level. Why? Each MOF appears in the data
% as 2 rows (two pressures). If we split by row, the 5.8 bar row of a MOF could
% fall in training and its 65 bar row in test; the model would have "seen"
% that MOF's geometry and chemistry in training -> test performance would be
% artificially high (data leakage). We also use the SAME test MOFs for both
% gases, so the CH4 and CO2 results are directly comparable.
%
% Copilot: "Get the unique MOF_IDs of 'data', partition them 80/20 with
% cvpartition HoldOut after rng(42), and verify that no MOF appears in both
% the training and the test set."

if ~exist('data', 'var'), error('Table ''data'' not found.'); end

rng(42);                                          % same seed as the course notes
mofList  = unique(data.MOF_ID);                   % sorted alphabetically -> reproducible
numMOF   = numel(mofList);
cv       = cvpartition(numMOF, 'HoldOut', 0.20);
mofTrain = mofList(training(cv));
mofTest  = mofList(test(cv));

% Leakage check: no MOF may be in both sets
sharedMOF = intersect(mofTrain, mofTest);
if ~isempty(sharedMOF)
    error('LEAKAGE: %d MOFs are in both the training and the test set!', numel(sharedMOF));
end

fprintf('\n=== 1B.1 Per-MOF split completed ===\n');
fprintf('Total MOFs      : %d\n', numMOF);
fprintf('Training MOFs   : %d (%.1f%%)\n', numel(mofTrain), 100 * numel(mofTrain) / numMOF);
fprintf('Test MOFs       : %d (%.1f%%)\n', numel(mofTest),  100 * numel(mofTest)  / numMOF);
fprintf('Shared MOFs (leakage check): %d  -> OK\n', numel(sharedMOF));

%% 1B.2 Candidate input list and meta columns
% THEORY: In EDA r = 1.0000 was found between P_bar and log10P (only 2
% pressure levels). Since both carry the same information, only log10P is
% kept as an input. log10P is a row-wise, PARAMETER-FREE transformation
% (it learns no value from training) -> it causes no leakage.
% Columns such as MOF_ID, P_bar, Uptake_std are NOT put into trainData; they are
% kept in a separate "meta" table. This way the Chapter 2 code "all numeric
% columns = candidate inputs" does not accidentally take Uptake_std (target
% uncertainty -> leakage) as an input.
%
% Copilot: "Define candidate predictors as X1, X3 and log10P, and keep
% MOF_ID, Gas, P_bar, Uptake_std and DB_num in a separate metadata table."

candidateInputs = [X1, X3, "log10P"];
metaCols        = intersect(["MOF_ID", "Gas", "P_bar", "Uptake_std", "DB_num"], ...
                            string(data.Properties.VariableNames), 'stable');
fprintf('\nNumber of candidate inputs (before dropping constants): %d  [X1: %d, X3: %d, log10P: 1]\n', ...
        numel(candidateInputs), numel(X1), numel(X3));
fprintf('P_bar REMOVED from the input list (r = 1 with log10P).\n');

%% 1B.3 Preprocessing – separately for each gas, parameters ONLY from training
% THEORY: The order matters:
%  (a) Drop constant columns  : a column with std = 0 in training carries no information.
%  (b) Impute missing values  : with the training median (EDA found 0 missing;
%                               the code still applies the rule).
%  (c) Categorical encoding   : all our inputs are numeric; if a categorical
%                               input appears, unseen test categories are checked.
%  (d) z-score scaling        : x_z = (x – μ_train) / σ_train. The target (mmol/g)
%                               is NOT SCALED; errors stay in physical units.
% Why scale? Inputs of different magnitudes such as gASA ~ 3000 m²/g and
% POAVAf ~ 0.6 let the large-valued input dominate in SVR, GPR and neural networks.
% (Tree models are not affected by scale, but using the same data makes the
% comparison fair.) An unscaled copy (trainRaw/testRaw) is also kept for
% physical plots.
%
% Copilot: "For each gas, split 'data' into training and test rows using the
% MOF lists, drop predictors with zero variance in the training set, impute
% missing values with training medians, z-score the predictors using the
% training mean and standard deviation, and apply the same parameters to
% the test set. Store everything in a struct 'gasData'."

if ~exist('mofTrain', 'var'), error('Run section 1B.1 first.'); end

gasData = struct();
summaryTab = table();

for g = gases
    dg   = data(data.Gas == g, :);
    trIx = ismember(dg.MOF_ID, mofTrain);
    teIx = ismember(dg.MOF_ID, mofTest);

    trainRaw  = dg(trIx, cellstr([candidateInputs, target]));
    testRaw   = dg(teIx, cellstr([candidateInputs, target]));
    trainMeta = dg(trIx, cellstr(metaCols));
    testMeta  = dg(teIx, cellstr(metaCols));

    % ---- (a) Constant columns: based ONLY on the training set ----
    sd = varfun(@(x) std(x, 'omitnan'), trainRaw(:, cellstr(candidateInputs)), 'OutputFormat', 'uniform');
    droppedConst = candidateInputs(sd == 0 | isnan(sd));
    predictors   = setdiff(candidateInputs, droppedConst, 'stable');

    % ---- (b) Missing value imputation: training median ----
    medianVals = varfun(@(x) median(x, 'omitnan'), trainRaw(:, cellstr(predictors)), 'OutputFormat', 'uniform');
    nFillTr = 0; nFillTe = 0;
    for k = 1:numel(predictors)
        v   = predictors(k);
        mTr = isnan(trainRaw.(v));
        mTe = isnan(testRaw.(v));
        nFillTr = nFillTr + sum(mTr);
        nFillTe = nFillTe + sum(mTe);
        trainRaw.(v)(mTr) = medianVals(k);
        testRaw.(v)(mTe)  = medianVals(k);           % test is imputed with the TRAINING median
    end

    % ---- (c) Categorical input check ----
    isCat = varfun(@(x) iscategorical(x) || isstring(x) || iscellstr(x), ...
                   trainRaw(:, cellstr(predictors)), 'OutputFormat', 'uniform');
    if any(isCat)
        for v = predictors(isCat)
            unseen = setdiff(unique(string(testRaw.(v))), unique(string(trainRaw.(v))));
            if ~isempty(unseen)
                warning('%s – %s: test category(ies) not present in training: %s', ...
                        g, v, strjoin(unseen, ', '));
            end
        end
        error(['Categorical input found (%s). dummyvar encoding must be done with the training ' ...
               'categories; consult the assistant for this block.'], strjoin(predictors(isCat), ', '));
    end

    % ---- (d) z-score: μ and σ ONLY from training ----
    Xtr   = trainRaw{:, cellstr(predictors)};
    Xte   = testRaw{:,  cellstr(predictors)};
    mu    = mean(Xtr, 1);
    sigma = std(Xtr, 0, 1);

    trainData = trainRaw(:, cellstr([predictors, target]));
    testData  = testRaw(:,  cellstr([predictors, target]));
    trainData{:, cellstr(predictors)} = (Xtr - mu) ./ sigma;
    testData{:,  cellstr(predictors)} = (Xte - mu) ./ sigma;   % SAME μ, σ
    trainRaw  = trainRaw(:, cellstr([predictors, target]));
    testRaw   = testRaw(:,  cellstr([predictors, target]));

    % ---- Check: training ~N(0,1), test must NOT be exactly 0/1 (proof of no leakage) ----
    mTrZ = mean(trainData{:, cellstr(predictors)}, 1);
    sTrZ = std(trainData{:, cellstr(predictors)}, 0, 1);
    mTeZ = mean(testData{:, cellstr(predictors)}, 1);
    fprintf('\n=== 1B.3 %s preprocessing ===\n', g);
    fprintf('Training: %d rows (%d MOFs) | Test: %d rows (%d MOFs)\n', ...
            height(trainData), numel(unique(trainMeta.MOF_ID)), height(testData), numel(unique(testMeta.MOF_ID)));
    fprintf('Dropped constant columns (by training): %d | Remaining inputs: %d\n', numel(droppedConst), numel(predictors));
    fprintf('Imputed missing values -> training: %d | test: %d\n', nFillTr, nFillTe);
    fprintf('Scaled training: max|mean| = %.1e, std range = [%.3f, %.3f]\n', ...
            max(abs(mTrZ)), min(sTrZ), max(sTrZ));
    fprintf('Scaled test    : max|mean| = %.3f  (not 0 -> test was not scaled with its own statistics)\n', ...
            max(abs(mTeZ)));

    % Compare with the constant RAC list from EDA
    constDiff = setxor(droppedConst, constRAC);
    if isempty(constDiff)
        fprintf('Dropped constant columns are the same as the %d constant RACs from EDA.\n', numel(constRAC));
    else
        fprintf('Constant column(s) differing from the EDA list: %s\n', strjoin(constDiff, ', '));
    end

    % ---- Store ----
    gasData.(g) = struct( ...
        'trainData', trainData, 'testData', testData, ...
        'trainRaw',  trainRaw,  'testRaw',  testRaw, ...
        'trainMeta', trainMeta, 'testMeta', testMeta, ...
        'predictors', predictors, 'droppedConst', droppedConst, ...
        'preproc', struct('mu', mu, 'sigma', sigma, 'median', medianVals, 'predictors', predictors));

    summaryTab = [summaryTab; table(g, height(trainData), height(testData), ...
            numel(unique(trainMeta.MOF_ID)), numel(unique(testMeta.MOF_ID)), ...
            numel(predictors), numel(droppedConst), ...
            mean(trainData.(target)), mean(testData.(target)), ...
            'VariableNames', {'Gas', 'TrainRows', 'TestRows', 'TrainMOF', 'TestMOF', ...
                              'NumPredictors', 'DroppedConst', 'TrainTargetMean', 'TestTargetMean'})]; %#ok<AGROW>
end

fprintf('\n=== 1B.3 Summary ===\n');
disp(summaryTab);

%% 1B.4 Visual check: are the training and test distributions similar?
% THEORY: We check that the random split is "representative". The target
% distribution (for each pressure) should be similar in the training and test sets.
% If there is a clear difference, the test result depends on luck.
%
% Copilot: "For each gas draw grouped boxcharts of the target by pressure,
% colored by training and test set, with labeled axes and the gas name in
% the title, and save them as png."

if ~exist('gasData', 'var'), error('Run section 1B.3 first.'); end

fig = figure('Name', 'STEP1B_split_check', 'Position', [50 50 1100 450]);
tl  = tiledlayout(fig, 1, numel(gases), 'TileSpacing', 'compact');
for g = gases
    G = gasData.(g);
    y = [G.trainData.(target); G.testData.(target)];
    P = categorical([G.trainMeta.P_bar; G.testMeta.P_bar]);
    subset = categorical([repmat("Training", height(G.trainData), 1); repmat("Test", height(G.testData), 1)]);
    nexttile(tl);
    boxchart(P, y, 'GroupByColor', subset);
    xlabel('Pressure P (bar)');
    ylabel('Uptake (mmol/g)');
    title(sprintf('%s – training/test target distribution', g));
    legend('Location', 'northwest');
    grid on
end
title(tl, 'Validation of the per-MOF 80%/20% split (rng = 42)');
saveFigure(fig, "STEP1B_split_check.png", outFolder);

%% 1B.5 Select the active gas and save
% THEORY: The Chapter 2 code expects 'trainData', 'testData' and the target
% name in the workspace. We will run each step first for CH4; then simply set
% activeGas = "CO2" and run the same sections again. (At the end of the
% project this flow will be combined into a runGasRegression(data, targetGas)
% function.)
%
% Copilot: "Set activeGas to CH4 and copy its trainData, testData, target name
% and candidate predictors to workspace variables, then save gasData and the
% MOF lists to MOF_split.mat."

if ~exist('gasData', 'var'), error('Run section 1B.3 first.'); end

activeGas = "CH4";                                   % change this for CO2
trainData = gasData.(activeGas).trainData;
testData  = gasData.(activeGas).testData;
targetVar = char(target);                            % 'Uptake_mmol_g'
candidatePredictors = cellstr(gasData.(activeGas).predictors);

save(mofPath('MOF_split.mat'), 'gasData', 'mofTrain', 'mofTest', 'cv', 'target', 'X1', 'X3', ...
     'par', 'racNames', 'candidateInputs', '-v7.3');
fprintf('\nActive gas: %s | trainData: %d x %d | testData: %d x %d\n', ...
        activeGas, height(trainData), width(trainData), height(testData), width(testData));
fprintf('MOF_split.mat saved. Next step: STEP 2 (Mutual Information).\n');

%% ======================================================================
% STEP 2 – VARIABLE SELECTION WITH MUTUAL INFORMATION
% ======================================================================

%% STEP 2 – Variable selection with Mutual Information (trainData ONLY)
% Prerequisite : STEP 1B has been run and MOF_split.mat exists.
% Output       : 'selectedFeatures' for each gas (same name as Chapter 2),
%                MI tables (CSV), figures and MOF_STEP2.mat.
%
% GOLDEN RULE (Chapter 2): Variable selection is done ONLY with trainData.
% testData is NOT used AT ALL in this file.

%% 2.0 Load the data and parameters
% THEORY: We adapt the MI computation of Chapter 2 to our data in two ways:
%  (1) CONDITIONAL MI: The data has two pressure levels and pressure affects the
%      target very strongly (CH4: ~4 mmol/g at 5.8 bar, ~15 at 65 bar). If we
%      mix the pressures when computing MI, the information of a geometry variable
%      is buried under this huge pressure difference. Therefore we compute MI
%      SEPARATELY AT EACH PRESSURE and take the weighted average:
%          I(X;Y | P) = Σ_p  w_p · I(X;Y | P = p)
%      log10P is a design variable (guideline: "if pressure varies it must be
%      an input"), so it is always selected; its unconditional MI is reported.
%  (2) EQUAL-FREQUENCY BINS: Chapter 2 uses 10 equal-WIDTH bins.
%      EDA found the skewness of the CO2 target to be 6.4; with equal-width bins
%      most of the data falls in the first bin and MI is underestimated. So by
%      default we use (quantile) bins with an equal number of observations in
%      each bin. For the Chapter 2 method just set binMethod = "equal_width".
%
% Copilot: "Load gasData, target and X1 from MOF_split.mat if they are not
% in the workspace, and define numBins = 10, the binning method, the MI
% threshold ratio 0.25 and a correlation cut-off of 0.95."

clc; close all;
if ~exist('gasData', 'var')
    if isfile(mofPath('MOF_split.mat'))
        load(mofPath('MOF_split.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames');
        fprintf('MOF_split.mat loaded.\n');
    else
        error('MOF_split.mat not found. Run STEP 1B first.');
    end
end
gases     = string(fieldnames(gasData))';
targetVar = char(target);
outFolder = "Figures";
% if ~isfolder(outFolder), mkdir(outFolder); end   % (folders are now created by mofPath)

numBins        = 10;                % same as Chapter 2
binMethod      = "equal_frequency"; % "equal_frequency" (recommended) or "equal_width" (Chapter 2)
thresholdRatio = 0.25;              % Chapter 2 code: threshold = 0.25 x maximum MI
rCutoff        = 0.90;              % pairs with |r| > 0.90 = "same information" (was 0.95 in the first run)
maxFeatures    = 20;                % at most 20 variables excluding log10P (CO2 had 47 selected and VIF rose to 764)
nShow          = 30;                % number of top variables shown in the bar chart

fprintf('Gases: %s | bins: %d (%s) | threshold: %.2f x max MI | |r| cutoff: %.2f\n', ...
        strjoin(gases, ', '), numBins, binMethod, thresholdRatio, rCutoff);

%% 2.1 Computing the MI scores (trainData only)
% THEORY: Mutual Information measures, in "bits", how much knowing X reduces
% the uncertainty (Shannon entropy) about Y. If X and Y are independent, MI = 0.
% Difference from Pearson correlation: it captures EVERY KIND of dependence
% (linear, exponential, threshold-type, ...). This matters for a non-linear
% phenomenon such as adsorption (e.g. Langmuir saturation).
% The computation is the same as Chapter 2: variables are split into 10 bins,
% the joint probability table P(x,y) is built, MI = Σ P(x,y)·log2[P(x,y) / (P(x)·P(y))].
%
% Copilot: "For each gas compute Shannon mutual information between every
% candidate predictor in trainData and the target, separately for each
% pressure level, and average them weighted by the share of rows. Also
% compute the pooled (unconditional) MI. Store the results in a table."

if ~exist('gasData', 'var'), error('gasData not found. Run section 2.0.'); end

for g = gases
    trainData = gasData.(g).trainData;
    P_train   = gasData.(g).trainMeta.P_bar;              % pressure (from the meta table)
    candidatePredictors = cellstr(gasData.(g).predictors);
    y         = trainData.(targetVar);
    pressures = unique(P_train)';

    nCand       = numel(candidatePredictors);
    miScores    = zeros(nCand, 1);                        % conditional MI (for selection)
    miUncond    = zeros(nCand, 1);                        % Chapter 2 style (for comparison)
    for i = 1:nCand
        x = trainData.(candidatePredictors{i});
        miUncond(i) = shannonMI(x, y, numBins, binMethod);
        for p = pressures
            s = P_train == p;
            miScores(i) = miScores(i) + mean(s) * shannonMI(x(s), y(s), numBins, binMethod);
        end
    end

    % log10P is constant within a pressure level -> its conditional MI is 0. For it
    % we report the unconditional MI and mark it as a mandatory input.
    ixP = strcmp(candidatePredictors, 'log10P');
    miScores(ixP) = miUncond(ixP);

    group = string(arrayfun(@(v) variableGroup(v, X1), string(candidatePredictors(:)), 'UniformOutput', false));
    miTable = table(string(candidatePredictors(:)), group, miScores, miUncond, ...
        'VariableNames', {'Variable', 'Group', 'MI_cond_bit', 'MI_uncond_bit'});
    miTable = sortrows(miTable, 'MI_cond_bit', 'descend');
    gasData.(g).miTable = miTable;

    fprintf('\n=== 2.1 %s – MI computed (%d candidates, %d pressure levels) ===\n', g, nCand, numel(pressures));
    fprintf('log10P unconditional MI = %.3f bit (mandatory input)\n', miScores(ixP));
    fprintf('10 variables with the highest conditional MI (excluding log10P):\n');
    disp(head(miTable(miTable.Variable ~= "log10P", :), 10));
end

%% 2.2 Ranked MI bar charts
% THEORY: A horizontal bar chart as in Chapter 2. All 156 variables would be
% unreadable, so we plot the top 30; the full list is in the CSV.
% Colours show the variable group (geometry / metal / linker / functional
% group), so the question "which kind of property determines this gas?" can
% be read from the figure.
%
% Copilot: "Sort the MI scores, plot a horizontal bar chart of the top 30
% features colored by variable group, annotate the values at the end of
% each bar, and title it with the gas name and target unit."

if ~isfield(gasData.(gases(1)), 'miTable'), error('Run section 2.1 first.'); end

groupOrder = ["X1 geometry", "X4 pressure", "mc (metal)", "D_mc (metal difference)", "lc (linker atom)", ...
              "D_lc (linker difference)", "func (functional group)", "D_func (func. group difference)", ...
              "f-lig (linker)", "f (whole structure)"];
colors = lines(numel(groupOrder));

for g = gases
    T = gasData.(g).miTable;
    writetable(T, mofPath("STEP2_MI_table_" + g + ".csv"));

    Tg = T(1:min(nShow, height(T)), :);
    Tg = flipud(Tg);                                       % highest at the top
    fig = figure('Name', "STEP2_MI_" + g, 'Color', 'w', 'Position', [50 50 900 750]);
    b = barh(Tg.MI_cond_bit, 'FaceColor', 'flat', 'EdgeColor', 'none');
    for k = 1:height(Tg)
        b.CData(k, :) = colors(groupOrder == Tg.Group(k), :);
    end
    yticks(1:height(Tg));
    yticklabels(Tg.Variable);
    set(gca, 'TickLabelInterpreter', 'none', 'Box', 'off', 'TickDir', 'out');
    xlabel('Conditional Mutual Information I(X;Y|P) (bit)');
    title(sprintf('%s – Mutual Information with target: uptake (mmol/g), top %d', g, height(Tg)));
    grid on
    for k = 1:height(Tg)
        text(Tg.MI_cond_bit(k) + max(Tg.MI_cond_bit) * 0.01, k, sprintf('%.3f', Tg.MI_cond_bit(k)), ...
             'VerticalAlignment', 'middle', 'FontSize', 8);
    end
    xlim([0, max(Tg.MI_cond_bit) * 1.15]);
    % Invisible patches for the group legend
    hold on
    shown = intersect(groupOrder, Tg.Group, 'stable');
    h = gobjects(numel(shown), 1);
    for k = 1:numel(shown)
        h(k) = patch(NaN, NaN, colors(groupOrder == shown(k), :), 'DisplayName', shown(k));
    end
    legend(h, 'Location', 'southeast', 'Interpreter', 'none');
    hold off
    saveFigure(fig, "STEP2_MI_ranking_" + g + ".png", outFolder);
end

%% 2.3 Threshold and redundancy filter -> selectedFeatures
% THEORY: (a) Chapter 2 threshold: MI >= 0.25 x (highest MI excluding log10P).
% (b) In EDA we saw that 235 input pairs have |r| > 0.95; e.g. the depth 0-1-2-3
%     columns of a RAC family carry almost the same information. Selecting all
%     of them makes MLR unstable and splits the importance in SHAP. Therefore we
%     go down the MI ranking and SKIP any variable with |r| > 0.95 to an already
%     selected variable (the "representative" with higher MI stays).
%     The correlation is also computed only from trainData.
% (c) log10P is always in the list (mandatory design variable).
% (d) Upper limit: after the redundancy filter at most maxFeatures variables
%     (in MI order) are kept; added after the first run gave 47 variables and
%     VIF = 764 for CO2.
%
% Copilot: "Select features whose MI exceeds 25% of the maximum MI, then go
% down the ranked list and drop any feature whose absolute Pearson
% correlation with an already selected feature exceeds 0.95 on trainData.
% Always keep log10P. Store the names in 'selectedFeatures' and report which
% feature replaced each dropped one."

if ~isfield(gasData.(gases(1)), 'miTable'), error('Run section 2.1 first.'); end

for g = gases
    T         = gasData.(g).miTable;
    trainData = gasData.(g).trainData;

    Tx        = T(T.Variable ~= "log10P", :);
    threshold = thresholdRatio * max(Tx.MI_cond_bit);
    aboveThr  = Tx.Variable(Tx.MI_cond_bit >= threshold);     % in MI order

    % (b) Redundancy filter: skip if |r| > rCutoff with a higher-MI variable
    C = corr(trainData{:, cellstr(aboveThr)}, 'Rows', 'pairwise');
    keep        = false(numel(aboveThr), 1);
    replacedBy  = strings(numel(aboveThr), 1);
    for k = 1:numel(aboveThr)
        previous = find(keep);
        [rMax, j] = max(abs(C(k, previous)));
        if isempty(previous) || rMax <= rCutoff
            keep(k) = true;
        else
            replacedBy(k) = aboveThr(previous(j));
        end
    end

    % (d) Upper limit: the first maxFeatures representatives in MI order remain
    selIdx   = find(keep);
    overCap  = false(size(keep));
    if numel(selIdx) > maxFeatures
        overCap(selIdx(maxFeatures+1:end)) = true;
        keep(overCap) = false;
    end
    redundant = ~keep & ~overCap;
    selectedFeatures = [cellstr(aboveThr(keep))', {'log10P'}];

    % Add the selection information to the MI table
    T.Status = repmat("below threshold", height(T), 1);
    T.Status(ismember(T.Variable, aboveThr(redundant))) = "redundant (|r|>" + rCutoff + ")";
    T.Status(ismember(T.Variable, aboveThr(overCap)))   = "over cap";
    T.Representative = strings(height(T), 1);
    for k = find(redundant)'
        T.Representative(T.Variable == aboveThr(k)) = replacedBy(k);
    end
    T.Status(ismember(T.Variable, string(selectedFeatures))) = "SELECTED";
    gasData.(g).miTable          = T;
    gasData.(g).selectedFeatures = selectedFeatures;
    gasData.(g).threshold        = threshold;
    writetable(T, mofPath("STEP2_MI_table_" + g + ".csv"));

    fprintf('\n=== 2.3 %s – variable selection ===\n', g);
    fprintf('Threshold (%.2f x max MI): %.3f bit | |r| cutoff: %.2f | upper limit: %d\n', ...
            thresholdRatio, threshold, rCutoff, maxFeatures);
    fprintf('Above threshold: %d | redundant: %d | over cap: %d | SELECTED (incl. log10P): %d\n', ...
            numel(aboveThr), sum(redundant), sum(overCap), numel(selectedFeatures));
    disp(T(T.Status == "SELECTED", {'Variable', 'Group', 'MI_cond_bit'}));
    if any(redundant)
        fprintf('Dropped as redundant (first 15) and the representative kept instead:\n');
        D = T(startsWith(T.Status, "redundant"), {'Variable', 'Representative', 'MI_cond_bit'});
        disp(head(D, 15));
    end
end

%% 2.4 Selected variables: correlation heat map and VIF
% THEORY: Moderate correlation may still remain between the variables left
% after the filter. VIF_j = 1 / (1 – R²_j); R²_j is how much variable j is
% explained by the other selected ones. If VIF > 10 the MLR coefficient is
% unreliable (this is why Ridge/Lasso are in STEP 3). Pore variables (gASA,
% PV, VF, density) being related is physically expected:
% PV = VF / ρ (verified in EDA to 10^-6 precision).
%
% Copilot: "For the selected features of each gas, plot a lower-triangle
% Pearson correlation heatmap on trainData and compute the VIF of each
% selected feature, listing those above 10 and plotting VIF as a bar chart
% with a reference line at 10."

if ~isfield(gasData.(gases(1)), 'selectedFeatures'), error('Run section 2.3 first.'); end

for g = gases
    selectedFeatures = gasData.(g).selectedFeatures;
    trainData = gasData.(g).trainData;
    Xs = trainData{:, selectedFeatures};

    % Correlation heat map (selected + target)
    C = corr([Xs, trainData.(targetVar)], 'Rows', 'pairwise');
    names = [string(selectedFeatures), "Uptake"];
    fig = figure('Name', "STEP2_correlation_" + g, 'Color', 'w', 'Position', [50 50 900 800]);
    plotCorrelation(gca, C, names, sprintf('%s – selected variables and target (trainData, Pearson)', g), ...
                    numel(names) <= 20);
    saveFigure(fig, "STEP2_selected_correlation_" + g + ".png", outFolder);

    % VIF
    R = corrcoef(Xs);
    if rcond(R) < 1e-12
        warning('%s: correlation matrix nearly singular -> VIF may be very large.', g);
    end
    VIF = diag(pinv(R));
    vifTable = sortrows(table(string(selectedFeatures(:)), VIF, ...
                        'VariableNames', {'Variable', 'VIF'}), 'VIF', 'descend');
    gasData.(g).vifTable = vifTable;
    fprintf('\n=== 2.4 %s – VIF (%d selected variables) ===\n', g, numel(selectedFeatures));
    disp(vifTable);
    highVIF = vifTable.Variable(vifTable.VIF > 10);
    if isempty(highVIF)
        fprintf('No variable with VIF > 10.\n');
    else
        fprintf('VIF > 10: %s\n', strjoin(highVIF, ', '));
    end

    fig = figure('Name', "STEP2_VIF_" + g, 'Color', 'w', 'Position', [50 50 800 600]);
    vt = flipud(vifTable);
    barh(vt.VIF, 'FaceColor', [0.20 0.45 0.70], 'EdgeColor', 'none');
    yticks(1:height(vt)); yticklabels(vt.Variable);
    set(gca, 'TickLabelInterpreter', 'none', 'XScale', 'log', 'Box', 'off', 'TickDir', 'out');
    xline(10, '--r', 'VIF = 10', 'LineWidth', 1.5);
    xlabel('Variance inflation factor VIF (–, log scale)');
    title(sprintf('%s – VIF values of the selected variables (trainData)', g));
    grid on
    saveFigure(fig, "STEP2_VIF_" + g + ".png", outFolder);
end

%% 2.5 Comparison between gases
% THEORY: Same MOFs, same candidate variables -> different selected variables
% show that the adsorption mechanisms of the two gases differ. Expectation
% (report and EDA): CH4 (apolar, high pressure) -> pore volume/surface area;
% CO2 (quadrupole, low pressure) -> small pores + metal/functional group
% chemistry (electronegativity difference = D_ RACs).
%
% Copilot: "Compare the selected features of CH4 and CO2: list features
% selected for both and for only one gas, and plot a grouped bar chart of
% how many selected features fall into each variable group for each gas."

if ~isfield(gasData.(gases(1)), 'selectedFeatures'), error('Run section 2.3 first.'); end

fprintf('\n=== 2.5 Comparison between gases ===\n');
if numel(gases) >= 2
    s1 = string(gasData.(gases(1)).selectedFeatures);
    s2 = string(gasData.(gases(2)).selectedFeatures);
    fprintf('Selected for both gases (%d): %s\n', numel(intersect(s1, s2)), strjoin(intersect(s1, s2), ', '));
    fprintf('Only %s (%d): %s\n', gases(1), numel(setdiff(s1, s2)), strjoin(setdiff(s1, s2), ', '));
    fprintf('Only %s (%d): %s\n', gases(2), numel(setdiff(s2, s1)), strjoin(setdiff(s2, s1), ', '));
end

counts = zeros(numel(groupOrder), numel(gases));
for k = 1:numel(gases)
    grpSel = string(arrayfun(@(v) variableGroup(v, X1), string(gasData.(gases(k)).selectedFeatures), 'UniformOutput', false));
    for j = 1:numel(groupOrder)
        counts(j, k) = sum(grpSel == groupOrder(j));
    end
end
groupTable = array2table(counts, 'RowNames', cellstr(groupOrder), 'VariableNames', cellstr(gases));
disp(groupTable);

fig = figure('Name', 'STEP2_group_comparison', 'Color', 'w', 'Position', [50 50 1000 500]);
bar(categorical(groupOrder, groupOrder), counts);
ylabel('Number of selected variables (count)');
xlabel('Variable group');
legend(gases, 'Location', 'northeast');
title('Distribution of the selected variables over groups for CH4 and CO2 (trainData, conditional MI)');
set(gca, 'TickLabelInterpreter', 'none');
grid on
saveFigure(fig, "STEP2_group_comparison.png", outFolder);

%% 2.6 Set the active gas and save
% Copilot: "Set activeGas to CH4, copy its trainData, testData and
% selectedFeatures to the workspace and save gasData to MOF_STEP2.mat."

activeGas        = "CH4";                         % change this for CO2
trainData        = gasData.(activeGas).trainData;
testData         = gasData.(activeGas).testData;
selectedFeatures = gasData.(activeGas).selectedFeatures;

save(mofPath('MOF_STEP2.mat'), 'gasData', 'target', 'X1', 'X3', 'par', 'racNames', ...
     'numBins', 'binMethod', 'thresholdRatio', 'rCutoff', 'maxFeatures', '-v7.3');
fprintf('\nActive gas: %s | selectedFeatures: %d variables\n', activeGas, numel(selectedFeatures));
fprintf('MOF_STEP2.mat saved. Next step: STEP 3 (MLR baseline).\n');

%% ======================================================================
% LOCAL FUNCTIONS (must also be at the VERY END of the file in a Live Script)
% ======================================================================
function S = descriptiveStats(T, variables)
% Returns mean, median, std, min, max, skewness, kurtosis and the number of
% missing values for the given columns in a single table.
    variables = string(variables);
    n = numel(variables);
    [Mean, Median, StdDev, Min, Max, Skewness, Kurtosis, MissingCount] = deal(nan(n, 1));
    for k = 1:n
        x = double(T.(char(variables(k))));
        MissingCount(k) = sum(isnan(x));
        x = x(~isnan(x));
        if isempty(x), continue; end
        Mean(k)     = mean(x);
        Median(k)   = median(x);
        StdDev(k)   = std(x);
        Min(k)      = min(x);
        Max(k)      = max(x);
        Skewness(k) = skewness(x);   % Statistics and Machine Learning Toolbox
        Kurtosis(k) = kurtosis(x);   % Statistics and Machine Learning Toolbox
    end
    S = table(Mean, Median, StdDev, Min, Max, Skewness, Kurtosis, MissingCount, ...
              'RowNames', cellstr(variables));
end

function mi = shannonMI(x, y, numBins, method)
% Shannon MI computation from Chapter 2: bin -> joint probability -> Σ P log2(P/PxPy)
    xb = binData(x, numBins, method);
    yb = binData(y, numBins, method);
    ok = ~isnan(xb) & ~isnan(yb);
    xb = xb(ok); yb = yb(ok);
    if numel(xb) < 2 || numel(unique(xb)) < 2 || numel(unique(yb)) < 2
        mi = 0;
        return
    end
    Pxy  = accumarray([xb, yb], 1, [max(xb), max(yb)]) / numel(xb);
    Px   = sum(Pxy, 2);
    Py   = sum(Pxy, 1);
    PxPy = Px * Py;
    nz   = Pxy > 0;
    mi   = sum(Pxy(nz) .* log2(Pxy(nz) ./ PxPy(nz)));
end

function b = binData(v, numBins, method)
% Splits a continuous variable into numBins bins. Variables with few distinct
% values (e.g. log10P with 2 pressure levels) are treated directly as categories.
    v = double(v(:));
    u = unique(v(~isnan(v)));
    if numel(u) <= numBins
        [~, ~, b] = unique(v);
        b = double(b);
        b(isnan(v)) = NaN;
        return
    end
    switch method
        case "equal_width"                          % Chapter 2
            b = discretize(v, numBins);
        case "equal_frequency"                      % for skewed distributions
            edges = unique(quantile(v, linspace(0, 1, numBins + 1)));
            if numel(edges) < 2
                b = ones(size(v));
            else
                b = discretize(v, edges);
            end
        otherwise
            error('Unknown binning method: %s', method);
    end
end

function grp = variableGroup(name, X1)
% Returns the group of a variable from its name (order matters: longer prefixes first).
    name = string(name);
    if ismember(name, X1),                 grp = "X1 geometry";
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

function plotCorrelation(ax, C, names, titleText, writeValues)
% Lower-triangle correlation heat map (Chapter 1 style: jet, [-1, 1]).
% If writeValues is not given, the values are written in the cells (EDA 1.6 usage).
    if nargin < 5
        writeValues = true;
    end
    n  = size(C, 1);
    Cg = C;
    Cg(triu(true(n), 1)) = NaN;
    im = imagesc(ax, Cg);
    set(im, 'AlphaData', ~isnan(Cg));
    colormap(ax, jet);
    set(ax, 'CLim', [-1 1]);
    cb = colorbar(ax);
    cb.Label.String = 'Pearson r (–)';
    axis(ax, 'square');
    set(ax, 'XTick', 1:n, 'XTickLabel', names, 'YTick', 1:n, 'YTickLabel', names, ...
            'TickLabelInterpreter', 'none', 'FontSize', 7);
    xtickangle(ax, 60);
    if writeValues
        for r = 1:n
            for c = 1:r
                text(ax, c, r, sprintf('%.2f', C(r, c)), 'HorizontalAlignment', 'center', 'FontSize', 7);
            end
        end
    end
    title(ax, titleText, 'Interpreter', 'none');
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
