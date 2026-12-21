%% MOF GAZ ADSORPSİYONU – ADIM 8: REGRESSION LEARNER APP
% Ders    : Kimya Mühendisliğinde Yapay Zeka
% Ön koşul: MOF_Projesi_ADIM7.m (veya en az ADIM5) çalıştırıldı.
% Çıktı   : App için sızıntısız veri tabloları, App'ten dışa aktarılan
%           modelin MOF bazlı doğrulama ve test sonuçları, benchmarkTable'a
%           eklenen satır, grafikler (Grafikler\ADIM8_*.png), MOF_ADIM8.mat
%
% İÇİNDEKİLER
%   8.0 Veriyi yükle
%   8.1 App için sızıntısız tablolar (MOF bazlı eğitim / doğrulama)
%   8.2 App'te yapılacaklar (GUI – bu bölüm yalnızca açıklama)
%   8.3 Dışa aktarılan modeli değerlendirme ve benchmarkTable'a ekleme
%   8.4 Kayıt
%
% NEDEN ÖZEL HAZIRLIK? Regression Learner'ın kendi "Cross-Validation" ve
% "Holdout" seçenekleri satırları RASTGELE böler. Verimizde her MOF iki
% basınç satırıyla temsil edildiği için aynı MOF hem eğitime hem
% doğrulamaya düşer ve skor sızıntıyla iyimser çıkar. Bu yüzden:
%   - App'e yalnızca ADIM 3'teki MOF katlarından 1–4'ü (RL_egitim_<gaz>)
%     eğitim verisi olarak verilir,
%   - 5. kat (farklı MOF'lar, RL_dogrulama_<gaz>) App'e "Test Data" olarak
%     yüklenir ve modeller App içinde bu MOF bazlı doğrulama setine göre
%     karşılaştırılır,
%   - Asıl testData App'e HİÇ verilmez; 8.3'te seçilen model için bir kez
%     kullanılır.

%% 8.0 Veriyi yükle
% Copilot: "Load gazVeri and hedef from MOF_ADIM7.mat, or MOF_ADIM5.mat if it
% does not exist, unless they are already in the workspace."
%
% BEKLENEN ÇIKTI: "... yüklendi." satırı.

% --- Beyaz grafik teması (koyu MATLAB temasında da grafikler beyaz zeminli olsun) ---
set(groot, 'defaultFigureColor', 'w');   % yeni figürlerin zemini beyaz
try
    grafikAyar = settings;               % R2025a+ : grafik temasını bu oturum için açık yap
    grafikAyar.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
catch
end

clc; close all;
% --- Proje kökünü bul: mofYol.m (dosya yolu çevirici) MOF_Projesi_Duzenli klasöründe durur ---
if ~exist('mofYol', 'file')
    p = fileparts(mfilename('fullpath'));
    while ~isempty(p) && ~isfile(fullfile(p, 'mofYol.m'))
        q = fileparts(p); if strcmp(q, p), p = ''; break; end; p = q;
    end
    if isempty(p)
        error('mofYol.m bulunamadı. MATLAB''da Current Folder olarak MOF_Projesi_Duzenli klasörünü seçin.');
    end
    addpath(p);
end
veriKlasoru = fileparts(which('mofYol'));   % = MOF_Projesi_Duzenli (tüm yollar mofYol ile çözülür)
if ~isfolder(veriKlasoru), error('Proje klasörü bulunamadı: %s', veriKlasoru); end
cd(veriKlasoru);
yukle = ~exist('gazVeri', 'var');
if ~yukle
    fn = fieldnames(gazVeri);
    yukle = ~isfield(gazVeri.(fn{1}), 'adim5');
end
if yukle
    if isfile(mofYol('MOF_ADIM7.mat')),     kaynak = mofYol('MOF_ADIM7.mat');
    elseif isfile(mofYol('MOF_ADIM5.mat')), kaynak = mofYol('MOF_ADIM5.mat');
    else, error('MOF_ADIM7.mat / MOF_ADIM5.mat bulunamadı. Önce ADIM 5–7''yi çalıştırın.');
    end
    load(kaynak, 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold');
    fprintf('%s yüklendi.\n', kaynak);
end
gazlar      = string(fieldnames(gazVeri))';
targetVar   = char(hedef);
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)
dogrulamaKati = 5;                 % App için MOF bazlı doğrulama katı (ADIM 3 katları)

%% 8.1 App için sızıntısız tablolar
% TEORİ: Doğrulama seti (validation set), model seçimi için kullanılan ve
% eğitimde görülmemiş veridir. Burada 5. kattaki MOF'lar hiçbir zaman
% 1–4. katlarda yer almaz; yani App'teki "Test" skorları aslında MOF bazlı
% bir doğrulama skorudur. Tablolar yalnızca selectedFeatures + hedef
% sütunlarını içerir (MOF_ID, basınç meta verisi gibi sütunlar yok).
%
% Copilot: "For each gas, split trainData by the MOF-based fold vector into a
% training table (folds 1-4) and a validation table (fold 5) containing only
% the selected features and the target, and put them in the workspace."
%
% BEKLENEN ÇIKTI: Gaz başına "RL_egitim_<gaz>: ~3840 satır | RL_dogrulama_<gaz>:
% ~960 satır | ortak MOF: 0" satırı.

for g = gazlar
    G   = gazVeri.(g);
    sel = cellstr(G.selectedFeatures);
    T   = G.trainData(:, [sel, {targetVar}]);
    dv  = G.fold == dogrulamaKati;
    egit = T(~dv, :);   dogr = T(dv, :);
    ortak = intersect(G.trainMeta.MOF_ID(~dv), G.trainMeta.MOF_ID(dv));
    assignin('base', "RL_egitim_" + g, egit);
    assignin('base', "RL_dogrulama_" + g, dogr);
    gazVeri.(g).adim8.dogrulamaIdx = dv;
    fprintf('RL_egitim_%s: %d satır | RL_dogrulama_%s: %d satır | ortak MOF: %d\n', ...
            g, height(egit), g, height(dogr), numel(ortak));
    if ~isempty(ortak), error('Eğitim ve doğrulama arasında ortak MOF var (sızıntı).'); end
end

%% 8.2 App'te yapılacaklar (GUI)
% Bu bölüm kod çalıştırmaz; adımları sunumda da gösterebilirsiniz.
%  1) Komut penceresine:  regressionLearner
%  2) New Session > From Workspace:
%       Data Set Variable : RL_egitim_CH4   (CO2 için RL_egitim_CO2)
%       Response          : hedef sütunu (Uptake / mmol/g sütunu)
%       Predictors        : diğer tüm sütunlar (selectedFeatures)
%       Validation Scheme : Resubstitution Validation
%       Test              : "Test Data" bölümünde "Import test data" ile
%                           RL_dogrulama_CH4 seçin (MOF bazlı doğrulama).
%     NOT: Cross-Validation veya Holdout SEÇMEYİN: satırları rastgele böler
%     ve aynı MOF iki tarafa düşer.
%  3) Models galerisinden: Linear Regression, Fine/Medium Tree, Boosted Trees,
%     Bagged Trees, Exponential GPR, Wide/Bilayered Neural Network seçin.
%     "Optimizable" modelleri seçmeyin: Bayes araması Resubstitution
%     hatasına göre ayar yapar ve aşırı öğrenir (ayar ADIM 5'te yapıldı).
%  4) Train All > "Test All" (Test butonu) ile tüm modelleri RL_dogrulama
%     üzerinde değerlendirin. Modelleri "Test RMSE" sütununa göre sıralayın
%     (Validation RMSE = Resubstitution olduğu için anlamsızdır).
%  5) Test RMSE'si en düşük modeli seçin > Export > Export Model >
%     değişken adı: trainedModel_CH4  (CO2 için trainedModel_CO2).
%  6) Sunum için: Response Plot, Predicted vs. Actual (Test) ve Residuals
%     (Test) grafiklerinin ekran görüntüsünü alın; tablo ekran görüntüsünü
%     de saklayın.
%  7) Aynısını CO2 için tekrarlayın, sonra 8.3'ü çalıştırın.

%% 8.2K App'in model galerisini kodla çalıştırma (App açılamıyorsa)
% TEORİ: Regression Learner, galerideki her ön ayarı (preset) aslında
% fitlm, fitrtree, fitrensemble, fitrgp ve fitrnet çağrılarıyla eğitir
% ("Generate Function" ile görülebilir). Burada aynı ön ayarları App'in
% varsayılan değerleriyle kodla eğitiyoruz: eğitim = katlar 1–4,
% karşılaştırma = 5. kat (MOF bazlı doğrulama). En iyi model, 8.3'ün
% beklediği biçimde trainedModel_<gaz> yapısına (predictFcn ile) konur.
% App'i elle kullandıysanız kodlaCalistir = false yapın.
%
% Copilot: "For each gas, train the Regression Learner presets (linear,
% fine and medium tree, boosted and bagged trees, GPR, wide and bilayered
% neural network) on folds 1-4, rank them by RMSE on the fold-5 MOFs, and
% export the best one as trainedModel_<gas> with a predictFcn."
%
% BEKLENEN ÇIKTI: Gaz başına ön ayar tablosu (doğrulama RMSE, MAE, R², süre)
% ve "trainedModel_<gaz> = ..." satırı; Grafikler\ADIM8_RL_onayarlar_<gaz>.csv

kodlaCalistir = true;
if kodlaCalistir
    onAyarAd = ["Linear Regression", "Fine Tree", "Medium Tree", "Boosted Trees", ...
                "Bagged Trees", "GPR (sd, 1000 aktif nokta)", "Wide Neural Network", ...
                "Bilayered Neural Network"];
    onAyarFn = { ...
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

    for g = gazlar
        G    = gazVeri.(g);
        sel  = cellstr(G.selectedFeatures);
        egit = evalin('base', "RL_egitim_" + g);
        dogr = evalin('base', "RL_dogrulama_" + g);
        Xe = egit{:, sel};  ye = egit.(targetVar);
        Xd = dogr{:, sel};  yd = dogr.(targetVar);
        R = table();   mdller = cell(1, numel(onAyarAd));
        for m = 1:numel(onAyarAd)
            rng(42); tic;
            mdl = onAyarFn{m}(Xe, ye);
            yh  = predict(mdl, Xd);
            sure = toc;
            mm = metrik(yd, yh);
            mdller{m} = mdl;
            R = [R; table(onAyarAd(m), mm(1), mm(2), mm(3), sum(yh < 0), sure, ...
                 'VariableNames', {'OnAyar', 'Dogrulama_RMSE', 'Dogrulama_MAE', 'Dogrulama_R2', ...
                                   'NegatifTahmin', 'Sure_s'})]; %#ok<AGROW>
            fprintf('   %s – %-26s | doğrulama RMSE = %.4f mmol/g | %.1f s\n', g, onAyarAd(m), mm(1), sure);
        end
        R = sortrows(R, 'Dogrulama_RMSE');
        writetable(R, mofYol("ADIM8_RL_onayarlar_" + g + ".csv"));
        fprintf('\n=== 8.2K %s – ön ayarlar (5. kat MOF doğrulamasına göre sıralı) ===\n', g);
        disp(R);
        iEn = find(onAyarAd == R.OnAyar(1));
        enMdl = mdller{iEn};
        tm = struct('predictFcn', @(T) predict(enMdl, T{:, sel}), ...
                    'Model', enMdl, 'OnAyar', R.OnAyar(1));
        assignin('base', "trainedModel_" + g, tm);
        gazVeri.(g).adim8.onAyarlar = R;
        fprintf('trainedModel_%s = %s\n', g, R.OnAyar(1));
    end
end

%% 8.3 Dışa aktarılan modeli değerlendirme
% TEORİ: App'in dışa aktardığı yapı (trainedModel) içinde predictFcn vardır;
% tabloyu verip tahmin alırız. Model App'te yalnızca %80'lik eğitim
% kısmının 4/5'i ile (1–4. katlar) eğitildi; bu yüzden ADIM 5 bestModel'e
% göre biraz daha az veri gördü. Karşılaştırma testData üzerinde, bir kez.
%
% Copilot: "For each gas, if trainedModel_<gas> exists in the workspace,
% compute RMSE, MAE and R² on the MOF-based validation table and on testData,
% add a row to the step-5 benchmarkTable, and draw a parity plot."
%
% BEKLENEN ÇIKTI: Gaz başına doğrulama ve test metrikleri, güncellenmiş
% benchmarkTable ve Grafikler\ADIM8_parity_<gaz>.png. trainedModel yoksa
% "trainedModel_<gaz> bulunamadı – önce 8.2" uyarısı.

for g = gazlar
    ad = "trainedModel_" + g;
    if ~evalin('base', sprintf('exist(''%s'', ''var'')', ad))
        warning('%s bulunamadı – önce 8.2''deki App adımlarını yapın.', ad);
        continue
    end
    tm   = evalin('base', ad);
    G    = gazVeri.(g);
    sel  = cellstr(G.selectedFeatures);
    dogr = evalin('base', "RL_dogrulama_" + g);
    yv   = dogr.(targetVar);
    yvh  = tm.predictFcn(dogr(:, sel));
    yte  = G.testData.(targetVar);
    yth  = tm.predictFcn(G.testData(:, sel));
    Pte  = G.testMeta.P_bar;   pler = unique(Pte)';
    mv   = metrik(yv, yvh);   mt = metrik(yte, yth);
    r2P  = arrayfun(@(q) metrik(yte(Pte == q), yth(Pte == q)) * [0; 0; 1], pler);
    modelTuru = "App modeli";
    try
        modelTuru = string(class(tm.RegressionEnsemble));
    catch
    end

    S  = G.adim5.benchmarkTable;
    iB = find(startsWith(S.Model, "Baseline"));
    rmseB = S.CV_RMSE(iB);
    yeni = table("R8 Regression Learner (" + ad + ")", mv(1), mv(2), mv(3), mt(1), mt(2), mt(3), ...
                 r2P(1), r2P(end), sum(yth < 0), 100 * (rmseB - mv(1)) / rmseB, ...
        'VariableNames', S.Properties.VariableNames);
    S8 = [S; yeni];
    gazVeri.(g).adim8.benchmarkTable = S8;
    gazVeri.(g).adim8.model = tm;
    writetable(S8, mofYol("ADIM8_benchmarkTable_" + g + ".csv"));

    fprintf('\n=== 8.3 %s – Regression Learner modeli ===\n', g);
    fprintf('MOF bazlı doğrulama (5. kat): RMSE = %.4f | MAE = %.4f | R² = %.4f\n', mv);
    fprintf('testData                    : RMSE = %.4f | MAE = %.4f | R² = %.4f\n', mt);
    fprintf('ADIM 5 bestModel (%s) testData RMSE = %.4f mmol/g\n', S.Model(1), S.Test_RMSE(1));
    fprintf('NOT: Tablodaki CV_ sütunları bu satır için 5. kat doğrulamasıdır (5 katlı CV değil).\n');

    lim = [min(0, min([yte; yth])), max([yte; yth]) * 1.05];
    fig = figure('Name', "ADIM8_parity_" + g, 'Color', 'w', 'Position', [30 30 650 600]);
    gscatter(yte, yth, string(Pte) + " bar", [], '.', 10);
    hold on; plot(lim, lim, 'k--', 'HandleVisibility', 'off'); hold off
    xlim(lim); ylim(lim); axis square; grid on
    xlabel('Gerçek tutulan miktar (mmol/g)'); ylabel('Tahmin (mmol/g)');
    title(sprintf('%s – Regression Learner modeli (testData)\nRMSE = %.3f mmol/g, R² = %.3f', g, mt(1), mt(3)));
    legend('Location', 'northwest');
    kaydet(fig, "ADIM8_parity_" + g + ".png", ciktiKlasor);
end

%% 8.4 Kayıt
% BEKLENEN ÇIKTI: "MOF_ADIM8.mat kaydedildi."
save(mofYol('MOF_ADIM8.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold', ...
     'dogrulamaKati', '-v7.3');
fprintf('MOF_ADIM8.mat kaydedildi. Sıradaki adım: ADIM 9 (literatür kıyası).\n');

%% ======================================================================
% YEREL FONKSİYONLAR
% ======================================================================
function m = metrik(y, yhat)
% [RMSE, MAE, R²]
    e = y - yhat;
    m = [sqrt(mean(e.^2)), mean(abs(e)), 1 - sum(e.^2) / sum((y - mean(y)).^2)];
end

function kaydet(fig, dosyaAdi, klasor)
% Grafiği açık temada, eksen araç çubukları gizli, 300 dpi .png olarak kaydeder.
    try
        theme(fig, 'light');
    catch
    end
    eksenler = findall(fig, 'Type', 'axes');
    for k = 1:numel(eksenler)
        try
            eksenler(k).Toolbar.Visible = 'off';
        catch
        end
    end
    set(fig, 'Color', 'w');           % figür zemini beyaz
    drawnow;
    exportgraphics(fig, mofYol(dosyaAdi), 'Resolution', 300, 'BackgroundColor', 'white');
end
