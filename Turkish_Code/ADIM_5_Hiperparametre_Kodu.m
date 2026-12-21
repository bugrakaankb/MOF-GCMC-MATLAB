%% MOF GAZ ADSORPSİYONU – ADIM 5: HİPERPARAMETRE OPTİMİZASYONU (BAYES)
% Ders    : Kimya Mühendisliğinde Yapay Zeka
% Ön koşul: MOF_Projesi_ADIM4_v2.m çalıştırıldı ve MOF_ADIM4.mat oluştu.
% Çıktı   : Her gaz için ayarlanmış (tuned) RF, LSBoost ve YSA modelleri,
%           ADIM 4 (varsayılan ayar) ile karşılaştırmalı benchmarkTable,
%           bestModel, grafikler (Grafikler\ADIM5_*.png), MOF_ADIM5.mat
%
% İÇİNDEKİLER
%   5.0 Veriyi yükle, parametreler, aranacak modeller
%   5.1 Bayes optimizasyonu (bayesopt) – amaç: MOF bazlı 5 katlı CV RMSE
%   5.2 En iyi ayarla tüm trainData'da yeniden eğitme, test bir kez
%   5.3 benchmarkTable: varsayılan (ADIM 4) ve ayarlı modeller
%   5.4 Grafikler: yakınsama eğrileri, CV karşılaştırması, parity
%   5.5 Gazlar arası özet, bestModel ve kayıt
%
% NEDEN BU ÜÇ MODEL? ADIM 4'te iki gazda da en iyi sonuçları ağaç
% toplulukları verdi (CH4: LSBoost, CO2: Random Forest). YSA (trainnet)
% proje kuralı gereği zorunludur ve CO2'de negatif tahmin sorunu vardı.
% GPR (8 dk/değerlendirme) ve SVR, süre nedeniyle bu adımda ayarlanmaz;
% ADIM 4'teki varsayılan sonuçlarıyla tabloda kalır.
%
% ALTIN KURAL (Chapter 2): Hiperparametre ayarı YALNIZCA trainData üzerinde,
% ADIM 3–4 ile AYNI MOF bazlı katlarla yapılır. MATLAB'ın hazır
% 'OptimizeHyperparameters' seçeneği satırları rastgele böler; aynı MOF'un
% iki basınç satırı farklı katlara düşer ve CV skoru sızıntıyla iyimser
% çıkar. Bu yüzden bayesopt'u kendi MOF bazlı CV fonksiyonumuzla kullanıyoruz.
% testData yalnızca 5.2'de, seçilmiş ayarlarla BİR KEZ kullanılır.

%% 5.0 Veriyi yükle ve parametreler
% TEORİ: Hiperparametre (hyperparameter), modelin veriden öğrenmediği,
% bizim önceden seçtiğimiz ayardır (ör. ağaç sayısı, öğrenme hızı, nöron
% sayısı). Izgara araması (grid search) her kombinasyonu dener ve pahalıdır.
% Bayes optimizasyonu ise denenen noktalardan CV hatasının bir vekil
% (surrogate) modelini (Gauss süreci) kurar ve bir sonraki denemeyi
% "beklenen iyileşme" (expected improvement) en yüksek olan yere koyar.
% Böylece az denemeyle iyi bir ayara ulaşılır.
%
% Copilot: "Load gazVeri, hedef and kFold from MOF_ADIM4.mat if they are not
% in the workspace, check that bayesopt and trainnet exist, and set the number
% of Bayesian optimization evaluations for random forest, LSBoost and a
% trainnet neural network."
%
% BEKLENEN ÇIKTI: "MOF_ADIM4.mat yüklendi." ve deneme sayılarını veren satır.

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
if ~isfolder(veriKlasoru)
    error('Proje klasörü bulunamadı: %s', veriKlasoru);
end
cd(veriKlasoru);
yukle = ~exist('gazVeri', 'var');
if ~yukle
    fn = fieldnames(gazVeri);
    yukle = ~isfield(gazVeri.(fn{1}), 'adim4');
end
if yukle
    if ~isfile(mofYol('MOF_ADIM4.mat'))
        error('MOF_ADIM4.mat bulunamadı. Önce MOF_Projesi_ADIM4_v2.m dosyasını çalıştırın.');
    end
    load(mofYol('MOF_ADIM4.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold', ...
         'nlAdlari', 'ysaSab');
    fprintf('MOF_ADIM4.mat yüklendi.\n');
end
if ~exist('bayesopt', 'file'), error('bayesopt bulunamadı (Statistics and Machine Learning Toolbox).'); end
if ~exist('trainnet', 'file'), error('trainnet bulunamadı (Deep Learning Toolbox).'); end

gazlar      = string(fieldnames(gazVeri))';
targetVar   = char(hedef);
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)
araKlasor   = "ADIM5_ara";               % her (gaz, model) için ara kayıt
% if ~isfolder(araKlasor), mkdir(araKlasor); end   % (klasörleri artık mofYol oluşturur)

ayarModelleri = ["RF", "LSBoost", "YSA"];
ayarAdlari    = ["T3 Random Forest (ayarlı)", "T4 LSBoost (ayarlı)", "T6 YSA (ayarlı)"];
denemeSayisi  = struct('RF', 30, 'LSBoost', 30, 'YSA', 15);   % YSA: ~3 dk/deneme
rfAgac        = 300;                     % RF ağaç sayısı sabit (fazlası yalnızca yavaşlatır)

fprintf('Gazlar: %s | MOF bazlı %d katlı CV | deneme sayısı: RF %d, LSBoost %d, YSA %d\n', ...
        strjoin(gazlar, ', '), kFold, denemeSayisi.RF, denemeSayisi.LSBoost, denemeSayisi.YSA);

%% 5.1 Bayes optimizasyonu (her gaz, her model)
% TEORİ – aranan hiperparametreler ve fiziksel/istatistiksel anlamları:
%  RF     : MinLeafSize (yaprakta en az gözlem; büyük = daha pürüzsüz, az
%           ezber), NumVariablesToSample (her bölmede denenen değişken
%           sayısı; küçük = ağaçlar daha farklı, varyans daha düşük).
%  LSBoost: NumLearningCycles (ağaç sayısı), LearnRate (her ağacın katkısı;
%           küçük öğrenme hızı daha çok ağaç ister ama daha kararlıdır),
%           MaxNumSplits (ağaç derinliği = yakalanan etkileşim düzeyi),
%           MinLeafSize.
%  YSA    : iki gizli katmanın nöron sayısı, L2 cezası (ağırlık küçültme,
%           weight decay), başlangıç öğrenme hızı ve hedef dönüşümü:
%           'ham' ya da 'log' = log(1 + y). Log dönüşümde tahmin
%           exp(z) – 1 ile geri çevrilir ve hiçbir zaman –1'in altına inemez;
%           pratikte negatif tutulan miktar sorununu büyük ölçüde giderir
%           ve CO2'nin sağa çarpık dağılımını (EDA'da çarpıklık 6,4) dengeler.
%  Logaritmik ölçekte aranan aralıklar ('Transform','log'): değer
%  büyüklük mertebesi (order of magnitude) olarak önemliyse kullanılır.
%
% Copilot: "For each gas and for random forest, LSBoost and a trainnet
% network, run bayesopt with expected-improvement-plus, where the objective
% is the RMSE of out-of-fold predictions using the existing MOF-based folds
% of trainData only; save the best hyperparameters and the minimum objective
% trace after each model."
%
% BEKLENEN ÇIKTI: Her deneme için bayesopt'un tablo satırları (Iter, Eval
% result, Objective = CV RMSE mmol/g, süre ve hiperparametreler), her model
% sonunda "En iyi CV RMSE = ... | ayar: ..." satırı. Ara kayıtlar
% ADIM5_ara klasörüne yazılır; yeniden çalıştırınca biten modeller atlanır.

for g = gazlar
    G     = gazVeri.(g);
    sel   = cellstr(G.selectedFeatures);
    Xtr   = G.trainData{:, sel};    ytr = G.trainData.(targetVar);
    mofTr = string(G.trainMeta.MOF_ID);
    fold  = G.fold;
    p     = numel(sel);
    fprintf('\n=== 5.1 %s – %d girdi, %d eğitim satırı ===\n', g, p, numel(ytr));

    for t = ayarModelleri
        araDosya = mofYol(fullfile(araKlasor, sprintf('%s_%s.mat', g, t)));
        if isfile(araDosya)
            R = load(araDosya, 'enIyiAyar', 'enIyiCV', 'iz', 'sureOpt');
            gazVeri.(g).adim5.(t) = R;
            fprintf('%-8s | ara kayıttan yüklendi | en iyi CV RMSE = %.4f mmol/g\n', t, R.enIyiCV);
            continue
        end

        switch t
            case "RF"
                degiskenler = [ ...
                    optimizableVariable('MinLeafSize', [1 50], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('NumVariablesToSample', [1 p], 'Type', 'integer')];
            case "LSBoost"
                degiskenler = [ ...
                    optimizableVariable('NumLearningCycles', [100 1500], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('LearnRate', [0.01 0.3], 'Transform', 'log'), ...
                    optimizableVariable('MaxNumSplits', [5 200], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('MinLeafSize', [1 50], 'Type', 'integer', 'Transform', 'log')];
            case "YSA"
                degiskenler = [ ...
                    optimizableVariable('Gizli1', [16 256], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('Gizli2', [8 128], 'Type', 'integer', 'Transform', 'log'), ...
                    optimizableVariable('L2', [1e-6 1e-2], 'Transform', 'log'), ...
                    optimizableVariable('OgrenmeHizi', [1e-4 1e-2], 'Transform', 'log'), ...
                    optimizableVariable('Hedef', {'ham', 'log'}, 'Type', 'categorical')];
        end

        amac = @(prm) cvSkor(kurucu(t, prm, rfAgac, ysaSab), Xtr, ytr, mofTr, fold);
        rng(42);
        tic;
        sonuc = bayesopt(amac, degiskenler, ...
            'MaxObjectiveEvaluations', denemeSayisi.(t), ...
            'AcquisitionFunctionName', 'expected-improvement-plus', ...
            'IsObjectiveDeterministic', true, ...          % her değerlendirmede rng(42) sabit
            'UseParallel', false, 'PlotFcn', [], 'Verbose', 1);
        sureOpt   = toc;
        enIyiAyar = sonuc.XAtMinObjective;
        enIyiCV   = sonuc.MinObjective;
        iz        = sonuc.ObjectiveMinimumTrace;           % yakınsama eğrisi için
        save(araDosya, 'enIyiAyar', 'enIyiCV', 'iz', 'sureOpt');
        gazVeri.(g).adim5.(t) = struct('enIyiAyar', enIyiAyar, 'enIyiCV', enIyiCV, ...
                                       'iz', iz, 'sureOpt', sureOpt);
        fprintf('%-8s | En iyi CV RMSE = %.4f mmol/g | süre = %.0f s | ayar:\n', t, enIyiCV, sureOpt);
        disp(enIyiAyar);
    end
end

%% 5.2 En iyi ayarla yeniden eğitme ve test (bir kez)
% TEORİ: Bayes optimizasyonunun bulduğu en iyi CV skoru biraz iyimserdir:
% 30 ayar içinden "en şanslısını" seçtik (seçim yanlılığı, selection bias).
% Bu nedenle en iyi ayarla (1) aynı katlarla OOF tahminleri yeniden alınır
% (benchmarkTable'daki CV sütunları için) ve (2) model TÜM trainData ile
% eğitilip testData'yı yalnızca bir kez tahmin eder. Gerçek genelleme
% performansının dürüst ölçüsü bu test sonucudur.
%
% Copilot: "Refit each tuned model with its best hyperparameters, compute
% out-of-fold predictions with the same MOF folds, then train on all of
% trainData and predict testData once."
%
% BEKLENEN ÇIKTI: Her gaz ve model için "CV RMSE = ... | Test RMSE = ..."
% satırı (CV değeri 5.1'deki en iyi değerle aynı olmalı).

for g = gazlar
    G     = gazVeri.(g);
    sel   = cellstr(G.selectedFeatures);
    Xtr   = G.trainData{:, sel};    ytr = G.trainData.(targetVar);
    Xte   = G.testData{:, sel};     yte = G.testData.(targetVar);
    mofTr = string(G.trainMeta.MOF_ID);
    fold  = G.fold;
    nT    = numel(ayarModelleri);
    oof   = nan(numel(ytr), nT);   tst = nan(numel(yte), nT);
    modeller = cell(1, nT);
    fprintf('\n=== 5.2 %s – ayarlı modellerin yeniden eğitimi ===\n', g);
    for i = 1:nT
        t   = ayarModelleri(i);
        egt = kurucu(t, gazVeri.(g).adim5.(t).enIyiAyar, rfAgac, ysaSab);
        [~, oof(:, i)] = cvSkor(egt, Xtr, ytr, mofTr, fold);
        rng(42);
        mdl = egt(Xtr, ytr, mofTr);
        tst(:, i) = tahminEt(mdl, Xte);
        if isobject(mdl) && ismethod(mdl, 'compact'), mdl = compact(mdl); end
        modeller{i} = mdl;
        fprintf('%-28s | CV RMSE = %.4f | Test RMSE = %.4f mmol/g\n', ayarAdlari(i), ...
                sqrt(mean((oof(:, i) - ytr).^2)), sqrt(mean((tst(:, i) - yte).^2)));
    end
    gazVeri.(g).adim5.oof = oof;
    gazVeri.(g).adim5.test = tst;
    gazVeri.(g).adim5.modeller = modeller;
end

%% 5.3 benchmarkTable – varsayılan (ADIM 4) ve ayarlı modeller
% TEORİ: Tabloya ADIM 4'ün 6 varsayılan modeli, 3 ayarlı model ve ADIM 3
% doğrusal baseline birlikte konur. "Kazanç (%)" yine baseline'a göredir.
% Sıralama CV RMSE'ye göredir; bestModel bu sıralamanın ilk satırıdır.
%
% Copilot: "Combine the default step-4 models, the tuned models and the
% linear baseline into benchmarkTable with CV and test metrics, sort by CV
% RMSE and save as CSV."
%
% BEKLENEN ÇIKTI: Gaz başına 10 satırlık tablo ve "CV ile seçilen model".
% Karşılaştırma için ADIM 4 en iyileri: CH4 LSBoost 1,026; CO2 RF 0,436 mmol/g.

for g = gazlar
    G   = gazVeri.(g);
    A4  = G.adim4;   A5 = G.adim5;   B = G.adim3;
    ytr = G.trainData.(targetVar);   yte = G.testData.(targetVar);
    Pte = G.testMeta.P_bar;          pler = unique(Pte)';

    ak     = find(A4.aktif);
    mB     = find(modelAdlariA3(B) == B.enIyi);
    adlar  = [nlAdlari(ak) + " (varsayılan)", ayarAdlari, "Baseline: " + B.enIyi];
    oofHep = [A4.oof(:, ak), A5.oof, B.oof(:, mB)];
    tstHep = [A4.test(:, ak), A5.test, B.test(:, mB)];
    rmseB  = sqrt(mean((B.oof(:, mB) - ytr).^2));

    benchmarkTable = table();
    for m = 1:numel(adlar)
        cv = metrik(ytr, oofHep(:, m));
        te = metrik(yte, tstHep(:, m));
        r2P = arrayfun(@(q) metrik(yte(Pte == q), tstHep(Pte == q, m)) * [0; 0; 1], pler);
        benchmarkTable = [benchmarkTable; table(adlar(m), cv(1), cv(2), cv(3), te(1), te(2), te(3), ...
                      r2P(1), r2P(end), sum(tstHep(:, m) < 0), 100 * (rmseB - cv(1)) / rmseB, ...
             'VariableNames', {'Model', 'CV_RMSE', 'CV_MAE', 'CV_R2', 'Test_RMSE', 'Test_MAE', ...
                               'Test_R2', 'Test_R2_dusukP', 'Test_R2_yuksekP', 'NegatifTahmin', ...
                               'Kazanc_yuzde'})]; %#ok<AGROW>
    end
    benchmarkTable = sortrows(benchmarkTable, 'CV_RMSE');
    gazVeri.(g).adim5.benchmarkTable = benchmarkTable;
    gazVeri.(g).adim5.adlar   = adlar;
    gazVeri.(g).adim5.testHep = tstHep;
    gazVeri.(g).adim5.enIyi   = benchmarkTable.Model(1);
    writetable(benchmarkTable, mofYol("ADIM5_benchmarkTable_" + g + ".csv"));

    % Ayarlanan hiperparametreleri de kaydet (sunum için)
    ayarTab = table();
    for t = ayarModelleri
        a = A5.(t).enIyiAyar;
        metin = strjoin(string(a.Properties.VariableNames) + " = " + ...
                        string(cellfun(@(v) char(string(v)), table2cell(a), 'UniformOutput', false)), ", ");
        ayarTab = [ayarTab; table(t, metin, A5.(t).enIyiCV, A5.(t).sureOpt, ...
                   'VariableNames', {'Model', 'EnIyiAyar', 'EnIyiCV_RMSE', 'OptSure_s'})]; %#ok<AGROW>
    end
    writetable(ayarTab, mofYol("ADIM5_hiperparametreler_" + g + ".csv"));

    fprintf('\n=== 5.3 %s – benchmarkTable (CV RMSE''ye göre sıralı) ===\n', g);
    disp(benchmarkTable);
    disp(ayarTab);
    fprintf('CV ile seçilen model: %s\n', benchmarkTable.Model(1));
end

%% 5.4 Grafikler
% TEORİ:
%  (a) Yakınsama (convergence) eğrisi: deneme sayısına karşı o ana kadarki
%      en iyi CV RMSE. Eğri erken düzleşiyorsa deneme sayısı yeterlidir.
%  (b) Varsayılan ve ayarlı modellerin CV RMSE çubuk grafiği.
%  (c) bestModel için test parity grafiği (basınca göre renkli).
%
% Copilot: "Plot the minimum objective trace of each tuned model, a grouped
% bar chart comparing default and tuned CV RMSE, and a parity plot of the
% best model on testData colored by pressure."
%
% BEKLENEN ÇIKTI: Grafikler klasöründe gaz başına 3 dosya:
% ADIM5_yakinsama_<gaz>.png, ADIM5_CV_karsilastirma_<gaz>.png, ADIM5_parity_<gaz>.png

for g = gazlar
    G  = gazVeri.(g);   A5 = G.adim5;   S = A5.benchmarkTable;
    yte = G.testData.(targetVar);
    Pts = string(G.testMeta.P_bar) + " bar";

    % (a) yakınsama
    fig = figure('Name', "ADIM5_yakinsama_" + g, 'Color', 'w', 'Position', [30 30 1300 400]);
    tl  = tiledlayout(fig, 1, numel(ayarModelleri), 'TileSpacing', 'compact');
    for i = 1:numel(ayarModelleri)
        nexttile(tl);
        iz = A5.(ayarModelleri(i)).iz;
        plot(1:numel(iz), iz, '-o', 'LineWidth', 1.2, 'MarkerSize', 4);
        xlabel('Deneme sayısı (–)'); ylabel('En iyi CV RMSE (mmol/g)');
        title(ayarAdlari(i)); grid on
    end
    title(tl, sprintf('%s – Bayes optimizasyonu yakınsama eğrileri (MOF bazlı CV)', g));
    kaydet(fig, "ADIM5_yakinsama_" + g + ".png", ciktiKlasor);

    % (b) varsayılan vs ayarlı
    cifte = ["N3 Random Forest", "N4 LSBoost", "N6 YSA (trainnet)"];
    V = nan(numel(cifte), 2);
    for i = 1:numel(cifte)
        V(i, 1) = S.CV_RMSE(S.Model == cifte(i) + " (varsayılan)");
        V(i, 2) = S.CV_RMSE(S.Model == ayarAdlari(i));
    end
    fig = figure('Name', "ADIM5_CV_" + g, 'Color', 'w', 'Position', [30 30 800 450]);
    b = bar(categorical(["Random Forest", "LSBoost", "YSA (trainnet)"]), V);
    legend(b, {'Varsayılan (ADIM 4)', 'Ayarlı (ADIM 5)'}, 'Location', 'northeast');
    iB = startsWith(S.Model, "Baseline");
    yline(S.CV_RMSE(iB), 'k--', 'doğrusal baseline', 'HandleVisibility', 'off');
    ylabel('CV RMSE (mmol/g)');
    title(sprintf('%s – hiperparametre ayarının etkisi (küçük = iyi)', g)); grid on
    kaydet(fig, "ADIM5_CV_karsilastirma_" + g + ".png", ciktiKlasor);

    % (c) bestModel parity
    m  = find(A5.adlar == A5.enIyi);
    yh = A5.testHep(:, m);
    te = metrik(yte, yh);
    lim = [0, max([yte; yh]) * 1.05];
    fig = figure('Name', "ADIM5_parity_" + g, 'Color', 'w', 'Position', [30 30 650 600]);
    gscatter(yte, yh, Pts, [], '.', 10);
    hold on; plot(lim, lim, 'k--', 'HandleVisibility', 'off'); hold off
    xlim(lim); ylim([min(0, min(yh)), lim(2)]); axis square; grid on
    xlabel('Gerçek tutulan miktar (mmol/g)'); ylabel('Tahmin (mmol/g)');
    title(sprintf('%s – bestModel: %s\nTest RMSE = %.3f mmol/g, R² = %.3f', g, A5.enIyi, te(1), te(3)), ...
          'Interpreter', 'none');
    legend('Location', 'northwest');
    kaydet(fig, "ADIM5_parity_" + g + ".png", ciktiKlasor);
end

%% 5.5 Gazlar arası özet, bestModel ve kayıt
% Copilot: "Print the CV-selected model of each gas with its CV and test
% metrics next to the step-4 best and the linear baseline, put benchmarkTable
% and bestModel of the active gas into the workspace and save MOF_ADIM5.mat."
%
% BEKLENEN ÇIKTI: Gaz başına bir satırlık özet, "bestModel (CH4): ..." ve
% "MOF_ADIM5.mat kaydedildi."

ozet = table();
for g = gazlar
    A4 = gazVeri.(g).adim4;   A5 = gazVeri.(g).adim5;   S = A5.benchmarkTable;
    iB = find(startsWith(S.Model, "Baseline"));
    % bestModel nesnesi
    iT = find(ayarAdlari == S.Model(1));
    iN = find(nlAdlari + " (varsayılan)" == S.Model(1));
    if ~isempty(iT)
        gazVeri.(g).adim5.bestModel = A5.modeller{iT};
    elseif ~isempty(iN)
        gazVeri.(g).adim5.bestModel = A4.modeller{iN};
    else
        gazVeri.(g).adim5.bestModel = S.Model(1);          % ADIM 3 doğrusal modeli
    end
    S4 = A4.benchmarkTable;
    ozet = [ozet; table(g, S.Model(1), S.CV_RMSE(1), S.Test_RMSE(1), S.Test_R2(1), ...
                        S.Test_R2_dusukP(1), S.Test_R2_yuksekP(1), S.NegatifTahmin(1), ...
                        S4.Model(1), S4.CV_RMSE(1), S.CV_RMSE(iB), S.Kazanc_yuzde(1), ...
            'VariableNames', {'Gaz', 'EnIyiModel', 'CV_RMSE', 'Test_RMSE', 'Test_R2', ...
                              'Test_R2_dusukP', 'Test_R2_yuksekP', 'NegatifTahmin', ...
                              'ADIM4_EnIyi', 'ADIM4_CV_RMSE', 'Baseline_CV_RMSE', 'Kazanc_yuzde'})]; %#ok<AGROW>
end
fprintf('\n=== 5.5 Gaz başına CV ile seçilen model ===\n');
disp(ozet);
writetable(ozet, mofYol("ADIM5_ozet.csv"));

aktifGaz         = "CH4";                                 % CO2 için burayı değiştirin
trainData        = gazVeri.(aktifGaz).trainData;
testData         = gazVeri.(aktifGaz).testData;
selectedFeatures = gazVeri.(aktifGaz).selectedFeatures;
benchmarkTable   = gazVeri.(aktifGaz).adim5.benchmarkTable;
bestModel        = gazVeri.(aktifGaz).adim5.bestModel;
fprintf('bestModel (%s): %s\n', aktifGaz, gazVeri.(aktifGaz).adim5.enIyi);

save(mofYol('MOF_ADIM5.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold', ...
     'nlAdlari', 'ysaSab', 'ayarModelleri', 'ayarAdlari', 'denemeSayisi', 'rfAgac', '-v7.3');
fprintf('MOF_ADIM5.mat kaydedildi. Sıradaki adım: ADIM 6 (model yorumlama / değişken önemi).\n');

%% ======================================================================
% YEREL FONKSİYONLAR
% ======================================================================
function f = kurucu(tur, prm, rfAgac, ysaSab)
% Hiperparametre satırından (bayesopt tablosu) bir eğitim fonksiyonu üretir.
% Tüm eğitim fonksiyonlarının imzası aynıdır: mdl = f(X, y, mof).
    switch tur
        case "RF"
            f = @(X, y, mof) fitrensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', rfAgac, ...
                    'Learners', templateTree('MinLeafSize', prm.MinLeafSize, ...
                    'NumVariablesToSample', prm.NumVariablesToSample));
        case "LSBoost"
            f = @(X, y, mof) fitrensemble(X, y, 'Method', 'LSBoost', ...
                    'NumLearningCycles', prm.NumLearningCycles, 'LearnRate', prm.LearnRate, ...
                    'Learners', templateTree('MaxNumSplits', prm.MaxNumSplits, ...
                    'MinLeafSize', prm.MinLeafSize));
        case "YSA"
            s = ysaSab;
            s.Gizli       = [prm.Gizli1, prm.Gizli2];
            s.L2          = prm.L2;
            s.OgrenmeHizi = prm.OgrenmeHizi;
            s.Hedef       = char(prm.Hedef);
            f = @(X, y, mof) egitYSA(X, y, mof, s);
        otherwise
            error('Bilinmeyen model türü: %s', tur);
    end
end

function [rmse, oof] = cvSkor(egit, X, y, mof, fold)
% MOF bazlı katlarla out-of-fold (OOF) tahmin ve CV RMSE.
% Her katta rng(42): aynı ayar her zaman aynı skoru verir (deterministik amaç).
    oof = nan(size(y));
    for k = unique(fold(:))'
        te  = fold == k;
        rng(42);
        mdl = egit(X(~te, :), y(~te), mof(~te));
        oof(te) = tahminEt(mdl, X(te, :));
    end
    rmse = sqrt(mean((oof - y).^2));
end

function mdl = egitYSA(X, y, mof, s)
% trainnet ile ileri beslemeli ağ. Doğrulama seti eğitim MOF'larından MOF
% bazında ayrılır. Hedef dönüşümü (s.Hedef): 'ham' veya 'log' = log(1 + y).
    if ~isfield(s, 'Hedef'), s.Hedef = 'ham'; end
    mofU   = unique(mof);
    nVal   = max(1, round(s.DogrulamaOrani * numel(mofU)));
    valMOF = mofU(randperm(numel(mofU), nVal));
    va     = ismember(mof, valMOF);

    if strcmp(s.Hedef, 'log'), yd = log1p(max(y, 0)); else, yd = y; end
    yMu = mean(yd(~va));   ySd = std(yd(~va));            % yalnızca eğitim kısmından
    Xt  = X(~va, :);       yt  = (yd(~va) - yMu) / ySd;
    Xv  = X(va, :);        yv  = (yd(va)  - yMu) / ySd;

    katmanlar = featureInputLayer(size(X, 2), 'Normalization', 'none');
    for h = s.Gizli
        katmanlar = [katmanlar; fullyConnectedLayer(h); reluLayer]; %#ok<AGROW>
    end
    katmanlar = [katmanlar; fullyConnectedLayer(1)];

    secenek = trainingOptions('adam', ...
        'MaxEpochs', s.MaxEpoch, 'MiniBatchSize', s.MiniBatch, ...
        'InitialLearnRate', s.OgrenmeHizi, 'L2Regularization', s.L2, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {Xv, yv}, ...
        'ValidationFrequency', max(1, floor(size(Xt, 1) / s.MiniBatch)), ...
        'ValidationPatience', s.Sabir, ...
        'Verbose', false, 'Plots', 'none');
    try
        secenek.OutputNetwork = 'best-validation';
    catch
        secenek.OutputNetwork = 'best-validation-loss';
    end
    net = trainnet(Xt, yt, katmanlar, 'mse', secenek);
    mdl = struct('tur', 'YSA', 'net', net, 'yMu', yMu, 'ySd', ySd, 'hedef', s.Hedef);
end

function yhat = tahminEt(mdl, X)
% Ortak tahmin: YSA yapısı ise ağı çalıştırır, ölçeği ve log dönüşümünü geri
% alır; değilse predict kullanır.
    if isstruct(mdl) && isfield(mdl, 'tur') && strcmp(mdl.tur, 'YSA')
        try
            z = minibatchpredict(mdl.net, X);
        catch
            z = predict(mdl.net, X);
        end
        if isa(z, 'dlarray'), z = extractdata(z); end
        yhat = double(z(:)) * mdl.ySd + mdl.yMu;
        if isfield(mdl, 'hedef') && strcmp(mdl.hedef, 'log')
            yhat = expm1(yhat);
        end
    else
        yhat = predict(mdl, X);
    end
end

function ad = modelAdlariA3(B)
    ad = ["M1 MLR", "M2 MLR+P etkileşim", "M3 Ridge", "M4 Lasso", "M5 MLR+P (log hedef)"];
    assert(size(B.oof, 2) == numel(ad), 'ADIM 3 model sayısı beklenenden farklı.');
end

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
