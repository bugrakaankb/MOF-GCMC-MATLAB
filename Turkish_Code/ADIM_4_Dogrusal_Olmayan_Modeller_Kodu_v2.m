%% MOF GAZ ADSORPSİYONU – ADIM 4: DOĞRUSAL OLMAYAN MODELLER + YAPAY SİNİR AĞI (v2)
% Ders    : Kimya Mühendisliğinde Yapay Zeka
% Ön koşul: MOF_Projesi_ADIM3.m çalıştırıldı ve MOF_ADIM3.mat oluştu.
% Çıktı   : Her gaz için 6 doğrusal olmayan modelin CV ve test sonuçları
%           (benchmarkTable), ADIM 3 baseline ile karşılaştırma, bestModel,
%           grafikler (Grafikler\ADIM4_*.png), MOF_ADIM4.mat
%
% v1'E GÖRE DEĞİŞİKLİKLER (ADIM 4 kontrolünden sonra):
%   1) N6 Yapay sinir ağı (YSA, artificial neural network) eklendi:
%      Deep Learning Toolbox, trainnet. Erken durdurma (early stopping) için
%      doğrulama (validation) seti, her katın EĞİTİM MOF'larından MOF bazında
%      ayrılır -> testData'ya ve CV'nin dış katına dokunulmaz.
%   2) Sonuç tablosu Chapter 2 adıyla 'benchmarkTable', seçilen model
%      'bestModel' olarak çalışma alanına (workspace) verilir.
%   3) modelAktif anahtarı: uzun süren bir modeli (ör. GPR) kapatabilirsiniz.
%   4) Parity grafiği model sayısına göre kendini ayarlar.
%   5) Her bölüme "BEKLENEN ÇIKTI" notu eklendi.
%   ADIM4_ara klasöründeki CH4_N1–N4 kayıtları GEÇERLİDİR (modeller
%   değişmedi), yeniden hesaplanmaz. Hiçbir dosyayı silmenize gerek yok.
%
% İÇİNDEKİLER
%   4.0 Veriyi yükle, parametreler (ADIM 3 ile AYNI MOF bazlı 5 kat)
%   4.1 Modeller: N1 karar ağacı, N2 SVR (Gauss), N3 Random Forest,
%       N4 LSBoost, N5 GPR, N6 YSA (trainnet)
%   4.2 benchmarkTable (ADIM 3 baseline satırıyla birlikte)
%   4.3 Grafikler: CV RMSE karşılaştırması, parity, artık analizi
%   4.4 Gazlar arası özet, bestModel ve kayıt
%
% NOT: Hiperparametreler bu adımda makul VARSAYILAN değerlerde tutulur.
% Ayarlama (Bayes optimizasyonu) ADIM 5'in konusudur.
%
% ALTIN KURAL (Chapter 2): Model seçimi YALNIZCA trainData üzerinde CV ile;
% testData yalnızca raporlama için en sonda bir kez kullanılır.

%% 4.0 Veriyi yükle ve parametreler
% TEORİ: Adil karşılaştırma için ADIM 3'teki doğrusal modellerle AYNI
% girdiler (selectedFeatures), AYNI eğitim/test bölmesi ve AYNI CV katları
% (gazVeri.(g).fold) kullanılır. Böylece fark yalnızca modelden gelir.
%
% Copilot: "Load gazVeri, hedef and kFold from MOF_ADIM3.mat if they are not
% in the workspace, check that the Deep Learning Toolbox function trainnet
% exists, and define default settings for tree, SVR, random forest, LSBoost,
% GPR and a two-hidden-layer neural network."
%
% BEKLENEN ÇIKTI: "MOF_ADIM3.mat yüklendi." ve gaz/model listesini veren
% tek satır. trainnet bulunamazsa anlaşılır bir hata mesajı.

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
    yukle = ~isfield(gazVeri.(fn{1}), 'adim3');
end
if yukle
    if ~isfile(mofYol('MOF_ADIM3.mat'))
        error('MOF_ADIM3.mat bulunamadı. Önce MOF_Projesi_ADIM3.m dosyasını çalıştırın.');
    end
    load(mofYol('MOF_ADIM3.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold');
    fprintf('MOF_ADIM3.mat yüklendi.\n');
end
gazlar     = string(fieldnames(gazVeri))';
targetVar   = char(hedef);
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)

nlAdlari   = ["N1 Karar ağacı", "N2 SVR (Gauss)", "N3 Random Forest", ...
              "N4 LSBoost", "N5 GPR", "N6 YSA (trainnet)"];
% Uzun süren bir modeli kapatmak için ilgili elemanı false yapın.
% Ör. GPR saatlerce sürerse: modelAktif(5) = false;
modelAktif = true(1, numel(nlAdlari));
if modelAktif(6) && ~exist('trainnet', 'file')
    error(['trainnet bulunamadı. Deep Learning Toolbox kurulu olmalı ve MATLAB ' ...
           'R2023b veya sonrası gerekir (ver komutuyla kontrol edin).']);
end

% ---- Varsayılan hiperparametreler (ADIM 5'te ayarlanacak) ----
agacSab  = struct('MinLeafSize', 10);                       % tek ağaç: aşırı öğrenmeyi sınırla
rfSab    = struct('Agac', 300, 'MinLeafSize', 3);           % 300 ağaç, her bölmede p/3 değişken
boostSab = struct('Agac', 400, 'LearnRate', 0.05, 'MaxNumSplits', 30);
gprSab   = struct('ActiveSetSize', 1000, 'MaxIter', 150);   % parametre kestirimi 1000 noktalık
                                                            % alt kümede, en fazla 150 iterasyon
ysaSab   = struct('Gizli', [64 32], ...                     % 2 gizli katman: 64 ve 32 nöron
                  'MaxEpoch', 200, 'MiniBatch', 128, ...
                  'OgrenmeHizi', 1e-3, 'L2', 1e-4, ...      % Adam + ağırlık cezası (L2)
                  'Sabir', 15, ...                          % 15 doğrulama kontrolü iyileşme yoksa dur
                  'DogrulamaOrani', 0.10);                  % eğitim MOF'larının %10'u doğrulama

fprintf('Gazlar: %s | %d katlı MOF bazlı CV | aktif modeller: %s\n', ...
        strjoin(gazlar, ', '), kFold, strjoin(nlAdlari(modelAktif), ' / '));

%% 4.1 Modellerin kurulması (her gaz için)
% TEORİ:
%  N1 Karar ağacı : Girdi uzayını eksenlere paralel bölgelere ayırıp her
%                   bölgede sabit tahmin verir. Eşik etkilerini (ör. "gözenek
%                   çapı X Å'dan küçükse") kendiliğinden yakalar; ama tek
%                   ağaç yüksek varyanslıdır ve basamaklı tahmin verir.
%  N2 SVR         : ε-duyarsız kayıp + Gauss (RBF) çekirdek; pürüzsüz,
%                   doğrusal olmayan bir yüzey öğrenir.
%  N3 Random Forest: Bootstrap örnekleri + her bölmede rastgele değişken alt
%                   kümesi; çok ağacın ortalaması varyansı düşürür (bagging).
%  N4 LSBoost     : Sığ ağaçlar sırayla eklenir, her biri öncekilerin
%                   artıklarını (residual) öğrenir (gradyan artırma, boosting).
%  N5 GPR         : Gauss süreci regresyonu (Gaussian process regression);
%                   her girdiye ayrı uzunluk ölçeği öğrenen ARD çekirdek.
%  N6 YSA         : İleri beslemeli (feedforward) ağ: girdi -> 64 ReLU ->
%                   32 ReLU -> 1 çıktı. Ağırlıklar Adam ile ortalama kare
%                   hata (MSE) küçültülerek öğrenilir. Hedef, katın eğitim
%                   kısmının ortalama/std'si ile ölçeklenir (yalnızca eğitim
%                   -> sızıntı yok). Erken durdurma: doğrulama hatası 15
%                   kontrol boyunca düşmezse eğitim durur ve en iyi
%                   doğrulama ağırlıkları alınır (aşırı öğrenmeye, overfitting,
%                   karşı). Doğrulama MOF'ları katın EĞİTİM MOF'larından,
%                   MOF bazında seçilir: aynı MOF'un iki basıncı ayrılmaz.
%
% Copilot: "For each gas, using the selected features and the same MOF-based
% folds as in step 3, compute out-of-fold predictions and training time for a
% regression tree, Gaussian SVR, bagged trees, LSBoost, an ARD GPR and a
% trainnet feedforward network with MOF-grouped early-stopping validation,
% then refit each model on all training data and predict the test set."
%
% BEKLENEN ÇIKTI: Her model için "kat k/5 bitti" satırları ve sonunda
% "CV RMSE = ... mmol/g | süre = ... s | kaydedildi". CH4_N1–N4 "ara
% kayıttan yüklendi" diye geçer. Sayıları siz çalıştırınca göreceğiz.

egitFn = { ...
    @(X, y, mof) fitrtree(X, y, 'MinLeafSize', agacSab.MinLeafSize), ...
    @(X, y, mof) fitrsvm(X, y, 'KernelFunction', 'gaussian', 'KernelScale', 'auto', ...
                    'Standardize', false, 'Epsilon', iqr(y) / 13.49 / 2), ...
    @(X, y, mof) fitrensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', rfSab.Agac, ...
                    'Learners', templateTree('MinLeafSize', rfSab.MinLeafSize, ...
                    'NumVariablesToSample', max(1, round(size(X, 2) / 3)))), ...
    @(X, y, mof) fitrensemble(X, y, 'Method', 'LSBoost', 'NumLearningCycles', boostSab.Agac, ...
                    'LearnRate', boostSab.LearnRate, ...
                    'Learners', templateTree('MaxNumSplits', boostSab.MaxNumSplits)), ...
    @(X, y, mof) fitrgp(X, y, 'KernelFunction', 'ardsquaredexponential', ...
                    'Standardize', false, 'BasisFunction', 'constant', ...
                    'FitMethod', 'sd', 'ActiveSetSize', gprSab.ActiveSetSize, ...
                    'PredictMethod', 'exact', 'Optimizer', 'lbfgs', ...
                    'OptimizerOptions', statset('MaxIter', gprSab.MaxIter)), ...
    @(X, y, mof) egitYSA(X, y, mof, ysaSab) };

% ARA KAYIT: Her (gaz, model) sonucu ADIM4_ara klasörüne ayrı .mat olarak
% kaydedilir. Yeniden çalıştırınca biten modeller ATLANIR.
araKlasor = "ADIM4_ara";
% if ~isfolder(araKlasor), mkdir(araKlasor); end   % (klasörleri artık mofYol oluşturur)

for g = gazlar
    G    = gazVeri.(g);
    sel  = cellstr(G.selectedFeatures);
    Xtr  = G.trainData{:, sel};    ytr = G.trainData.(targetVar);
    Xte  = G.testData{:, sel};     yte = G.testData.(targetVar);
    mofTr = string(G.trainMeta.MOF_ID);
    fold = G.fold;
    nM   = numel(nlAdlari);

    oof = nan(numel(ytr), nM);   tst = nan(numel(yte), nM);
    sure = nan(1, nM);           modeller = cell(1, nM);
    fprintf('\n=== 4.1 %s – %d girdi, %d eğitim satırı ===\n', g, numel(sel), numel(ytr));
    for m = 1:nM
        if ~modelAktif(m)
            fprintf('%-18s | modelAktif = false -> atlandı\n', nlAdlari(m));
            continue
        end
        araDosya = mofYol(fullfile(araKlasor, sprintf('%s_N%d.mat', g, m)));
        if isfile(araDosya)                               % daha önce bitmiş -> yükle
            R = load(araDosya, 'oofM', 'tstM', 'sureM', 'mdlM');
            oof(:, m) = R.oofM;  tst(:, m) = R.tstM;  sure(m) = R.sureM;  modeller{m} = R.mdlM;
            fprintf('%-18s | ara kayıttan yüklendi | CV RMSE = %.4f mmol/g\n', ...
                    nlAdlari(m), sqrt(mean((oof(:, m) - ytr).^2)));
            continue
        end
        rng(42);                                          % rastgelelik (ensemble, GPR, YSA)
        tic;
        for k = unique(fold(:))'
            te  = fold == k;
            mdl = egitFn{m}(Xtr(~te, :), ytr(~te), mofTr(~te));
            oof(te, m) = tahminEt(mdl, Xtr(te, :));
            fprintf('   %s – %s: kat %d/%d bitti (%.0f s)\n', g, nlAdlari(m), k, kFold, toc);
        end
        rng(42);
        mdl = egitFn{m}(Xtr, ytr, mofTr);                 % tüm eğitim verisiyle son model
        tst(:, m)   = tahminEt(mdl, Xte);
        sure(m)     = toc;
        if isobject(mdl) && ismethod(mdl, 'compact')
            mdl = compact(mdl);                           % eğitim verisini modelden çıkar
        end
        modeller{m} = mdl;
        oofM = oof(:, m); tstM = tst(:, m); sureM = sure(m); mdlM = modeller{m}; %#ok<NASGU>
        save(araDosya, 'oofM', 'tstM', 'sureM', 'mdlM', '-v7.3');
        fprintf('%-18s | CV RMSE = %.4f mmol/g | süre (5 kat + son model) = %.1f s | kaydedildi\n', ...
                nlAdlari(m), sqrt(mean((oof(:, m) - ytr).^2)), sure(m));
    end

    gazVeri.(g).adim4 = struct('oof', oof, 'test', tst, 'sure', sure, ...
                               'modeller', {modeller}, 'girdiler', {sel}, ...
                               'aktif', modelAktif);
end

%% 4.2 benchmarkTable – karşılaştırma tablosu
% TEORİ: ADIM 3'te CV ile seçilen doğrusal baseline aynı tabloya eklenir.
% "Kazanç (%)" = (baseline CV RMSE – model CV RMSE) / baseline CV RMSE.
% Doğrusal olmayan bir model bu kazancı sağlamıyorsa karmaşıklığa değmez.
% Sıralama CV RMSE'ye göredir; test sütunları yalnızca rapor içindir. R²
% her basınçta ayrıca verilir (birleşik R² basınç farkından dolayı iyimser).
%
% Copilot: "Build benchmarkTable with CV and test RMSE, MAE and R², per-pressure
% test R², negative prediction count, training time and improvement over the
% CV-selected linear baseline from step 3; sort by CV RMSE and save as CSV."
%
% BEKLENEN ÇIKTI: Her gaz için en fazla 7 satırlık tablo (6 model +
% baseline) ve "CV ile seçilen model: ..." satırı. ADIM 3 baseline CV RMSE
% değerleri: CH4 1,352 mmol/g (M5), CO2 0,565 mmol/g (M3 Ridge).

for g = gazlar
    G   = gazVeri.(g);
    A   = G.adim4;
    B   = G.adim3;
    ytr = G.trainData.(targetVar);   yte = G.testData.(targetVar);
    Pte = G.testMeta.P_bar;          pler = unique(Pte)';

    ak      = find(A.aktif);
    mB      = find(modelAdlariA3(B) == B.enIyi);
    adlar   = [nlAdlari(ak), "Baseline: " + B.enIyi];
    oofHep  = [A.oof(:, ak), B.oof(:, mB)];
    tstHep  = [A.test(:, ak), B.test(:, mB)];
    sureHep = [A.sure(ak), NaN];
    rmseB   = sqrt(mean((B.oof(:, mB) - ytr).^2));

    benchmarkTable = table();
    for m = 1:numel(adlar)
        cv = metrik(ytr, oofHep(:, m));
        te = metrik(yte, tstHep(:, m));
        r2P = arrayfun(@(p) metrik(yte(Pte == p), tstHep(Pte == p, m)) * [0; 0; 1], pler);
        benchmarkTable = [benchmarkTable; table(adlar(m), cv(1), cv(2), cv(3), te(1), te(2), te(3), ...
                      r2P(1), r2P(end), sum(tstHep(:, m) < 0), 100 * (rmseB - cv(1)) / rmseB, sureHep(m), ...
             'VariableNames', {'Model', 'CV_RMSE', 'CV_MAE', 'CV_R2', 'Test_RMSE', 'Test_MAE', ...
                               'Test_R2', 'Test_R2_dusukP', 'Test_R2_yuksekP', 'NegatifTahmin', ...
                               'Kazanc_yuzde', 'Sure_s'})]; %#ok<AGROW>
    end
    benchmarkTable = sortrows(benchmarkTable, 'CV_RMSE');
    gazVeri.(g).adim4.benchmarkTable = benchmarkTable;
    gazVeri.(g).adim4.sonuc          = benchmarkTable;    % v1 ile uyum için
    gazVeri.(g).adim4.adlar          = adlar;
    gazVeri.(g).adim4.testHep        = tstHep;
    gazVeri.(g).adim4.enIyi          = benchmarkTable.Model(1);
    writetable(benchmarkTable, mofYol("ADIM4_benchmarkTable_" + g + ".csv"));

    fprintf('\n=== 4.2 %s – benchmarkTable (CV RMSE''ye göre sıralı) ===\n', g);
    fprintf('(düşük P = %g bar, yüksek P = %g bar; Kazanç = baseline''a göre CV RMSE azalması)\n', ...
            pler(1), pler(end));
    disp(benchmarkTable);
    fprintf('CV ile seçilen model: %s\n', benchmarkTable.Model(1));
end

%% 4.3 Grafikler
% TEORİ:
%  (a) CV RMSE çubuk grafiği: tüm modeller, baseline kesikli çizgiyle.
%  (b) Parity (test): doğrusal olmayan modeller + baseline, basınca göre renkli.
%  (c) Artık analizi (CV ile seçilen model): ADIM 3'teki huni/eğri
%      desenlerinin kaybolup kaybolmadığına bakılır.
%
% Copilot: "For each gas draw a bar chart of CV RMSE of all models with a
% dashed line at the baseline, parity plots of the test set colored by
% pressure, and a residual analysis panel for the best model."
%
% BEKLENEN ÇIKTI: Grafikler klasöründe gaz başına 3 dosya:
% ADIM4_CV_karsilastirma_<gaz>.png, ADIM4_parity_<gaz>.png, ADIM4_artik_<gaz>.png

for g = gazlar
    G     = gazVeri.(g);
    A     = G.adim4;
    S     = A.benchmarkTable;
    yte   = G.testData.(targetVar);
    Pts   = string(G.testMeta.P_bar) + " bar";
    Pte   = categorical(G.testMeta.P_bar);
    adlar = A.adlar;
    tstHep = A.testHep;

    % (a) CV RMSE karşılaştırması
    fig = figure('Name', "ADIM4_CV_" + g, 'Color', 'w', 'Position', [30 30 900 450]);
    Sb  = flipud(S);
    renk = repmat([0.20 0.45 0.70], height(Sb), 1);
    renk(startsWith(Sb.Model, "Baseline"), :) = repmat([0.6 0.6 0.6], sum(startsWith(Sb.Model, "Baseline")), 1);
    b = barh(Sb.CV_RMSE, 'FaceColor', 'flat', 'EdgeColor', 'none');
    b.CData = renk;
    yticks(1:height(Sb)); yticklabels(Sb.Model);
    xline(S.CV_RMSE(startsWith(S.Model, "Baseline")), 'k--', 'doğrusal baseline', 'LabelVerticalAlignment', 'bottom');
    for k = 1:height(Sb)
        text(Sb.CV_RMSE(k), k, sprintf('  %.3f', Sb.CV_RMSE(k)), 'VerticalAlignment', 'middle', 'FontSize', 9);
    end
    xlim([0, max(Sb.CV_RMSE) * 1.2]);
    set(gca, 'TickLabelInterpreter', 'none', 'Box', 'off', 'TickDir', 'out');
    xlabel('CV RMSE (mmol/g)');
    title(sprintf('%s – MOF bazlı %d katlı CV hatası (küçük = iyi)', g, kFold));
    grid on
    kaydet(fig, "ADIM4_CV_karsilastirma_" + g + ".png", ciktiKlasor);

    % (b) Parity
    nT  = numel(adlar);
    fig = figure('Name', "ADIM4_parity_" + g, 'Color', 'w', 'Position', [30 30 1500 800]);
    tl  = tiledlayout(fig, 2, ceil(nT / 2), 'TileSpacing', 'compact');
    lim = [0, max([yte; tstHep(:)]) * 1.05];
    for m = 1:nT
        nexttile(tl);
        gscatter(yte, tstHep(:, m), Pts, [], '.', 8);
        hold on; plot(lim, lim, 'k--', 'LineWidth', 1, 'HandleVisibility', 'off'); hold off
        xlim(lim); ylim([min(0, min(tstHep(:, m))), lim(2)]);
        te = metrik(yte, tstHep(:, m));
        title(sprintf('%s\nTest RMSE = %.3f mmol/g, R² = %.3f', adlar(m), te(1), te(3)), 'Interpreter', 'none');
        xlabel('Gerçek tutulan miktar (mmol/g)'); ylabel('Tahmin (mmol/g)');
        legend('Location', 'northwest'); grid on; axis square
    end
    title(tl, sprintf('%s – doğrusal olmayan modeller + YSA, testData parity grafikleri', g));
    kaydet(fig, "ADIM4_parity_" + g + ".png", ciktiKlasor);

    % (c) Artık analizi – CV ile seçilen model
    m   = find(adlar == A.enIyi);
    yh  = tstHep(:, m);
    art = yte - yh;
    fig = figure('Name', "ADIM4_artik_" + g, 'Color', 'w', 'Position', [30 30 1200 800]);
    tl  = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact');
    nexttile(tl);
    gscatter(yh, art, Pts, [], '.', 8); yline(0, 'k--', 'HandleVisibility', 'off');
    xlabel('Tahmin (mmol/g)'); ylabel('Artık = gerçek – tahmin (mmol/g)');
    title('Artık – tahmin'); grid on
    nexttile(tl);
    histogram(art, 50); xlabel('Artık (mmol/g)'); ylabel('Frekans (adet)');
    title('Artık dağılımı'); grid on
    nexttile(tl);
    qqplot(art); title('Normal Q-Q grafiği'); grid on
    nexttile(tl);
    boxchart(Pte, art); yline(0, 'k--');
    xlabel('Basınç P (bar)'); ylabel('Artık (mmol/g)'); title('Basınca göre artık'); grid on
    title(tl, sprintf('%s – artık analizi: %s (testData)', g, A.enIyi));
    kaydet(fig, "ADIM4_artik_" + g + ".png", ciktiKlasor);
end

%% 4.4 Gazlar arası özet, bestModel ve kayıt
% TEORİ: Her gaz için CV RMSE'si en düşük model 'bestModel' olur (Chapter 2).
% Baseline kazanırsa bestModel doğrusal modeldir; o durumda doğrusal olmayan
% modellerin karmaşıklığa değmediği sonucuna varılır.
%
% Copilot: "Print the CV-selected model of each gas next to its linear
% baseline, put benchmarkTable and bestModel of the active gas into the
% workspace and save gazVeri to MOF_ADIM4.mat."
%
% BEKLENEN ÇIKTI: Gaz başına bir satırlık özet tablo, "bestModel (CH4): ..."
% satırı ve "MOF_ADIM4.mat kaydedildi."

ozet = table();
for g = gazlar
    A  = gazVeri.(g).adim4;
    S  = A.benchmarkTable;
    iB = find(startsWith(S.Model, "Baseline"));
    % bestModel: kazanan doğrusal olmayan modelin nesnesi; baseline kazanırsa adı
    iN = find(nlAdlari == S.Model(1));
    if isempty(iN)
        gazVeri.(g).adim4.bestModel = S.Model(1);         % ADIM 3 doğrusal modeli
    else
        gazVeri.(g).adim4.bestModel = A.modeller{iN};
    end
    ozet = [ozet; table(g, S.Model(1), S.CV_RMSE(1), S.Test_RMSE(1), S.Test_R2(1), ...
                        S.Test_R2_dusukP(1), S.Test_R2_yuksekP(1), S.CV_RMSE(iB), S.Test_R2(iB), S.Kazanc_yuzde(1), ...
            'VariableNames', {'Gaz', 'EnIyiModel', 'CV_RMSE', 'Test_RMSE', 'Test_R2', ...
                              'Test_R2_dusukP', 'Test_R2_yuksekP', 'Baseline_CV_RMSE', ...
                              'Baseline_Test_R2', 'Kazanc_yuzde'})]; %#ok<AGROW>
end
fprintf('\n=== 4.4 Gaz başına CV ile seçilen model ve doğrusal baseline ===\n');
disp(ozet);
writetable(ozet, mofYol("ADIM4_ozet.csv"));

aktifGaz         = "CH4";                                 % CO2 için burayı değiştirin
trainData        = gazVeri.(aktifGaz).trainData;
testData         = gazVeri.(aktifGaz).testData;
selectedFeatures = gazVeri.(aktifGaz).selectedFeatures;
benchmarkTable   = gazVeri.(aktifGaz).adim4.benchmarkTable;
bestModel        = gazVeri.(aktifGaz).adim4.bestModel;
fprintf('bestModel (%s): %s\n', aktifGaz, gazVeri.(aktifGaz).adim4.enIyi);

save(mofYol('MOF_ADIM4.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold', ...
     'nlAdlari', 'modelAktif', 'agacSab', 'rfSab', 'boostSab', 'gprSab', 'ysaSab', '-v7.3');
fprintf('MOF_ADIM4.mat kaydedildi. Sıradaki adım: ADIM 5 (hiperparametre optimizasyonu).\n');

%% ======================================================================
% YEREL FONKSİYONLAR
% ======================================================================
function mdl = egitYSA(X, y, mof, s)
% trainnet ile 2 gizli katmanlı ileri beslemeli ağ eğitir.
% Doğrulama seti: verilen (eğitim) MOF'larının s.DogrulamaOrani kadarı,
% MOF bazında. Hedef, yalnızca bu eğitim kısmının ortalama/std'si ile ölçeklenir.
    mofU  = unique(mof);
    nVal  = max(1, round(s.DogrulamaOrani * numel(mofU)));
    valMOF = mofU(randperm(numel(mofU), nVal));
    va    = ismember(mof, valMOF);

    yMu = mean(y(~va));   ySd = std(y(~va));              % hedef ölçekleme (sızıntısız)
    Xt  = X(~va, :);      yt  = (y(~va) - yMu) / ySd;
    Xv  = X(va, :);       yv  = (y(va)  - yMu) / ySd;

    katmanlar = featureInputLayer(size(X, 2), 'Normalization', 'none');   % girdiler zaten z-ölçekli
    for h = s.Gizli
        katmanlar = [katmanlar; fullyConnectedLayer(h); reluLayer]; %#ok<AGROW>
    end
    katmanlar = [katmanlar; fullyConnectedLayer(1)];

    secenek = trainingOptions('adam', ...
        'MaxEpochs', s.MaxEpoch, 'MiniBatchSize', s.MiniBatch, ...
        'InitialLearnRate', s.OgrenmeHizi, 'L2Regularization', s.L2, ...
        'Shuffle', 'every-epoch', ...
        'ValidationData', {Xv, yv}, ...
        'ValidationFrequency', max(1, floor(size(Xt, 1) / s.MiniBatch)), ...   % her epokta bir
        'ValidationPatience', s.Sabir, ...
        'Verbose', false, 'Plots', 'none');
    try
        secenek.OutputNetwork = 'best-validation';         % R2024a ve sonrası
    catch
        secenek.OutputNetwork = 'best-validation-loss';    % R2023b
    end

    net = trainnet(Xt, yt, katmanlar, 'mse', secenek);
    mdl = struct('tur', 'YSA', 'net', net, 'yMu', yMu, 'ySd', ySd);
end

function yhat = tahminEt(mdl, X)
% Tüm modeller için ortak tahmin: YSA yapısı ise ağı çalıştırıp ölçeği geri
% alır, değilse Statistics Toolbox'ın predict fonksiyonunu kullanır.
    if isstruct(mdl) && isfield(mdl, 'tur') && strcmp(mdl.tur, 'YSA')
        try
            z = minibatchpredict(mdl.net, X);              % R2024a ve sonrası
        catch
            z = predict(mdl.net, X);
        end
        yhat = double(extractdataIfNeeded(z)) * mdl.ySd + mdl.yMu;
        yhat = yhat(:);
    else
        yhat = predict(mdl, X);
    end
end

function z = extractdataIfNeeded(z)
    if isa(z, 'dlarray'), z = extractdata(z); end
end

function ad = modelAdlariA3(B)
% ADIM 3 model adlarını oof sütunlarının sırasıyla döndürür.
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
