%% MOF GAZ ADSORPSİYONU – ADIM 3: DOĞRUSAL TEMEL MODEL (BASELINE)
% Ders    : Kimya Mühendisliğinde Yapay Zeka
% Ön koşul: MOF_Projesi_ADIM2.m çalıştırıldı ve MOF_ADIM2.mat oluştu.
% Çıktı   : Her gaz için doğrusal modellerin çapraz doğrulama (CV) ve test
%           sonuçları, grafikler (Grafikler\ADIM3_*.png), MOF_ADIM3.mat
%
% İÇİNDEKİLER
%   3.0 Veriyi yükle, parametreler, MOF bazlı 5 katlı CV bölmesi
%   3.1 M1 – Çoklu doğrusal regresyon (MLR, Chapter 2 baseline)
%   3.2 M2 – MLR + basınç etkileşimi;  M5 – aynı model, log10(hedef)
%   3.3 M3 – Ridge, M4 – Lasso (λ, MOF bazlı CV ile seçilir)
%   3.4 Karşılaştırma tablosu (CV ile model seçimi, test bir kez raporlanır)
%   3.5 Grafikler: parity, artık analizi, λ eğrileri, Lasso katsayıları
%   3.6 Gazlar arası özet ve kayıt
%
% ALTIN KURAL (Chapter 2): Model ve hiperparametre (λ) seçimi YALNIZCA
% trainData üzerinde çapraz doğrulama ile yapılır. testData yalnızca en
% sonda, seçilmiş modelleri raporlamak için BİR KEZ kullanılır.

%% 3.0 Veriyi yükle ve parametreler
% TEORİ: Doğrusal model, sonraki doğrusal olmayan modellerin (ağaç, SVM,
% topluluk, GPR) "geçmesi gereken çıta"dır. Karmaşık bir model bu çıtayı
% belirgin şekilde aşmıyorsa karmaşıklığa değmez.
% CV bölmesi de ADIM 1B'deki gibi MOF BAZINDA yapılır: aynı MOF'un iki
% basınç satırı hep aynı katta (fold) kalır; aksi halde CV skoru sızıntı
% nedeniyle iyimser çıkar.
%
% Copilot: "Load gazVeri and hedef from MOF_ADIM2.mat, set rng(42), and
% assign every training MOF to one of 5 folds so that both pressure rows of
% a MOF are always in the same fold."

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
cd(veriKlasoru);
yukle = ~exist('gazVeri', 'var');
if ~yukle
    fn = fieldnames(gazVeri);
    yukle = ~isfield(gazVeri.(fn{1}), 'selectedFeatures');
end
if yukle
    load(mofYol('MOF_ADIM2.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim');
    fprintf('MOF_ADIM2.mat yüklendi.\n');
end
gazlar      = string(fieldnames(gazVeri))';
targetVar   = char(hedef);
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)

kFold       = 5;                          % MOF bazlı k-katlı CV
ridgeIzgara = logspace(-3, 5, 50);        % Ridge ceza katsayısı k
lassoIzgara = logspace(-5, 0, 50);        % Lasso λ
modelAdlari = ["M1 MLR", "M2 MLR+P etkileşim", "M3 Ridge", "M4 Lasso", "M5 MLR+P (log hedef)"];

fprintf('Gazlar: %s | %d katlı MOF bazlı CV | modeller: %s\n', ...
        strjoin(gazlar, ', '), kFold, strjoin(modelAdlari, ' / '));

for g = gazlar
    rng(42);                                              % her gaz için aynı katlar
    mofTr   = unique(gazVeri.(g).trainMeta.MOF_ID);
    foldMOF = mod(randperm(numel(mofTr)), kFold) + 1;     % her MOF'a bir kat numarası
    [~, loc] = ismember(gazVeri.(g).trainMeta.MOF_ID, mofTr);
    gazVeri.(g).fold = foldMOF(loc)';
    fprintf('%s: %d eğitim MOF''u -> kat başına ~%d MOF\n', g, numel(mofTr), round(numel(mofTr) / kFold));
end

%% 3.1 – 3.3 Modellerin kurulması (her gaz için)
% TEORİ:
%  M1 MLR      : y = b0 + Σ b_j x_j. Chapter 2'deki fitlm baseline.
%  M2 MLR+P    : y = b0 + Σ b_j x_j + Σ c_j (x_j · log10P). Basınç etkisi
%                her MOF için aynı değil: 65 bar'da gözenek HACMİ, 5,8 bar'da
%                yüzey alanı/kimya baskın. Etkileşim terimi her değişkenin
%                eğiminin basınca göre değişmesine izin verir (hâlâ doğrusal
%                regresyondur: katsayılara göre doğrusal).
%  M3 Ridge    : min ||y – Xb||² + k·||b||²  -> çoklu doğrusallıkta (CO2'de
%                VIF = 67) katsayıları küçültüp kararlı hale getirir.
%  M4 Lasso    : min (1/2n)||y – Xb||² + λ·||b||₁ -> bazı katsayıları tam 0
%                yapar, yani gömülü değişken seçimi yapar.
%  M5 log hedef: M2'yi log10(y) üzerinde kurup 10^ŷ ile geri dönüştürür.
%                Hedef sağa çarpık (CO2 çarpıklık 2,8) ve tutulan miktar
%                pozitif olmak zorunda; log modeli negatif tahmin üretemez.
% M3–M5 M2 ile aynı tasarım matrisini (ana etki + etkileşim) kullanır.
%
% Copilot: "For each gas build a main-effects design matrix and one with
% feature-by-log10P interactions, compute grouped 5-fold out-of-fold
% predictions for OLS, OLS with interactions, ridge and lasso over a lambda
% grid and OLS on log10 target, pick lambda with the lowest CV MSE, refit on
% all training data and predict the test set."

olsEgit   = @(X, y) [ones(size(X, 1), 1), X] \ y;
dogTahmin = @(b, X) [ones(size(X, 1), 1), X] * b;          % b: (p+1) x L
ridgeEgit = @(X, y) ridge(y, X, ridgeIzgara, 0);           % 0 -> orijinal ölçekte katsayı
lassoEgt  = @(X, y) lassoKatsayi(X, y, lassoIzgara);

for g = gazlar
    G   = gazVeri.(g);
    sel = string(G.selectedFeatures);
    ozl = sel(sel ~= "log10P");
    ytr = G.trainData.(targetVar);   yte = G.testData.(targetVar);
    fold = G.fold;

    [XtrA, adA] = tasarim(G.trainData, sel, ozl, false);   XteA = tasarim(G.testData, sel, ozl, false);
    [XtrE, adE] = tasarim(G.trainData, sel, ozl, true);    XteE = tasarim(G.testData, sel, ozl, true);

    % ---- M1: MLR (fitlm, yorum için) ----
    mdlMLR = fitlm(XtrA, ytr, 'VarNames', [cellstr(adA), {targetVar}]);
    oof    = zeros(numel(ytr), 5);
    tst    = zeros(numel(yte), 5);
    nKat   = zeros(1, 5);
    oof(:, 1) = oofTahmin(XtrA, ytr, fold, olsEgit, dogTahmin);
    tst(:, 1) = predict(mdlMLR, XteA);
    nKat(1)   = numel(adA);

    % ---- M2: MLR + basınç etkileşimi ----
    oof(:, 2) = oofTahmin(XtrE, ytr, fold, olsEgit, dogTahmin);
    bM2       = olsEgit(XtrE, ytr);
    tst(:, 2) = dogTahmin(bM2, XteE);
    nKat(2)   = numel(adE);

    % ---- M3: Ridge ----
    Yr        = oofTahmin(XtrE, ytr, fold, ridgeEgit, dogTahmin);
    rmseR     = sqrt(mean((Yr - ytr).^2, 1));
    [~, iR]   = min(rmseR);
    kBest     = ridgeIzgara(iR);
    bRidge    = ridge(ytr, XtrE, kBest, 0);
    oof(:, 3) = Yr(:, iR);
    tst(:, 3) = dogTahmin(bRidge, XteE);
    nKat(3)   = numel(adE);

    % ---- M4: Lasso ----
    Yl        = oofTahmin(XtrE, ytr, fold, lassoEgt, dogTahmin);
    rmseL     = sqrt(mean((Yl - ytr).^2, 1));
    [~, iL]   = min(rmseL);
    lBest     = lassoIzgara(iL);
    bLasso    = lassoKatsayi(XtrE, ytr, lBest);
    oof(:, 4) = Yl(:, iL);
    tst(:, 4) = dogTahmin(bLasso, XteE);
    nKat(4)   = nnz(bLasso(2:end));

    % ---- M5: M2 tasarımı, log10 hedef ----
    oof(:, 5) = 10.^oofTahmin(XtrE, log10(ytr), fold, olsEgit, dogTahmin);
    bM5       = olsEgit(XtrE, log10(ytr));
    tst(:, 5) = 10.^dogTahmin(bM5, XteE);
    nKat(5)   = numel(adE);

    gazVeri.(g).adim3 = struct('oof', oof, 'test', tst, 'nKatsayi', nKat, ...
        'adlarA', adA, 'adlarE', adE, 'mdlMLR', mdlMLR, 'bM2', bM2, 'bM5', bM5, ...
        'kBest', kBest, 'bRidge', bRidge, 'rmseRidgeCV', rmseR, ...
        'lBest', lBest, 'bLasso', bLasso, 'rmseLassoCV', rmseL);

    fprintf('\n=== 3.1–3.3 %s ===\n', g);
    fprintf('M1 MLR: %d girdi | düzeltilmiş R² (eğitim) = %.3f\n', numel(adA), mdlMLR.Rsquared.Adjusted);
    K = mdlMLR.Coefficients(2:end, :);
    K = sortrows(K, 'tStat', 'descend', 'ComparisonMethod', 'abs');
    fprintf('M1 – |t| değeri en büyük 8 katsayı (z-ölçekli girdi -> mmol/g / 1 std):\n');
    disp(K(1:min(8, height(K)), {'Estimate', 'SE', 'tStat', 'pValue'}));
    fprintf('M3 Ridge: en iyi k = %.3g | M4 Lasso: en iyi λ = %.3g, sıfır olmayan katsayı %d / %d\n', ...
            kBest, lBest, nKat(4), numel(adE));
end

%% 3.4 Karşılaştırma tablosu
% TEORİ: Model SEÇİMİ CV RMSE'ye göre yapılır (testData'ya bakmadan).
% Test sütunları yalnızca rapor içindir. İki basınç seviyesi hedefi çok
% farklı aralıklara taşıdığı için birleşik R² iyimserdir (basınç farkını
% bilmek tek başına R²'yi yükseltir). Bu yüzden R² HER BASINÇTA AYRI da
% verilir: "aynı basınçta MOF'ları birbirinden ayırabiliyor mu?" sorusunun
% asıl cevabı odur. Negatif tahmin sayısı fiziksel tutarlılık kontrolüdür
% (tutulan miktar < 0 olamaz).
%
% Copilot: "For every model compute CV and test RMSE, MAE and R², the test
% R² separately at each pressure level and the number of negative
% predictions; put them in a table, sort by CV RMSE and save it as CSV."

for g = gazlar
    G   = gazVeri.(g);
    A   = G.adim3;
    ytr = G.trainData.(targetVar);   yte = G.testData.(targetVar);
    Pte = G.testMeta.P_bar;          pler = unique(Pte)';

    S = table();
    for m = 1:numel(modelAdlari)
        cv = metrik(ytr, A.oof(:, m));
        te = metrik(yte, A.test(:, m));
        r2P = arrayfun(@(p) metrik(yte(Pte == p), A.test(Pte == p, m)) * [0; 0; 1], pler);
        S = [S; table(modelAdlari(m), A.nKatsayi(m), cv(1), cv(2), cv(3), te(1), te(2), te(3), ...
                      r2P(1), r2P(end), sum(A.test(:, m) < 0), ...
             'VariableNames', {'Model', 'KatsayiSayisi', 'CV_RMSE', 'CV_MAE', 'CV_R2', ...
                               'Test_RMSE', 'Test_MAE', 'Test_R2', ...
                               'Test_R2_dusukP', 'Test_R2_yuksekP', 'NegatifTahmin'})]; %#ok<AGROW>
    end
    fprintf('\n(%s: düşük P = %g bar, yüksek P = %g bar)', g, pler(1), pler(end));
    S = sortrows(S, 'CV_RMSE');
    gazVeri.(g).adim3.sonuc = S;
    gazVeri.(g).adim3.enIyi = S.Model(1);
    writetable(S, mofYol("ADIM3_sonuc_" + g + ".csv"));

    fprintf('\n=== 3.4 %s – doğrusal modeller (hedef: mmol/g, CV RMSE''ye göre sıralı) ===\n', g);
    disp(S);
    fprintf('CV ile seçilen doğrusal baseline: %s\n', S.Model(1));
end

%% 3.5 Grafikler
% TEORİ:
%  (a) Parity grafiği: test gerçek vs tahmin; ideal model y = x üzerinde.
%      Basınca göre renklendirme, hatanın hangi basınçta büyüdüğünü gösterir.
%  (b) Artık analizi (seçilen model): artık vs tahmin grafiğinde huni
%      (heteroskedastisite) veya eğri (doğrusal olmayan ilişki) deseni,
%      doğrusal modelin eksik kaldığı yeri gösterir -> ADIM 4'ün gerekçesi.
%  (c) λ eğrileri: CV RMSE'nin ceza katsayısıyla değişimi.
%  (d) Lasso katsayıları: sıfırlanmayan terimler.
%
% Copilot: "For each gas draw parity plots of the test set for all models
% colored by pressure with a y = x line, a residual analysis panel for the
% model chosen by CV (residual vs predicted, histogram, QQ plot, boxchart by
% pressure), the CV RMSE versus lambda curves for ridge and lasso, and a
% horizontal bar chart of the non-zero lasso coefficients."

for g = gazlar
    G   = gazVeri.(g);
    A   = G.adim3;
    yte = G.testData.(targetVar);
    Pte = categorical(G.testMeta.P_bar);
    Pts = string(G.testMeta.P_bar) + " bar";

    % (a) Parity
    fig = figure('Name', "ADIM3_parity_" + g, 'Color', 'w', 'Position', [30 30 1300 800]);
    tl  = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact');
    lim = [0, max([yte; A.test(:)]) * 1.05];
    for m = 1:numel(modelAdlari)
        nexttile(tl);
        gscatter(yte, A.test(:, m), Pts, [], '.', 8);
        hold on; plot(lim, lim, 'k--', 'LineWidth', 1, 'HandleVisibility', 'off'); hold off
        xlim(lim); ylim([min(0, min(A.test(:, m))), lim(2)]);
        te = metrik(yte, A.test(:, m));
        title(sprintf('%s\nTest RMSE = %.3f, R² = %.3f', modelAdlari(m), te(1), te(3)));
        xlabel('Gerçek tutulan miktar (mmol/g)'); ylabel('Tahmin (mmol/g)');
        legend('Location', 'northwest'); grid on; axis square
    end
    title(tl, sprintf('%s – doğrusal modeller, testData parity grafikleri', g));
    kaydet(fig, "ADIM3_parity_" + g + ".png", ciktiKlasor);

    % (b) Artık analizi – CV ile seçilen model
    m   = find(modelAdlari == A.enIyi);
    yh  = A.test(:, m);
    art = yte - yh;
    fig = figure('Name', "ADIM3_artik_" + g, 'Color', 'w', 'Position', [30 30 1200 800]);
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
    kaydet(fig, "ADIM3_artik_" + g + ".png", ciktiKlasor);

    % (c) λ eğrileri
    fig = figure('Name', "ADIM3_lambda_" + g, 'Color', 'w', 'Position', [30 30 1100 420]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
    nexttile(tl);
    semilogx(ridgeIzgara, A.rmseRidgeCV, 'o-', 'MarkerSize', 4); xline(A.kBest, 'r--', 'seçilen k');
    xlabel('Ridge ceza katsayısı k (–)'); ylabel('CV RMSE (mmol/g)'); title('M3 Ridge'); grid on
    nexttile(tl);
    semilogx(lassoIzgara, A.rmseLassoCV, 'o-', 'MarkerSize', 4); xline(A.lBest, 'r--', 'seçilen λ');
    xlabel('Lasso λ (–)'); ylabel('CV RMSE (mmol/g)'); title('M4 Lasso'); grid on
    title(tl, sprintf('%s – ceza katsayısının MOF bazlı %d katlı CV ile seçimi', g, kFold));
    kaydet(fig, "ADIM3_lambda_" + g + ".png", ciktiKlasor);

    % (d) Lasso katsayıları
    b  = A.bLasso(2:end);
    nz = find(b ~= 0);
    [~, s] = sort(abs(b(nz)), 'descend');
    nz = nz(s(1:min(25, numel(s))));
    fig = figure('Name', "ADIM3_lasso_" + g, 'Color', 'w', 'Position', [30 30 850 700]);
    barh(flipud(b(nz)), 'FaceColor', [0.20 0.45 0.70], 'EdgeColor', 'none');
    yticks(1:numel(nz)); yticklabels(flipud(A.adlarE(nz)'));
    set(gca, 'TickLabelInterpreter', 'none', 'Box', 'off', 'TickDir', 'out');
    xlabel('Lasso katsayısı (mmol/g / 1 std)');
    title(sprintf('%s – sıfırlanmayan Lasso katsayıları (λ = %.2g, %d terim)', g, A.lBest, nnz(b)));
    grid on
    kaydet(fig, "ADIM3_lasso_katsayi_" + g + ".png", ciktiKlasor);
end

%% 3.6 Gazlar arası özet ve kayıt
% Copilot: "Print the CV-selected linear baseline of each gas with its test
% metrics, and save gazVeri to MOF_ADIM3.mat."

ozet = table();
for g = gazlar
    S = gazVeri.(g).adim3.sonuc;
    ozet = [ozet; [table(g, 'VariableNames', {'Gaz'}), S(1, :)]]; %#ok<AGROW>
end
fprintf('\n=== 3.6 Gaz başına CV ile seçilen doğrusal baseline ===\n');
disp(ozet);
writetable(ozet, mofYol("ADIM3_ozet.csv"));

aktifGaz         = "CH4";                         % CO2 için burayı değiştirin
trainData        = gazVeri.(aktifGaz).trainData;
testData         = gazVeri.(aktifGaz).testData;
selectedFeatures = gazVeri.(aktifGaz).selectedFeatures;

save(mofYol('MOF_ADIM3.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', ...
     'kFold', 'modelAdlari', 'ridgeIzgara', 'lassoIzgara', '-v7.3');
fprintf('MOF_ADIM3.mat kaydedildi. Sıradaki adım: ADIM 4 (doğrusal olmayan modeller).\n');

%% ======================================================================
% YEREL FONKSİYONLAR
% ======================================================================
function [X, adlar] = tasarim(T, sel, ozl, etkilesim)
% Ana etki tasarım matrisi; etkilesim = true ise her değişkenin log10P ile
% çarpımı da eklenir.
    X     = T{:, cellstr(sel)};
    adlar = sel;
    if etkilesim
        X     = [X, T{:, cellstr(ozl)} .* T.log10P];
        adlar = [adlar, ozl + "_x_log10P"];
    end
end

function Yhat = oofTahmin(X, y, fold, egitFn, tahminFn)
% Katların dışında kalan (out-of-fold) tahminler. tahminFn birden çok λ için
% sütun sütun tahmin döndürebilir (n x L).
    Yhat = [];
    for k = unique(fold(:))'
        te = fold == k;
        mdl = egitFn(X(~te, :), y(~te));
        p   = tahminFn(mdl, X(te, :));
        if isempty(Yhat), Yhat = nan(numel(y), size(p, 2)); end
        Yhat(te, :) = p;
    end
end

function b = lassoKatsayi(X, y, lambda)
% lasso çıktısını [kesişim; katsayılar] biçimine getirir (λ artan sırada).
    [B, FI] = lasso(X, y, 'Lambda', sort(lambda));
    b = [FI.Intercept; B];
end

function m = metrik(y, yhat)
% [RMSE, MAE, R²]
    e = y - yhat;
    m = [sqrt(mean(e.^2)), mean(abs(e)), 1 - sum(e.^2) / sum((y - mean(y)).^2)];
end

function kaydet(fig, dosyaAdi, klasor)
% Eksen araç çubuklarını gizleyip grafiği 300 dpi .png olarak kaydeder.
    try
        theme(fig, 'light');          % koyu MATLAB temasında da beyaz zeminli kayıt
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
