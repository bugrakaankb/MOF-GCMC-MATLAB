%% MOF GAZ ADSORPSİYONU – ADIM 7: AÇIKLANABİLİRLİK (SHAP VE SAGE ALTERNATİFİ)
% Ders    : Kimya Mühendisliğinde Yapay Zeka
% Ön koşul: MOF_Projesi_ADIM6.m çalıştırıldı ve MOF_ADIM6.mat oluştu
%           (yoksa MOF_ADIM5.mat da yeterli).
% Çıktı   : Her gaz için yerel SHAP (tek test örneği), global SHAP önemi
%           (20 test noktası), permütasyon önemi (20 tekrar, %95 GA),
%           değişken grubu payları, grafikler (Grafikler\ADIM7_*.png),
%           CSV tablolar ve MOF_ADIM7.mat
%
% İÇİNDEKİLER
%   7.0 Veriyi yükle, bestModel'i tahmin fonksiyonuna çevir
%   7.1 Yerel SHAP: tek test örneği
%   7.2 Global SHAP: 20 test noktasında ortalama |SHAP|
%   7.3 Permütasyon önemi (SAGE alternatifi), 20 tekrar, %95 güven aralığı
%   7.4 Değişken grubu payları ve kimya mühendisliği yorumu için özet
%   7.5 Kayıt
%
% SIZINTI NOTU: Açıklama adımında model yeniden eğitilmez. SHAP'in arka plan
% (background) verisi trainData'dan alınır; açıklanan noktalar ve
% permütasyon önemi testData üzerindedir (yalnızca raporlama).

%% 7.0 Veriyi yükle
% TEORİ: SHAP (SHapley Additive exPlanations), oyun teorisindeki Shapley
% değerini kullanır: bir tahmin, "ortalama tahmin + her değişkenin katkısı"
% olarak toplamsal biçimde ayrıştırılır. Bir değişkenin katkısı, olası tüm
% değişken alt kümelerine eklendiğinde tahminde yarattığı ortalama
% değişimdir. MATLAB'da shapley fonksiyonu bunu yapar; model yerine bir
% tahmin fonksiyonu (function handle) da verilebildiği için ağaç
% topluluklarına ve YSA'ya aynı kodla uygulanır.
%
% Copilot: "Load gazVeri from MOF_ADIM6.mat (or MOF_ADIM5.mat), and for each
% gas wrap the best model in a prediction function handle that works for
% both MATLAB regression models and the trainnet network structure."
%
% BEKLENEN ÇIKTI: "... yüklendi." ve gaz başına bestModel adı.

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
    if isfile(mofYol('MOF_ADIM6.mat')),     kaynak = mofYol('MOF_ADIM6.mat');
    elseif isfile(mofYol('MOF_ADIM5.mat')), kaynak = mofYol('MOF_ADIM5.mat');
    else, error('MOF_ADIM6.mat / MOF_ADIM5.mat bulunamadı. Önce ADIM 5–6''yı çalıştırın.');
    end
    load(kaynak, 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold');
    fprintf('%s yüklendi.\n', kaynak);
end
if ~exist('shapley', 'file'), error('shapley bulunamadı (Statistics and Machine Learning Toolbox, R2021a+).'); end
gazlar      = string(fieldnames(gazVeri))';
targetVar   = char(hedef);
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)

nArkaPlan = 200;    % SHAP arka plan verisi: trainData'dan 200 satır (hız için)
nNokta    = 20;     % global SHAP için açıklanan test noktası sayısı
nTekrar   = 20;     % permütasyon önemi tekrar sayısı
nGoster   = 15;     % grafiklerde gösterilen en önemli değişken sayısı

for g = gazlar
    A5 = gazVeri.(g).adim5;
    if ~(isobject(A5.bestModel) || isstruct(A5.bestModel))
        error(['%s için bestModel doğrusal baseline (%s); bu adım model nesnesi ister. ' ...
               'ADIM 5 sonuçlarını kontrol edin.'], g, A5.enIyi);
    end
    fprintf('%s – bestModel: %s\n', g, A5.enIyi);
end

%% 7.1 Yerel SHAP – tek test örneği
% TEORİ: Yerel açıklama "bu MOF için bu tahmin neden bu kadar?" sorusunu
% cevaplar. Pozitif SHAP değeri tahmini ortalamanın üstüne iter, negatif
% olan aşağı çeker. Toplam: tahmin = E[f(X)] + Σ SHAP.
% Seçilen örnek: rng(42) ile seçilen 20 test noktasının ilki.
%
% Copilot: "For each gas, pick 20 test points with rng(42), explain the first
% one with shapley using 200 training rows as background, and plot its top
% Shapley values as a signed horizontal bar chart."
%
% BEKLENEN ÇIKTI: Gaz başına "Yerel SHAP: MOF ..., P = ... bar, gerçek ...,
% tahmin ..., E[f] ..." satırı ve Grafikler\ADIM7_yerel_SHAP_<gaz>.png

for g = gazlar
    G    = gazVeri.(g);   A5 = G.adim5;
    sel  = cellstr(G.selectedFeatures);
    Xtr  = G.trainData{:, sel};
    Xte  = G.testData{:, sel};   yte = G.testData.(targetVar);
    f    = @(X) tahminEt(A5.bestModel, X);

    rng(42);
    arka  = Xtr(randperm(size(Xtr, 1), min(nArkaPlan, size(Xtr, 1))), :);
    nokta = randperm(size(Xte, 1), min(nNokta, size(Xte, 1)));
    gazVeri.(g).adim7.nokta = nokta;
    gazVeri.(g).adim7.arka  = arka;

    i0  = nokta(1);
    ex  = shapley(f, arka, 'QueryPoint', Xte(i0, :));
    sv  = shapDegerleri(ex);
    Ef  = mean(f(arka));
    yh0 = f(Xte(i0, :));
    [~, sira] = sort(abs(sv), 'descend');
    top = sira(1:min(nGoster, numel(sv)));

    fig = figure('Name', "ADIM7_yerel_" + g, 'Color', 'w', 'Position', [30 30 900 560]);
    b = barh(flipud(sv(top)), 'FaceColor', 'flat', 'EdgeColor', 'none');
    b.CData = repmat([0.20 0.45 0.70], numel(top), 1);
    b.CData(flipud(sv(top)) < 0, :) = repmat([0.80 0.30 0.25], sum(sv(top) < 0), 1);
    yticks(1:numel(top)); yticklabels(flipud(string(sel(top)')));
    set(gca, 'TickLabelInterpreter', 'none'); grid on
    xlabel('SHAP değeri (mmol/g): tahmine katkı');
    title(sprintf('%s – yerel SHAP (%s)\nMOF %s, P = %g bar | gerçek %.3f, tahmin %.3f, E[f] = %.3f mmol/g', ...
          g, A5.enIyi, string(G.testMeta.MOF_ID(i0)), G.testMeta.P_bar(i0), yte(i0), yh0, Ef), ...
          'Interpreter', 'none');
    kaydet(fig, "ADIM7_yerel_SHAP_" + g + ".png", ciktiKlasor);

    fprintf('\n=== 7.1 %s – yerel SHAP ===\n', g);
    fprintf('MOF %s, P = %g bar | gerçek %.4f | tahmin %.4f | E[f] %.4f | E[f]+ΣSHAP = %.4f mmol/g\n', ...
            string(G.testMeta.MOF_ID(i0)), G.testMeta.P_bar(i0), yte(i0), yh0, Ef, Ef + sum(sv));
    Tl = table(string(sel(top)'), sv(top), 'VariableNames', {'Degisken', 'SHAP_mmolg'});
    disp(Tl);
    writetable(Tl, mofYol("ADIM7_yerel_SHAP_" + g + ".csv"));
    gazVeri.(g).adim7.yerel = struct('indeks', i0, 'shap', sv, 'Ef', Ef, 'tahmin', yh0);
end

%% 7.2 Global SHAP – 20 test noktasında ortalama |SHAP|
% TEORİ: Her noktanın SHAP değerlerinin mutlak değerlerinin ortalaması, bir
% değişkenin modele GENEL olarak ne kadar etki ettiğini gösterir (global
% önem). İşaret kaybolur; yön için yerel açıklamalara bakılır.
%
% Copilot: "Compute Shapley values for the 20 selected test points and plot
% the mean absolute Shapley value of each feature as a sorted bar chart."
%
% BEKLENEN ÇIKTI: Her nokta için ilerleme satırı, ilk 15 değişkenin tablosu
% ve Grafikler\ADIM7_global_SHAP_<gaz>.png

for g = gazlar
    G    = gazVeri.(g);   A5 = G.adim5;   A7 = G.adim7;
    sel  = cellstr(G.selectedFeatures);
    Xte  = G.testData{:, sel};
    f    = @(X) tahminEt(A5.bestModel, X);

    S = zeros(numel(A7.nokta), numel(sel));
    tic;
    for j = 1:numel(A7.nokta)
        ex = shapley(f, A7.arka, 'QueryPoint', Xte(A7.nokta(j), :));
        S(j, :) = shapDegerleri(ex)';
        fprintf('   %s – SHAP nokta %d/%d (%.0f s)\n', g, j, numel(A7.nokta), toc);
    end
    ortAbs = mean(abs(S), 1)';
    Tg = sortrows(table(string(sel'), ortAbs, 100 * ortAbs / sum(ortAbs), ...
         'VariableNames', {'Degisken', 'OrtMutlakSHAP_mmolg', 'Pay_yuzde'}), 'OrtMutlakSHAP_mmolg', 'descend');
    writetable(Tg, mofYol("ADIM7_global_SHAP_" + g + ".csv"));
    gazVeri.(g).adim7.S = S;
    gazVeri.(g).adim7.globalSHAP = Tg;

    k = min(nGoster, height(Tg));
    fig = figure('Name', "ADIM7_global_" + g, 'Color', 'w', 'Position', [30 30 900 560]);
    barh(flipud(Tg.OrtMutlakSHAP_mmolg(1:k)), 'FaceColor', [0.20 0.45 0.70], 'EdgeColor', 'none');
    yticks(1:k); yticklabels(flipud(Tg.Degisken(1:k)));
    set(gca, 'TickLabelInterpreter', 'none'); grid on
    xlabel('Ortalama |SHAP| (mmol/g)');
    title(sprintf('%s – global SHAP önemi (%s, %d test noktası)', g, A5.enIyi, numel(A7.nokta)), 'Interpreter', 'none');
    kaydet(fig, "ADIM7_global_SHAP_" + g + ".png", ciktiKlasor);

    fprintf('\n=== 7.2 %s – global SHAP (ilk %d) ===\n', g, k);
    disp(Tg(1:k, :));
end

%% 7.3 Permütasyon önemi (SAGE alternatifi) – 20 tekrar, %95 GA
% TEORİ: Bir değişkenin test setindeki değerleri rastgele karıştırılır
% (permütasyon) ve RMSE'nin ne kadar arttığına bakılır. Artış büyükse model
% o değişkene güveniyordur. SAGE gibi modelin toplam performansına katkıyı
% ölçer; SHAP'ten farkı tahmini değil HATAYI açıklamasıdır. 20 tekrarın
% ortalaması ve t dağılımıyla %95 güven aralığı (GA) verilir.
%
% Copilot: "For each feature, shuffle its test values 20 times, record the
% increase in test RMSE of the best model, and report the mean with a 95%
% t-based confidence interval as an error-bar chart."
%
% BEKLENEN ÇIKTI: ilk 15 değişkenin ΔRMSE tablosu ve
% Grafikler\ADIM7_permutasyon_<gaz>.png

for g = gazlar
    G    = gazVeri.(g);   A5 = G.adim5;
    sel  = cellstr(G.selectedFeatures);
    Xte  = G.testData{:, sel};   yte = G.testData.(targetVar);
    f    = @(X) tahminEt(A5.bestModel, X);
    rmse0 = sqrt(mean((yte - f(Xte)).^2));

    rng(42);
    D = zeros(nTekrar, numel(sel));
    for j = 1:numel(sel)
        for r = 1:nTekrar
            Xp = Xte;
            Xp(:, j) = Xp(randperm(size(Xp, 1)), j);
            D(r, j) = sqrt(mean((yte - f(Xp)).^2)) - rmse0;
        end
    end
    ort = mean(D, 1)';   ya = tinv(0.975, nTekrar - 1) * std(D, 0, 1)' / sqrt(nTekrar);
    Tp = sortrows(table(string(sel'), ort, ort - ya, ort + ya, ...
         'VariableNames', {'Degisken', 'dRMSE_ort', 'GA95_alt', 'GA95_ust'}), 'dRMSE_ort', 'descend');
    writetable(Tp, mofYol("ADIM7_permutasyon_" + g + ".csv"));
    gazVeri.(g).adim7.perm = Tp;
    gazVeri.(g).adim7.rmse0 = rmse0;

    k = min(nGoster, height(Tp));
    fig = figure('Name', "ADIM7_perm_" + g, 'Color', 'w', 'Position', [30 30 900 560]);
    v = flipud(Tp.dRMSE_ort(1:k));   e = flipud(Tp.dRMSE_ort(1:k) - Tp.GA95_alt(1:k));
    barh(v, 'FaceColor', [0.35 0.60 0.45], 'EdgeColor', 'none'); hold on
    errorbar(v, 1:k, e, 'horizontal', 'k.', 'LineWidth', 1); hold off
    yticks(1:k); yticklabels(flipud(Tp.Degisken(1:k)));
    set(gca, 'TickLabelInterpreter', 'none'); grid on
    xlabel('Test RMSE artışı (mmol/g), %95 GA');
    title(sprintf('%s – permütasyon önemi (%s, %d tekrar, temel RMSE = %.3f mmol/g)', ...
          g, A5.enIyi, nTekrar, rmse0), 'Interpreter', 'none');
    kaydet(fig, "ADIM7_permutasyon_" + g + ".png", ciktiKlasor);

    fprintf('\n=== 7.3 %s – permütasyon önemi (temel test RMSE = %.4f mmol/g) ===\n', g, rmse0);
    disp(Tp(1:k, :));
end

%% 7.4 Değişken grubu payları ve literatür kıyası için özet
% TEORİ: Değişkenler fiziksel gruplara toplanır: X1 geometri (gözenek
% çapları LCD/PLD, yüzey alanı, gözenek hacmi, boşluk oranı, yoğunluk),
% X4 basınç (log10P), RAC grupları (metal, bağlantı atomu, linker,
% fonksiyonel grup). Grup payı = gruptaki değişkenlerin ortalama |SHAP|
% toplamı / tüm toplam. Literatürle karşılaştırırken dikkat: bu veri tek
% sıcaklıkta (298 K) GCMC simülasyonudur; T etkisi ölçülemez, basınç da
% yalnızca iki seviyededir. Kıyas "aynı yönde/mertebede miyiz?" diye yapılır.
%
% Copilot: "Sum the mean absolute SHAP values and the permutation importances
% by physical feature group for each gas, print the shares in percent and
% save them as CSV."
%
% BEKLENEN ÇIKTI: Gaz başına grup payları tablosu (SHAP % ve permütasyon %)
% ve log10P'nin toplam SHAP içindeki payı.

grupOzet = table();
for g = gazlar
    A7 = gazVeri.(g).adim7;
    Tg = A7.globalSHAP;   Tp = A7.perm;
    grpS = string(arrayfun(@(d) char(degiskenGrubu(d, X1)), Tg.Degisken, 'UniformOutput', false));
    grpP = string(arrayfun(@(d) char(degiskenGrubu(d, X1)), Tp.Degisken, 'UniformOutput', false));
    gruplar = unique([grpS; grpP]);
    payS = arrayfun(@(q) sum(Tg.OrtMutlakSHAP_mmolg(grpS == q)), gruplar);
    payP = arrayfun(@(q) sum(max(Tp.dRMSE_ort(grpP == q), 0)), gruplar);
    Tgr = table(repmat(g, numel(gruplar), 1), gruplar, 100 * payS / sum(payS), 100 * payP / max(sum(payP), eps), ...
          'VariableNames', {'Gaz', 'Grup', 'SHAP_pay_yuzde', 'Permutasyon_pay_yuzde'});
    Tgr = sortrows(Tgr, 'SHAP_pay_yuzde', 'descend');
    grupOzet = [grupOzet; Tgr]; %#ok<AGROW>
    gazVeri.(g).adim7.grup = Tgr;
    fprintf('\n=== 7.4 %s – değişken grubu payları ===\n', g);
    disp(Tgr);
    iP = Tg.Degisken == "log10P";
    if any(iP)
        fprintf('log10P: global SHAP payı %%%.1f, sırası %d/%d\n', Tg.Pay_yuzde(iP), find(iP), height(Tg));
    end
end
writetable(grupOzet, mofYol("ADIM7_grup_paylari.csv"));

%% 7.5 Kayıt
% BEKLENEN ÇIKTI: "MOF_ADIM7.mat kaydedildi."
save(mofYol('MOF_ADIM7.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold', ...
     'nArkaPlan', 'nNokta', 'nTekrar', '-v7.3');
fprintf('MOF_ADIM7.mat kaydedildi. Sıradaki adım: ADIM 8 (Regression Learner App).\n');

%% ======================================================================
% YEREL FONKSİYONLAR
% ======================================================================
function sv = shapDegerleri(ex)
% shapley nesnesinden değişken sırasıyla SHAP değerlerini sütun vektörü
% olarak döndürür (sürüm farkına karşı esnek).
    T = ex.ShapleyValues;
    if istable(T)
        ad = T.Properties.VariableNames;
        kol = ad{find(contains(ad, 'Shapley'), 1)};
        sv = double(T.(kol));
        sv = sv(:, 1);
    else
        sv = double(T(:));
    end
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

function grp = degiskenGrubu(ad, X1)
% Değişken adından fiziksel grubunu döndürür (ADIM 2 ile aynı kurallar).
    ad = string(ad);
    if ismember(ad, string(X1)),         grp = "X1 geometri";
    elseif ad == "log10P",               grp = "X4 basınç";
    elseif startsWith(ad, "D_mc_"),      grp = "D_mc (metal farkı)";
    elseif startsWith(ad, "D_lc_"),      grp = "D_lc (bağlantı farkı)";
    elseif startsWith(ad, "D_func_"),    grp = "D_func (fonks. grup farkı)";
    elseif startsWith(ad, "f_lig_"),     grp = "f-lig (linker)";
    elseif startsWith(ad, "func_"),      grp = "func (fonks. grup)";
    elseif startsWith(ad, "mc_"),        grp = "mc (metal)";
    elseif startsWith(ad, "lc_"),        grp = "lc (bağlantı atomu)";
    elseif startsWith(ad, "f_"),         grp = "f (tüm yapı)";
    else,                                grp = "diğer";
    end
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
