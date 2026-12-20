%% MOF GAZ ADSORPSİYONU – ADIM 6: PERFORMANS TANILAMA (bestModel)
% Ders    : Kimya Mühendisliğinde Yapay Zeka
% Ön koşul: MOF_Projesi_ADIM5.m çalıştırıldı ve MOF_ADIM5.mat oluştu.
% Çıktı   : Her gaz için bestModel'in tanı grafikleri (Grafikler\ADIM6_*.png),
%           artık (residual) istatistikleri (ADIM6_tani_<gaz>.csv), MOF_ADIM6.mat
%
% İÇİNDEKİLER
%   6.0 Veriyi yükle
%   6.1 İki panelli figür: parity (y = x) ve tahmin–artık (y = 0)
%   6.2 Artık histogramı + normal eğri, normal olasılık grafiği (normplot)
%   6.3 Ortalama artık (bias), standart sapma ve heteroskedastisite testi
%   6.4 Gazlar arası özet ve kayıt
%
% NOT: Bu adımda yeni model eğitilmez; ADIM 5'te CV ile seçilen bestModel'in
% testData tahminleri incelenir. testData yalnızca raporlama içindir.

%% 6.0 Veriyi yükle
% TEORİ: İyi bir regresyon modelinin artıkları (gerçek – tahmin) (1) sıfır
% çevresinde toplanır (yanlılık, bias yok), (2) tahmin büyüdükçe yayılımı
% değişmez (eş varyans, homoskedastisite) ve (3) yaklaşık normal dağılır.
% Bu üç koşulun bozulması modelin hangi bölgede zayıf olduğunu gösterir.
%
% Copilot: "Load gazVeri and hedef from MOF_ADIM5.mat if they are not in the
% workspace and, for each gas, take the test predictions of the CV-selected
% best model."
%
% BEKLENEN ÇIKTI: "MOF_ADIM5.mat yüklendi." ve gaz başına bestModel adı.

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
    if ~isfile(mofYol('MOF_ADIM5.mat'))
        error('MOF_ADIM5.mat bulunamadı. Önce MOF_Projesi_ADIM5.m dosyasını çalıştırın.');
    end
    load(mofYol('MOF_ADIM5.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold');
    fprintf('MOF_ADIM5.mat yüklendi.\n');
end
gazlar      = string(fieldnames(gazVeri))';
targetVar   = char(hedef);
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)

for g = gazlar
    A5 = gazVeri.(g).adim5;
    fprintf('%s – bestModel: %s\n', g, A5.enIyi);
end

%% 6.1 Parity ve tahmin–artık grafikleri (iki panel)
% TEORİ: Parity grafiğinde noktalar y = x çizgisine ne kadar yakınsa tahmin
% o kadar iyidir; çizginin altında kalan noktalar modelin o MOF'u olduğundan
% düşük tahmin ettiğini gösterir. Tahmin–artık grafiğinde ise noktaların
% y = 0 çevresinde, her tahmin düzeyinde aynı genişlikte bir bant oluşturması
% beklenir. Huni (funnel) şekli heteroskedastisitenin işaretidir.
%
% Copilot: "For each gas, draw a two-panel figure: actual vs predicted with a
% y = x line, and predicted vs residual with a y = 0 line, colored by pressure."
%
% BEKLENEN ÇIKTI: Grafikler\ADIM6_parity_artik_<gaz>.png

for g = gazlar
    G   = gazVeri.(g);   A5 = G.adim5;
    yte = G.testData.(targetVar);
    yh  = A5.testHep(:, A5.adlar == A5.enIyi);
    art = yte - yh;
    Pts = string(G.testMeta.P_bar) + " bar";

    fig = figure('Name', "ADIM6_parity_artik_" + g, 'Color', 'w', 'Position', [30 30 1200 520]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
    nexttile(tl);
    lim = [min(0, min([yte; yh])), max([yte; yh]) * 1.05];
    gscatter(yte, yh, Pts, [], '.', 10);
    hold on; plot(lim, lim, 'k--', 'LineWidth', 1.2, 'DisplayName', 'y = x'); hold off
    xlim(lim); ylim(lim); axis square; grid on
    xlabel('Gerçek tutulan miktar (mmol/g)'); ylabel('Tahmin (mmol/g)');
    title('Gerçek – tahmin (parity)'); legend('Location', 'northwest');
    nexttile(tl);
    gscatter(yh, art, Pts, [], '.', 10);
    yline(0, 'k--', 'LineWidth', 1.2, 'HandleVisibility', 'off');
    grid on; xlabel('Tahmin (mmol/g)'); ylabel('Artık = gerçek – tahmin (mmol/g)');
    title('Tahmin – artık'); legend('Location', 'best');
    title(tl, sprintf('%s – bestModel: %s (testData)', g, A5.enIyi), 'Interpreter', 'none');
    kaydet(fig, "ADIM6_parity_artik_" + g + ".png", ciktiKlasor);
end

%% 6.2 Artık histogramı ve normal olasılık grafiği
% TEORİ: Histogramın üzerine aynı ortalama ve standart sapmalı normal eğri
% çizilir. normplot'ta noktalar düz çizgi üzerindeyse artıklar normale
% yakındır; uçlarda çizgiden kopma "kalın kuyruk" (büyük hataların normalden
% sık olması) demektir. Ağaç modelleri normallik varsaymaz, ama kalın kuyruk
% modelin bazı MOF'larda belirgin şekilde yanıldığını gösterir.
%
% Copilot: "Plot a histogram of the test residuals with a fitted normal curve
% and a normal probability plot (normplot) side by side for each gas."
%
% BEKLENEN ÇIKTI: Grafikler\ADIM6_artik_dagilim_<gaz>.png

for g = gazlar
    G   = gazVeri.(g);   A5 = G.adim5;
    yte = G.testData.(targetVar);
    art = yte - A5.testHep(:, A5.adlar == A5.enIyi);

    fig = figure('Name', "ADIM6_artik_dagilim_" + g, 'Color', 'w', 'Position', [30 30 1200 480]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
    nexttile(tl);
    histogram(art, 50, 'Normalization', 'pdf'); hold on
    xx = linspace(min(art), max(art), 300);
    plot(xx, normpdf(xx, mean(art), std(art)), 'LineWidth', 1.5);
    hold off; grid on
    xlabel('Artık (mmol/g)'); ylabel('Olasılık yoğunluğu (1/(mmol/g))');
    title(sprintf('Artık histogramı (ort. = %.3f, std = %.3f mmol/g)', mean(art), std(art)));
    legend({'artıklar', 'normal eğri'}, 'Location', 'northeast');
    nexttile(tl);
    normplot(art); grid on
    xlabel('Artık (mmol/g)'); title('Normal olasılık grafiği (normplot)');
    title(tl, sprintf('%s – artık dağılımı: %s', g, A5.enIyi), 'Interpreter', 'none');
    kaydet(fig, "ADIM6_artik_dagilim_" + g + ".png", ciktiKlasor);
end

%% 6.3 Bias, standart sapma ve heteroskedastisite
% TEORİ:
%  Bias = ortalama artık. Pozitifse model genel olarak DÜŞÜK tahmin ediyor.
%  Std  = artıkların standart sapması (RMSE'nin yanlılıktan arınmış kısmı).
%  Heteroskedastisite: |artık| ile tahmin arasındaki Spearman korelasyonu
%  (anlamlı ve pozitifse hata, tahmin büyüdükçe artıyor) ve Breusch–Pagan
%  benzeri test: artık² tahmine regres edilir, n·R² ~ χ²(1).
%  Ek olarak artık std'si tahminin dört çeyreklik dilimi (quartile) ve her
%  basınç için ayrı verilir.
%
% Copilot: "Compute mean residual, residual standard deviation, the Spearman
% correlation between absolute residual and prediction, a Breusch-Pagan style
% test of squared residuals on predictions, and the residual standard deviation
% per prediction quartile and per pressure; save them as a CSV."
%
% BEKLENEN ÇIKTI: Gaz başına bir tanı tablosu ve iki küçük tablo (çeyreklik
% ve basınç bazında std); Grafikler\ADIM6_tani_<gaz>.csv

ozet = table();
for g = gazlar
    G   = gazVeri.(g);   A5 = G.adim5;
    yte = G.testData.(targetVar);
    yh  = A5.testHep(:, A5.adlar == A5.enIyi);
    art = yte - yh;
    n   = numel(art);
    P   = G.testMeta.P_bar;

    bias = mean(art);   sd = std(art);   rmse = sqrt(mean(art.^2));
    seBias = sd / sqrt(n);
    [rhoS, pS] = corr(abs(art), yh, 'Type', 'Spearman');
    mdlBP = fitlm(yh, art.^2);                       % Breusch–Pagan benzeri
    BP    = n * mdlBP.Rsquared.Ordinary;
    pBP   = 1 - chi2cdf(BP, 1);

    dilim = discretize(yh, unique(quantile(yh, 0:0.25:1)));
    cey = groupsummary(table(dilim, yh, art), 'dilim', {'mean', 'std'}, {'yh', 'art'});
    cey = renamevars(cey, {'dilim', 'mean_yh', 'mean_art', 'std_art'}, ...
                     {'Ceyreklik', 'OrtTahmin_mmolg', 'Bias_mmolg', 'StdArtik_mmolg'});
    cey = cey(:, {'Ceyreklik', 'GroupCount', 'OrtTahmin_mmolg', 'Bias_mmolg', 'StdArtik_mmolg'});
    bas = groupsummary(table(P, yte, art), 'P', {'mean', 'std'}, {'yte', 'art'});
    bas = renamevars(bas, {'P', 'mean_yte', 'mean_art', 'std_art'}, ...
                     {'P_bar', 'OrtGercek_mmolg', 'Bias_mmolg', 'StdArtik_mmolg'});
    bas = bas(:, {'P_bar', 'GroupCount', 'OrtGercek_mmolg', 'Bias_mmolg', 'StdArtik_mmolg'});

    T = table(g, A5.enIyi, n, bias, seBias, sd, rmse, skewness(art), kurtosis(art), ...
              rhoS, pS, BP, pBP, ...
        'VariableNames', {'Gaz', 'bestModel', 'n_test', 'Bias_mmolg', 'Bias_SE', 'StdArtik_mmolg', ...
                          'RMSE_mmolg', 'Carpiklik', 'Basiklik', 'Spearman_absArtik_tahmin', ...
                          'p_Spearman', 'BP_istatistik', 'p_BP'});
    ozet = [ozet; T]; %#ok<AGROW>
    writetable(T,   mofYol("ADIM6_tani_" + g + ".csv"));
    writetable(cey, mofYol("ADIM6_ceyreklik_" + g + ".csv"));
    writetable(bas, mofYol("ADIM6_basinc_" + g + ".csv"));
    gazVeri.(g).adim6 = struct('tani', T, 'ceyreklik', cey, 'basinc', bas);

    fprintf('\n=== 6.3 %s – %s ===\n', g, A5.enIyi);
    fprintf('Bias = %.4f ± %.4f mmol/g (ort. ± SE) | std = %.4f | RMSE = %.4f mmol/g\n', bias, seBias, sd, rmse);
    fprintf('Spearman(|artık|, tahmin) = %.3f (p = %.2g) | BP = %.1f (p = %.2g)\n', rhoS, pS, BP, pBP);
    if pBP < 0.05 && rhoS > 0
        fprintf('-> Heteroskedastisite VAR: hata, tahmin büyüdükçe artıyor.\n');
    elseif pBP < 0.05
        fprintf('-> Heteroskedastisite VAR (artık varyansı tahminle değişiyor).\n');
    else
        fprintf('-> Belirgin heteroskedastisite yok (%%5 düzeyinde).\n');
    end
    disp(cey); disp(bas);
end

%% 6.4 Gazlar arası özet ve kayıt
% Copilot: "Print the diagnostic summary of both gases, save it as a CSV and
% save gazVeri to MOF_ADIM6.mat."
%
% BEKLENEN ÇIKTI: İki satırlık özet tablo ve "MOF_ADIM6.mat kaydedildi."

disp(ozet);
writetable(ozet, mofYol("ADIM6_ozet.csv"));
save(mofYol('MOF_ADIM6.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', 'kFold', '-v7.3');
fprintf('MOF_ADIM6.mat kaydedildi. Sıradaki adım: ADIM 7 (SHAP ve permütasyon önemi).\n');

%% ======================================================================
% YEREL FONKSİYONLAR
% ======================================================================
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
