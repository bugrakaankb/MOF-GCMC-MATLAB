%% MOF Projesi – EK ADIM 10: Öğrenme eğrileri ve aşırı öğrenme (overfitting) analizi
% Amaç  : (1) Yapay sinir ağı (YSA) için epok–hata (epoch–loss) eğrilerini
%           eğitim ve doğrulama verisi için birlikte çizmek,
%         (2) LSBoost ve Random Forest için ağaç sayısına göre eğitim /
%           doğrulama hatasını çizmek,
%         (3) LSBoost için eğitim seti boyutuna göre öğrenme eğrisi
%           (learning curve) çizmek,
%         (4) bu eğrilerden aşırı öğrenme olup olmadığını sayısal olarak
%           özetlemek.
% Girdi : MOF_ADIM5.mat (gazVeri, ysaSab, ADIM 5'in en iyi hiperparametreleri)
% Çıktı : Grafikler\ADIM10_*.png, Grafikler\ADIM10_*.csv, MOF_ADIM10.mat
%
% Bölümler:
%   10.0 Yükleme ve ortak bölme (MOF bazlı: kat 1–4 eğitim, kat 5 doğrulama)
%   10.1 YSA epok–hata eğrileri (varsayılan N6 ve ayarlı T6)
%   10.2 LSBoost ve RF: ağaç sayısına göre eğitim / doğrulama hatası
%   10.3 LSBoost: eğitim seti boyutuna göre öğrenme eğrisi
%   10.4 Özet tablo ve kayıt
%
% SIZINTI NOTU: Bu adımda testData HİÇ kullanılmaz. Doğrulama verisi,
% eğitim setinin 5. MOF katıdır (ADIM 8 ile aynı). Kat 5'teki MOF'lar
% kat 1–4'te yoktur.

%% 10.0 Yükleme ve ortak bölme
% TEORİ: Aşırı öğrenmeyi görmek için modelin görmediği ama test seti de
% olmayan bir doğrulama (validation) kümesi gerekir. Eğitim hatası düşmeye
% devam ederken doğrulama hatası yükselmeye başlıyorsa model eğitim
% verisini ezberliyor demektir. Aynı MOF'un iki basınç satırı farklı
% kümelere düşerse doğrulama hatası iyimser çıkar; bu yüzden ayrım MOF
% bazlı katlarla yapılır.
%
% Copilot: "Load MOF_ADIM5.mat, and for each gas split trainData into folds
% 1-4 for training and fold 5 for validation using the stored MOF-based fold
% vector; verify that no MOF appears in both sets."
%
% BEKLENEN ÇIKTI: Her gaz için "eğitim 3840 satır | doğrulama 960 satır |
% ortak MOF: 0" satırı.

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
if ~isfile(mofYol('MOF_ADIM5.mat'))
    error('MOF_ADIM5.mat bulunamadı. Önce MOF_Projesi_ADIM5.m dosyasını çalıştırın.');
end
load(mofYol('MOF_ADIM5.mat'), 'gazVeri', 'hedef', 'ysaSab', 'rfAgac');
fprintf('MOF_ADIM5.mat yüklendi.\n');
if ~exist('trainnet', 'file'), error('trainnet bulunamadı (Deep Learning Toolbox).'); end
if ~exist('fitrensemble', 'file'), error('fitrensemble bulunamadı (Statistics and ML Toolbox).'); end

gazlar      = string(fieldnames(gazVeri))';
targetVar   = char(hedef);
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)
dogrulamaKati = 5;
maxEpok       = 200;          % ADIM 4/5 ile aynı üst sınır
sabir         = ysaSab.Sabir; % 15: erken durdurmanın sabrı (yalnızca işaretlemek için)
ozet = table();

bol = struct();
for g = gazlar
    G   = gazVeri.(g);
    sel = cellstr(G.selectedFeatures);
    dv  = G.fold == dogrulamaKati;
    bol.(g).Xt = G.trainData{~dv, sel};  bol.(g).yt = G.trainData.(targetVar)(~dv);
    bol.(g).Xv = G.trainData{dv, sel};   bol.(g).yv = G.trainData.(targetVar)(dv);
    bol.(g).mofT = string(G.trainMeta.MOF_ID(~dv));
    ortak = intersect(bol.(g).mofT, string(G.trainMeta.MOF_ID(dv)));
    fprintf('%s: eğitim %d satır | doğrulama %d satır | ortak MOF: %d\n', ...
            g, numel(bol.(g).yt), numel(bol.(g).yv), numel(ortak));
    if ~isempty(ortak), error('Kat 1–4 ile kat 5 arasında ortak MOF var: sızıntı!'); end
end

%% 10.1 YSA epok–hata eğrileri
% TEORİ: Bir epok (epoch), eğitim verisinin tamamının ağdan bir kez
% geçirilmesidir. trainnet her mini-batch'ten sonra eğitim kaybını (loss),
% her epokta bir de doğrulama kaybını kaydeder. Kayıp, z-ölçeklenmiş hedef
% üzerindeki ortalama kare hatadır (MSE); burada sqrt(MSE)·σ_y ile mmol/g
% cinsinden RMSE'ye çevrilir. Aşırı öğrenmeyi açıkça görmek için erken
% durdurma KAPALI (ValidationPatience = Inf) olarak 200 epok eğitilir;
% ADIM 4/5'teki erken durdurmanın (sabır 15) nerede devreye gireceği ve en
% düşük doğrulama hatasının hangi epokta olduğu grafikte işaretlenir.
% İki ayar karşılaştırılır: N6 (varsayılan: 64–32 nöron, öğrenme hızı 1e-3,
% L2 = 1e-4) ve T6 (ADIM 5'in Bayes optimizasyonuyla bulduğu ayar).
%
% Copilot: "Train a trainnet regression network for 200 epochs without
% early stopping, with fold 5 as validation data validated once per epoch,
% return the TrainingInfo object, and plot per-epoch training and
% validation RMSE in mmol/g with the best-validation epoch marked."
%
% BEKLENEN ÇIKTI: Her gaz ve ayar için "en iyi doğrulama epoku = ... |
% sabır 15 ile durma epoku = ... | eğitim/doğrulama RMSE (en iyi) = ... |
% (son epok) = ..." satırı ve Grafikler\ADIM10_YSA_epok_<gaz>.png.

for g = gazlar
    B = bol.(g);
    T6 = gazVeri.(g).adim5.YSA.enIyiAyar;
    ayarlar = struct( ...
        'ad',    {'N6 YSA (varsayılan)', 'T6 YSA (ayarlı)'}, ...
        'gizli', {ysaSab.Gizli, [T6.Gizli1, T6.Gizli2]}, ...
        'lr',    {ysaSab.OgrenmeHizi, T6.OgrenmeHizi}, ...
        'L2',    {ysaSab.L2, T6.L2}, ...
        'hedef', {'ham', char(T6.Hedef)});

    fig = figure('Color', 'w', 'Position', [80 80 1250 480]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    for a = 1:numel(ayarlar)
        s = ayarlar(a);
        if strcmp(s.hedef, 'log'), ydT = log1p(max(B.yt, 0)); ydV = log1p(max(B.yv, 0));
        else, ydT = B.yt; ydV = B.yv; end
        yMu = mean(ydT);  ySd = std(ydT);                 % yalnızca eğitim kısmından
        zT = (ydT - yMu) / ySd;   zV = (ydV - yMu) / ySd;

        katman = featureInputLayer(size(B.Xt, 2), 'Normalization', 'none');
        for h = s.gizli
            katman = [katman; fullyConnectedLayer(h); reluLayer]; %#ok<AGROW>
        end
        katman = [katman; fullyConnectedLayer(1)];
        iterEpok = floor(size(B.Xt, 1) / ysaSab.MiniBatch);
        secenek = trainingOptions('adam', ...
            'MaxEpochs', maxEpok, 'MiniBatchSize', ysaSab.MiniBatch, ...
            'InitialLearnRate', s.lr, 'L2Regularization', s.L2, ...
            'Shuffle', 'every-epoch', ...
            'ValidationData', {B.Xv, zV}, ...
            'ValidationFrequency', iterEpok, ...       % her epokta bir doğrulama
            'ValidationPatience', Inf, ...             % erken durdurma kapalı
            'Verbose', false, 'Plots', 'none');
        rng(42);
        tic;
        [net, info] = trainnet(B.Xt, zT, katman, 'mse', secenek); %#ok<ASGLU>
        sure = toc;

        % --- geçmiş tablolarından epok bazlı RMSE (mmol/g) ---
        TH = info.TrainingHistory;   VH = info.ValidationHistory;
        kT = TH.Properties.VariableNames{find(contains(TH.Properties.VariableNames, 'Loss'), 1)};
        kV = VH.Properties.VariableNames{find(contains(VH.Properties.VariableNames, 'Loss'), 1)};
        if ismember('Epoch', TH.Properties.VariableNames)
            epT = TH.Epoch;
        else
            epT = ceil(TH.Iteration / iterEpok);
        end
        [eU, ~, ix] = unique(epT);
        lossT  = accumarray(ix, TH.(kT), [], @mean);      % epoktaki mini-batch ortalaması
        VH = VH(~isnan(VH.(kV)), :);
        if ismember('Epoch', VH.Properties.VariableNames)
            epV = VH.Epoch;
        else
            epV = VH.Iteration / iterEpok;
        end
        lossV = VH.(kV);
        rmseT = sqrt(lossT) * ySd;   rmseV = sqrt(lossV) * ySd;
        if strcmp(s.hedef, 'log')
            birim = 'log(1+y) birimi';
        else
            birim = 'mmol/g';
        end

        % en iyi doğrulama epoku ve sabır=15 ile durma epoku
        [vMin, iMin] = min(rmseV);
        epEnIyi = epV(iMin);
        enIyiSimdi = inf; say = 0; epDur = epV(end);
        for k = 1:numel(rmseV)
            if rmseV(k) < enIyiSimdi, enIyiSimdi = rmseV(k); say = 0;
            else, say = say + 1; end
            if say >= sabir, epDur = epV(k); break; end
        end
        tEnIyi = interp1(double(eU), rmseT, double(epEnIyi), 'nearest', 'extrap');
        tSon = rmseT(end);  vSon = rmseV(end);

        fprintf('%s | %-20s | en iyi doğrulama epoku = %g | sabır %d ile durma epoku = %g | süre %.1f s\n', ...
                g, s.ad, epEnIyi, sabir, epDur, sure);
        fprintf('     eğitim/doğrulama RMSE (%s): en iyi epokta %.4f / %.4f | son epokta %.4f / %.4f\n', ...
                birim, tEnIyi, vMin, tSon, vSon);

        writetable(table(double(eU), rmseT, 'VariableNames', {'Epok', 'Egitim_RMSE'}), ...
            mofYol(sprintf('ADIM10_YSA_egitim_gecmis_%s_%s.csv', g, extractBefore(s.ad, ' '))));
        writetable(table(double(epV), rmseV, 'VariableNames', {'Epok', 'Dogrulama_RMSE'}), ...
            mofYol(sprintf('ADIM10_YSA_dogrulama_gecmis_%s_%s.csv', g, extractBefore(s.ad, ' '))));

        ozet = [ozet; table(string(g), string(s.ad), "epok", epEnIyi, epDur, maxEpok, ...
                tEnIyi, vMin, tSon, vSon, vSon / vMin, string(birim), ...
                'VariableNames', {'Gaz', 'Model', 'Eksen', 'EnIyi', 'Sabir15_Durma', 'Son', ...
                'Egitim_RMSE_EnIyi', 'Dogrulama_RMSE_EnIyi', 'Egitim_RMSE_Son', ...
                'Dogrulama_RMSE_Son', 'Dogrulama_Son_EnIyi_Orani', 'Birim'})]; %#ok<AGROW>

        ax = nexttile(tl);
        plot(ax, eU, rmseT, '-', 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); hold(ax, 'on');
        plot(ax, epV, rmseV, '-', 'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]);
        xline(ax, epEnIyi, '--k', sprintf('en iyi doğrulama: epok %g', epEnIyi), ...
              'LabelVerticalAlignment', 'top', 'LabelOrientation', 'horizontal');
        if epDur < maxEpok
            xline(ax, epDur, ':', sprintf('sabır %d ile durma: epok %g', sabir, epDur), ...
                  'Color', [0.4 0.4 0.4], 'LabelVerticalAlignment', 'bottom', ...
                  'LabelOrientation', 'horizontal');
        end
        set(ax, 'YScale', 'log'); grid(ax, 'on');
        xlabel(ax, 'Epok'); ylabel(ax, sprintf('RMSE (%s, log ölçek)', birim));
        title(ax, sprintf('%s – %s (%s nöron)', g, s.ad, mat2str(s.gizli)));
        legend(ax, {'Eğitim (kat 1–4)', 'Doğrulama (kat 5 MOF''ları)'}, 'Location', 'northeast');
    end
    title(tl, sprintf('%s – YSA epok–hata eğrileri (erken durdurma kapalı, %d epok)', g, maxEpok));
    kaydet(fig, sprintf('ADIM10_YSA_epok_%s.png', g), ciktiKlasor);
end

%% 10.2 LSBoost ve RF: ağaç sayısına göre eğitim / doğrulama hatası
% TEORİ: Topluluk (ensemble) modellerinde "epok" yerine ağaç sayısı vardır.
% LSBoost her yeni ağaçla eğitim hatasını azaltmaya devam eder; doğrulama
% hatası bir noktadan sonra düzleşir ya da yükselirse fazladan ağaç
% ezberlemeye başlamıştır. MATLAB'da loss(mdl, X, y, 'Mode', 'cumulative')
% her ağaç sayısı için hatayı tek eğitimle verir. RF'de (bagging) ağaçlar
% bağımsızdır; ağaç eklemek varyansı düşürür ama aşırı öğrenmeyi artırmaz.
% RF'de torba dışı (out-of-bag, OOB) hata da çizilir. LSBoost için ağaç
% sayısı ADIM 5'in bulduğu değerin ~3 katına kadar uzatılır (en çok 1500).
%
% Copilot: "Train LSBoost with the tuned hyperparameters on folds 1-4 with
% up to three times the tuned number of trees, and plot cumulative training
% and fold-5 validation RMSE versus number of trees; do the same for the
% tuned random forest and add its out-of-bag RMSE."
%
% BEKLENEN ÇIKTI: Her gaz için "LSBoost: ayarlı N = ..., doğrulama minimumu
% N = ..., RMSE ..." satırı ve Grafikler\ADIM10_agac_egrisi_<gaz>.png.

for g = gazlar
    B  = bol.(g);
    T4 = gazVeri.(g).adim5.LSBoost.enIyiAyar;
    T3 = gazVeri.(g).adim5.RF.enIyiAyar;
    nAyar = double(T4.NumLearningCycles);
    nMax  = min(1500, 3 * nAyar);

    rng(42);
    mB = fitrensemble(B.Xt, B.yt, 'Method', 'LSBoost', 'NumLearningCycles', nMax, ...
            'LearnRate', T4.LearnRate, 'Learners', templateTree( ...
            'MaxNumSplits', T4.MaxNumSplits, 'MinLeafSize', T4.MinLeafSize));
    bT = sqrt(resubLoss(mB, 'Mode', 'cumulative'));
    bV = sqrt(loss(mB, B.Xv, B.yv, 'Mode', 'cumulative'));
    [bVmin, nBmin] = min(bV);

    rng(42);
    mR = fitrensemble(B.Xt, B.yt, 'Method', 'Bag', 'NumLearningCycles', rfAgac, ...
            'Learners', templateTree('MinLeafSize', T3.MinLeafSize, ...
            'NumVariablesToSample', T3.NumVariablesToSample));
    rT = sqrt(resubLoss(mR, 'Mode', 'cumulative'));
    rV = sqrt(loss(mR, B.Xv, B.yv, 'Mode', 'cumulative'));
    rO = sqrt(oobLoss(mR, 'Mode', 'cumulative'));

    fprintf('%s | LSBoost: ayarlı N = %d | doğrulama minimumu N = %d (RMSE %.4f) | N=%d: eğitim %.4f / doğrulama %.4f | N=%d: eğitim %.4f / doğrulama %.4f mmol/g\n', ...
            g, nAyar, nBmin, bVmin, nAyar, bT(nAyar), bV(nAyar), nMax, bT(end), bV(end));
    fprintf('%s | RF (%d ağaç): eğitim %.4f / OOB %.4f / doğrulama %.4f mmol/g\n', ...
            g, rfAgac, rT(end), rO(end), rV(end));

    writetable(table((1:nMax)', bT(:), bV(:), 'VariableNames', {'AgacSayisi', 'Egitim_RMSE', 'Dogrulama_RMSE'}), ...
        mofYol(sprintf('ADIM10_LSBoost_agac_%s.csv', g)));
    writetable(table((1:rfAgac)', rT(:), rO(:), rV(:), 'VariableNames', {'AgacSayisi', 'Egitim_RMSE', 'OOB_RMSE', 'Dogrulama_RMSE'}), ...
        mofYol(sprintf('ADIM10_RF_agac_%s.csv', g)));

    ozet = [ozet; table(string(g), "T4 LSBoost (ayarlı)", "ağaç", nBmin, nAyar, nMax, ...
            bT(nAyar), bV(nAyar), bT(end), bV(end), bV(end) / bVmin, "mmol/g", ...
            'VariableNames', ozet.Properties.VariableNames)]; %#ok<AGROW>
    ozet = [ozet; table(string(g), "T3 Random Forest (ayarlı)", "ağaç", NaN, rfAgac, rfAgac, ...
            rT(end), rV(end), rT(end), rV(end), 1, "mmol/g", ...
            'VariableNames', ozet.Properties.VariableNames)]; %#ok<AGROW>

    fig = figure('Color', 'w', 'Position', [80 80 1250 480]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    ax = nexttile(tl);
    plot(ax, 1:nMax, bT, 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); hold(ax, 'on');
    plot(ax, 1:nMax, bV, 'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]);
    xline(ax, nAyar, '--k', sprintf('ADIM 5 ayarı: %d ağaç', nAyar), 'LabelOrientation', 'horizontal');
    xline(ax, nBmin, ':', sprintf('doğrulama min.: %d', nBmin), 'Color', [0.4 0.4 0.4], ...
          'LabelVerticalAlignment', 'bottom', 'LabelOrientation', 'horizontal');
    set(ax, 'YScale', 'log'); grid(ax, 'on');
    xlabel(ax, 'Ağaç sayısı'); ylabel(ax, 'RMSE (mmol/g, log ölçek)');
    title(ax, sprintf('%s – T4 LSBoost (öğrenme hızı %.3g, MaxNumSplits %d)', g, T4.LearnRate, T4.MaxNumSplits));
    legend(ax, {'Eğitim (kat 1–4)', 'Doğrulama (kat 5)'}, 'Location', 'northeast');

    ax = nexttile(tl);
    plot(ax, 1:rfAgac, rT, 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); hold(ax, 'on');
    plot(ax, 1:rfAgac, rO, 'LineWidth', 1.6, 'Color', [0.47 0.67 0.19]);
    plot(ax, 1:rfAgac, rV, 'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]);
    grid(ax, 'on'); xlabel(ax, 'Ağaç sayısı'); ylabel(ax, 'RMSE (mmol/g)');
    title(ax, sprintf('%s – T3 Random Forest (MinLeafSize %d)', g, T3.MinLeafSize));
    legend(ax, {'Eğitim (kat 1–4)', 'Torba dışı (OOB)', 'Doğrulama (kat 5)'}, 'Location', 'northeast');
    title(tl, sprintf('%s – ağaç sayısına göre eğitim ve doğrulama hatası', g));
    kaydet(fig, sprintf('ADIM10_agac_egrisi_%s.png', g), ciktiKlasor);
end

%% 10.3 LSBoost: eğitim seti boyutuna göre öğrenme eğrisi
% TEORİ: Eğitim MOF'larının %10, %20, ..., %100'ü ile model eğitilir ve her
% seferinde aynı doğrulama katı (kat 5) tahmin edilir. Eğitim ve doğrulama
% hatası arasındaki açıklık (gap) büyükse ve veri arttıkça kapanıyorsa
% model varyans (aşırı öğrenme) sınırlıdır: daha çok veri yardımcı olur.
% İki eğri de yüksek bir düzeyde birleşiyorsa model yanlılık (bias) ya da
% girdi bilgisi sınırlıdır: daha çok veri az yardımcı olur, yeni girdi
% gerekir. Alt örnekleme MOF bazında yapılır (bir MOF'un iki basınç satırı
% birlikte alınır).
%
% Copilot: "For fractions 0.1 to 1.0 of the training MOFs (sampled by MOF),
% train the tuned LSBoost and record training and fold-5 validation RMSE;
% plot both against the number of training MOFs."
%
% BEKLENEN ÇIKTI: Her gaz için 10 satırlık tablo ve
% Grafikler\ADIM10_ogrenme_egrisi_<gaz>.png.

oranlar = 0.1:0.1:1.0;
for g = gazlar
    B  = bol.(g);
    T4 = gazVeri.(g).adim5.LSBoost.enIyiAyar;
    mofU = unique(B.mofT);
    rng(42);
    sira = mofU(randperm(numel(mofU)));
    LC = table('Size', [numel(oranlar), 4], 'VariableTypes', repmat({'double'}, 1, 4), ...
               'VariableNames', {'Oran', 'MOF_sayisi', 'Egitim_RMSE', 'Dogrulama_RMSE'});
    for i = 1:numel(oranlar)
        nM  = max(10, round(oranlar(i) * numel(sira)));
        sec = ismember(B.mofT, sira(1:nM));
        rng(42);
        m = fitrensemble(B.Xt(sec, :), B.yt(sec), 'Method', 'LSBoost', ...
                'NumLearningCycles', T4.NumLearningCycles, 'LearnRate', T4.LearnRate, ...
                'Learners', templateTree('MaxNumSplits', T4.MaxNumSplits, 'MinLeafSize', T4.MinLeafSize));
        LC{i, :} = [oranlar(i), nM, sqrt(resubLoss(m)), sqrt(loss(m, B.Xv, B.yv))];
    end
    fprintf('\n%s – LSBoost öğrenme eğrisi (mmol/g):\n', g);
    disp(LC);
    writetable(LC, mofYol(sprintf('ADIM10_ogrenme_egrisi_%s.csv', g)));

    fig = figure('Color', 'w', 'Position', [80 80 720 480]);
    plot(LC.MOF_sayisi, LC.Egitim_RMSE, '-o', 'LineWidth', 1.6, 'Color', [0.00 0.45 0.74]); hold on;
    plot(LC.MOF_sayisi, LC.Dogrulama_RMSE, '-s', 'LineWidth', 1.6, 'Color', [0.85 0.33 0.10]);
    grid on; xlabel('Eğitimdeki MOF sayısı'); ylabel('RMSE (mmol/g)');
    title(sprintf('%s – T4 LSBoost öğrenme eğrisi (veri boyutuna göre)', g));
    legend({'Eğitim', 'Doğrulama (kat 5)'}, 'Location', 'northeast');
    kaydet(fig, sprintf('ADIM10_ogrenme_egrisi_%s.png', g), ciktiKlasor);
end

%% 10.4 Özet tablo ve kayıt
% Copilot: "Write the overfitting summary table to CSV and save the results."
% BEKLENEN ÇIKTI: Özet tablonun ekrana basılması, ADIM10_asiri_ogrenme_ozet.csv
% ve MOF_ADIM10.mat.
disp(ozet);
writetable(ozet, mofYol('ADIM10_asiri_ogrenme_ozet.csv'));
save(mofYol('MOF_ADIM10.mat'), 'ozet', 'oranlar');
fprintf('MOF_ADIM10.mat kaydedildi.\n');

%% ======================================================================
% YEREL FONKSİYONLAR
% ======================================================================
function kaydet(fig, dosyaAdi, klasor)
% Grafiği açık temada, 300 dpi .png olarak kaydeder.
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
