%% MOF Projesi – ADIM 10.5: Kayıp (L) – epok grafiği (tahtadaki çizim)
% Amaç : Derste tahtaya çizilen grafiği kendi YSA'mızın gerçek eğitim
%        geçmişiyle çizmek: aynı eksende eğitim (train) ve doğrulama
%        (validation) kaybı, en iyi doğrulama epoku dikey çizgiyle,
%        doğrulama kaybının yükseldiği aşırı öğrenme (overfitting) bölgesi.
% Girdi: ADIM 10.1'in kaydettiği epok geçmişi tabloları (YENİDEN EĞİTİM YOK)
%          Tablolar\ADIM_10.1_YSA_egitim_gecmis_<gaz>_<model>.csv
%          Tablolar\ADIM_10.1_YSA_dogrulama_gecmis_<gaz>_<model>.csv
% Çıktı: Grafikler\ADIM_10.5_L_epok_<gaz>_<model>.png
%
% VERİ AYRIMI (sızıntı yok):
%   Tüm veri  -> %80 trainData  +  %20 testData   (ADIM 1B, MOF bazlı, rng(42))
%   trainData -> kat 1–4 = EĞİTİM (%80)  +  kat 5 = DOĞRULAMA (%20)  (MOF bazlı)
%   testData bu grafikte HİÇ kullanılmaz; yalnızca nihai performans içindir.
%   ADIM 10.1 log'u: "eğitim 3840 satır | doğrulama 960 satır | ortak MOF: 0"

%% 10.5.0 Ayarlar ve dosya kontrolü
% TEORİ: Kayıp fonksiyonu (loss function) L, ağın her epokta en aza
% indirdiği hatadır. Bizim ağımızda L = ortalama kare hata (MSE). ADIM 10.1
% geçmişi RMSE (mmol/g) olarak kaydetti; L = RMSE^2 ile (mmol/g)^2
% biriminde MSE'ye geri çeviriyoruz. Yani y ekseni tahtadaki "L"nin ta
% kendisi.
%
% Copilot: "Read the saved per-epoch training and validation RMSE CSV files
% of ADIM 10.1 for a given gas and model, convert them to MSE loss, and
% check that both files exist before plotting."

clc; close all;
kok = fullfile(getenv('USERPROFILE'), 'Desktop', 'BelgelerMATLABMOF_Projesi', ...
               'MOF_Projesi_Duzenli', 'ADIM_10_Ogrenme_Egrileri');
if ~isfolder(kok)
    error('ADIM 10 klasörü bulunamadı: %s', kok);
end
tabloKlasor  = fullfile(kok, 'Tablolar');
grafikKlasor = fullfile(kok, 'Grafikler');
if ~isfolder(grafikKlasor), mkdir(grafikKlasor); end

gazlar  = ["CH4", "CO2"];   % ADIM 10.1'de bu iki gaz için geçmiş kaydedildi
modeller = ["N6", "T6"];    % N6: varsayılan YSA (64–32), T6: ADIM 5 ayarlı YSA
modelAdi = containers.Map({'N6', 'T6'}, {'N6 YSA (varsayılan)', 'T6 YSA (ayarlı)'});
esik = 1.10;   % son doğrulama kaybı / en düşük doğrulama kaybı > 1.10 ise
               % "belirgin aşırı öğrenme" diyoruz (L, MSE cinsinden)

%% 10.5.1 L–epok grafiği (her gaz ve model için ayrı şekil)
% TEORİ: Eğitim kaybı (mavi), ağın ağırlıklarını güncellediği veride
% ölçülür; bu yüzden epok arttıkça hep düşer. Doğrulama kaybı (kırmızı),
% ağın hiç görmediği kat 5 MOF'larında ölçülür. Başta ikisi birlikte düşer
% (ağ genel yapı–adsorpsiyon ilişkisini öğreniyor). Doğrulama kaybının en
% düşük olduğu epoktan sonra eğitim kaybı düşmeye devam edip doğrulama kaybı
% yükselmeye başlarsa ağ artık eğitim MOF'larının gürültüsünü ezberliyordur:
% aşırı öğrenme. Erken durdurma (early stopping) tam bu noktada durur.
%
% Copilot: "Plot training and validation MSE loss versus epoch on the same
% axes like a textbook overfitting sketch, mark the minimum-validation
% epoch with a vertical dashed line, shade the region after it if the
% validation loss rises, and export as png with exportgraphics."
%
% BEKLENEN ÇIKTI: Komut penceresinde her gaz/model için
%   "<gaz> <model>: en iyi doğrulama epoku = ... | L_doğ(min) = ... |
%    L_doğ(son) = ... | oran = ..."
% ve Grafikler\ADIM_10.5_L_epok_<gaz>_<model>.png (4 dosya).

for g = gazlar
    for m = modeller
        fT = fullfile(tabloKlasor, sprintf('ADIM_10.1_YSA_egitim_gecmis_%s_%s.csv', g, m));
        fV = fullfile(tabloKlasor, sprintf('ADIM_10.1_YSA_dogrulama_gecmis_%s_%s.csv', g, m));
        if ~isfile(fT) || ~isfile(fV)
            warning('%s %s için geçmiş dosyası yok, atlanıyor. Önce ADIM 10.1''i çalıştırın.', g, m);
            continue
        end
        TT = readtable(fT);   VV = readtable(fV);

        % RMSE (mmol/g) -> L = MSE ((mmol/g)^2)
        epT = TT.Epok;  LT = TT.Egitim_RMSE.^2;
        epV = VV.Epok;  LV = VV.Dogrulama_RMSE.^2;
        epV0 = epV;  LV0 = LV;                 % epok 0 = eğitimden önceki (rastgele ağ) kayıp
        LV = LV(epV >= 1);  epV = epV(epV >= 1);

        % En iyi doğrulama epoku ve aşırı öğrenme oranı
        [LVmin, iMin] = min(LV);
        epEnIyi = epV(iMin);
        oran    = LV(end) / LVmin;
        LTenIyi = LT(epT == epEnIyi);
        fprintf('%s %s: en iyi doğrulama epoku = %d | L_eğt(o epok) = %.4f | L_doğ(min) = %.4f | L_eğt(son) = %.4f | L_doğ(son) = %.4f | oran = %.3f (mmol/g)^2\n', ...
                g, m, epEnIyi, LTenIyi, LVmin, LT(end), LV(end), oran);

        % ---- Çizim ----
        fig = figure('Color', 'w', 'Position', [100 100 820 520]);
        ax  = axes(fig); hold(ax, 'on');
        mavi = [0.00 0.45 0.74];  kirmizi = [0.85 0.20 0.10];

        % Y ekseni üst sınırı: ilk epoklardaki çok büyük kayıp grafiği
        % ezmesin diye en düşük doğrulama kaybının 4 katında kesiyoruz.
        % (İlk epoklarda eğriler bu sınırın üstünden iner.)
        yUst = 4 * LVmin;

        % Aşırı öğrenme bölgesini gölgele (yalnızca belirginse)
        if oran > esik
            patch(ax, [epEnIyi epV(end) epV(end) epEnIyi], [0 0 yUst yUst], ...
                  [1 0.85 0.80], 'EdgeColor', 'none', 'FaceAlpha', 0.5, ...
                  'HandleVisibility', 'off');
            text(ax, (epEnIyi + epV(end))/2, 0.93*yUst, 'aşırı öğrenme bölgesi (overfitting)', ...
                 'HorizontalAlignment', 'center', 'Color', [0.6 0.1 0.05], 'FontWeight', 'bold');
        end

        pT = plot(ax, epT, LT, '-', 'LineWidth', 2.0, 'Color', mavi);
        pV = plot(ax, epV, LV, '-', 'LineWidth', 2.0, 'Color', kirmizi);
        plot(ax, epEnIyi, LVmin, 'ko', 'MarkerFaceColor', 'y', 'MarkerSize', 8, ...
             'HandleVisibility', 'off');
        xline(ax, epEnIyi, '--k', sprintf('en düşük doğrulama kaybı: epok %d', epEnIyi), ...
              'LineWidth', 1.2, 'LabelVerticalAlignment', 'middle', ...
              'LabelOrientation', 'aligned', 'HandleVisibility', 'off');

        % Tahtadaki gibi eğri uçlarına etiket ("train", "val")
        text(ax, epT(end), LT(end), '  eğitim (train)', 'Color', mavi, ...
             'FontWeight', 'bold', 'VerticalAlignment', 'top', 'HorizontalAlignment', 'right');
        text(ax, epV(end), LV(end), '  doğrulama (val)', 'Color', kirmizi, ...
             'FontWeight', 'bold', 'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'right');

        xlim(ax, [0 epV(end)]);  ylim(ax, [0 yUst]);
        grid(ax, 'on');  box(ax, 'off');
        xlabel(ax, 'Epok (epoch)');
        ylabel(ax, 'Kayıp L = MSE  [(mmol/g)^2]');
        title(ax, sprintf('%s – %s: kayıp (L) – epok eğrisi', g, modelAdi(char(m))));
        subtitle(ax, sprintf(['Eğitim: trainData kat 1–4 (%%80) | Doğrulama: kat 5 MOF''ları (%%20) | ' ...
                 'testData kullanılmadı | erken durdurma kapalı']));
        legend(ax, [pT pV], {'Eğitim kaybı (kat 1–4)', 'Doğrulama kaybı (kat 5)'}, ...
               'Location', 'northeast');

        kaydet(fig, sprintf('ADIM_10.5_L_epok_%s_%s.png', g, m), grafikKlasor);
    end
end

%% 10.5.2 Yorum (çıktıyı getirdikten sonra doldurulacak)
% Kayıtlı ADIM 10.1 geçmişine göre (N6 modeli, RMSE^2 ile hesaplandı):
%  - CO2 N6: doğrulama kaybı epok 18'de en düşük (~0.223 (mmol/g)^2), 200.
%    epokta ~0.291. Eğitim kaybı aynı aralıkta ~0.156'dan ~0.100'e
%    düşmeye devam ediyor. Bu, tahtadaki çizimin birebir örneği: epok 18'den
%    sonra ağ CO2 verisini ezberliyor. Fiziksel yorum: CO2 tutunması büyük
%    ölçüde kimyaya (OMS, fonksiyonel grup, metal) bağlı ve seçili
%    girdiler bu etkiyi kısmen taşıyor; ağ, açıklayamadığı MOF'a özgü
%    farkları gürültü olarak ezberlemeye başlıyor.
%  - CH4 N6: en iyi doğrulama epoku 186, son/en iyi oranı ~1.02. Belirgin
%    aşırı öğrenme yok; doğrulama kaybı ~epok 60'tan sonra düzleşiyor.
%    CH4 fiziksel adsorpsiyonu daha çok gözenek geometrisine (ASA, PV, VF,
%    LCD) bağlı ve bu girdiler modelde olduğundan ağ genellemeyi koruyor;
%    kalan hata (gap) yanlılık/eksik bilgi kaynaklı.
% Bu sayılar sizin MATLAB çıktınızla karşılaştırılarak kesinleştirilmelidir.

%% ======================================================================
% YEREL FONKSİYON
% ======================================================================
function kaydet(fig, dosyaAdi, klasor)
% Grafiği beyaz arka planla, 300 dpi .png olarak kaydeder.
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
    drawnow;
    exportgraphics(fig, fullfile(klasor, dosyaAdi), 'Resolution', 300, ...
                   'BackgroundColor', 'white');
    fprintf('  kaydedildi: %s\n', fullfile(klasor, dosyaAdi));
end
