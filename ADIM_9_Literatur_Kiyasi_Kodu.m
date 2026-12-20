%% MOF GAZ ADSORPSİYONU – ADIM 9: LİTERATÜR KIYASI
% Ders    : Kimya Mühendisliğinde Yapay Zeka
% Ön koşul: ADIM 5 (zorunlu), ADIM 7 (değişken önemi için) ve varsa ADIM 8.
% Çıktı   : Literatür–proje karşılaştırma tablosu (ADIM9_literatur_kiyas.csv),
%           R² karşılaştırma grafiği, değişken önemi kıyas tablosu,
%           MOF_ADIM9.mat
%
% İÇİNDEKİLER
%   9.0 Veriyi yükle
%   9.1 Literatür değerleri (kaynak, veri türü, koşul, birim)
%   9.2 Projenin sonuçları (bestModel, testData)
%   9.3 "Aynı mertebede miyiz?" – birim dönüşümü ve karşılaştırma tablosu
%   9.4 Değişken önemi: SHAP bulgularımız ve literatür
%   9.5 Grafik ve kayıt
%
% KIYAS KURALI (proje kuralı): Kıyaslar birim ve veri kaynağı farkı
% belirtilerek, "aynı mertebede miyiz?" sorusu olarak sunulur. Farklı veri
% setleri, MOF çeşitliliği, veri sayısı ve bölme yöntemi (bizde MOF bazlı)
% skorları doğrudan karşılaştırılamaz yapar.

%% 9.0 Veriyi yükle
% Copilot: "Load gazVeri from the latest available MOF_ADIM9/8/7/5 mat file."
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
adaylar = [mofYol("MOF_ADIM8.mat"), mofYol("MOF_ADIM7.mat"), mofYol("MOF_ADIM5.mat")];
kaynak = adaylar(find(arrayfun(@isfile, adaylar), 1));
if isempty(kaynak), error('MOF_ADIM5/7/8.mat bulunamadı.'); end
load(kaynak, 'gazVeri', 'hedef');
fprintf('%s yüklendi.\n', kaynak);
gazlar      = string(fieldnames(gazVeri))';
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)

%% 9.1 Literatür değerleri
% TEORİ: Aşağıdaki değerler yayınlardan elle alınmıştır. Her satırda veri
% türü (GCMC simülasyonu ya da deneysel), koşullar ve özgün birim vardır.
% CH4 için cm³(STP)/g -> mmol/g dönüşümü: 1 mmol gaz = 22,414 cm³(STP).
%
% Kaynaklar:
%  [L1] Rishi vd. (2021), Ramprasad grubu – hMOF (Wilmer), ~126 bin MOF,
%       GCMC, CH4, 298 K, 35 bar (gravimetrik); ileri beslemeli YSA.
%       Test R² = 0,992; RMSE = 9,05 cm³(STP)/g.
%  [L2] Communications Chemistry (2023) – CoRE MOF + anyon sütunlu MOF,
%       GCMC, CO2, 298 K, 40 Pa–4 kPa, Random Forest, %80/%20.
%       Geometri + kimya (benchmark) tanımlayıcıları: R² = 0,541 (40 Pa);
%       Henry katsayısı olmadan: R² = 0,69–0,742; tüm tanımlayıcılar
%       (Henry dahil): R² = 0,916.
%  [L3] Moosavi vd. (2020), Nature Communications – CoRE-2019, BW-20K;
%       GCMC, CH4 5,8/65 bar, CO2 0,15/16 bar (BİZİMLE AYNI KOŞULLAR);
%       geometrik (Zeo++) + RAC tanımlayıcılar, KRR/RF. Metrik: göreli MAE
%       ve Spearman: yüksek P'de geometri yeterli (RMAE < %5, SRCC > 0,9);
%       düşük P'de CO2 için kimya önemli. R² verilmediği için tabloda
%       yalnızca bulgu olarak yer alır.
%  [L4] Bailey vd. (2023), J. Chem. Inf. Model. – DENEYSEL veri (589
%       nokta), H2/CO2/CH4, gradyan artırmalı ağaçlar, 10 katlı CV:
%       R² = 0,864; MAE = 2,882 ağ.%.
%
% Copilot: "Create a table of literature results with source, data type,
% gas, conditions, number of structures, model, R², RMSE in the original
% unit and RMSE converted to mmol/g where possible."
%
% BEKLENEN ÇIKTI: 5 satırlık literatür tablosu.

cm3_mmol = 22.414;      % cm³(STP) / mmol
L = table( ...
  ["L1 Rishi vd. 2021"; "L2 Commun. Chem. 2023"; "L2 Commun. Chem. 2023"; "L2 Commun. Chem. 2023"; "L4 Bailey vd. 2023"], ...
  ["GCMC"; "GCMC"; "GCMC"; "GCMC"; "Deneysel"], ...
  ["CH4"; "CO2"; "CO2"; "CO2"; "H2/CO2/CH4"], ...
  ["298 K, 35 bar"; "298 K, 40 Pa"; "298 K, 40 Pa–4 kPa"; "298 K, 40 Pa"; "çeşitli T, P"], ...
  [126384; 4314; 4314; 4314; NaN], ...
  ["YSA (440 boyutlu parmak izi)"; "RF, geometri+kimya"; "RF, Henry katsayısı olmadan"; "RF, Henry dahil tüm tanımlayıcılar"; "GBDT, linker/metal/koşul"], ...
  [0.992; 0.541; 0.742; 0.916; 0.864], ...
  ["9,05 cm³(STP)/g"; "verilmedi"; "verilmedi"; "verilmedi"; "MAE 2,882 ağ.%"], ...
  [9.05 / cm3_mmol; NaN; NaN; NaN; NaN], ...
  'VariableNames', {'Kaynak', 'VeriTuru', 'Gaz', 'Kosul', 'MOF_sayisi', 'Model', ...
                    'R2', 'Hata_ozgun_birim', 'RMSE_mmolg'});
disp(L);

%% 9.2 Projenin sonuçları
% TEORİ: Bizim değerlerimiz testData üzerindedir (MOF bazlı %20, bir kez).
% ADIM 8 tablosu varsa Regression Learner satırı da gösterilir.
%
% Copilot: "Collect the best model's test RMSE and R² for each gas from the
% step-5 benchmarkTable (and step 8 if present)."
%
% BEKLENEN ÇIKTI: Gaz başına proje satırı.

P = table();
for g = gazlar
    S = gazVeri.(g).adim5.benchmarkTable;
    kosul = "298 K, 5,8 ve 65 bar";
    if g == "CO2", kosul = "298 K, CO2/N2, 0,015 ve 0,15 bar"; end
    nMOF = numel(unique([gazVeri.(g).trainMeta.MOF_ID; gazVeri.(g).testMeta.MOF_ID]));
    P = [P; table("Bu proje (ARC-MOF)", "GCMC", g, kosul, nMOF, S.Model(1), ...
                  S.Test_R2(1), sprintf("%.3f mmol/g", S.Test_RMSE(1)), S.Test_RMSE(1), ...
        'VariableNames', L.Properties.VariableNames)]; %#ok<AGROW>
end
disp(P);

%% 9.3 Karşılaştırma tablosu
% TEORİ: "Aynı mertebede" = R² farkı ~0,1'den küçük ya da RMSE oranı
% 0,3–3 arasında (log ölçekte bir mertebe içinde). Bu kaba bir ölçüttür;
% veri seti farklarını ortadan kaldırmaz.
%
% Copilot: "Combine literature and project rows into one table, add a
% comment column on whether the project is in the same order of magnitude,
% and save it as CSV."
%
% BEKLENEN ÇIKTI: Birleşik tablo ve Grafikler\ADIM9_literatur_kiyas.csv

K = [L; P];
K.Yorum = strings(height(K), 1);
for g = gazlar
    iP = find(K.Kaynak == "Bu proje (ARC-MOF)" & K.Gaz == g);
    iL = find(K.Kaynak ~= "Bu proje (ARC-MOF)" & contains(K.Gaz, g) & K.VeriTuru == "GCMC");
    for i = iL'
        dR2 = K.R2(iP) - K.R2(i);
        if ~isnan(K.RMSE_mmolg(i))
            oran = K.RMSE_mmolg(iP) / K.RMSE_mmolg(i);
            K.Yorum(i) = sprintf('Proje–literatür: ΔR² = %+.3f, RMSE oranı = %.1f', dR2, oran);
        else
            K.Yorum(i) = sprintf('Proje–literatür: ΔR² = %+.3f', dR2);
        end
    end
end
K.Yorum(K.VeriTuru == "Deneysel") = "Deneysel veri ve ağ.% birimi: yalnızca nitel kıyas";
disp(K);
writetable(K, mofYol("ADIM9_literatur_kiyas.csv"));

%% 9.4 Değişken önemi: bulgularımız ve literatür
% TEORİ: ADIM 7'de global SHAP ile grup payları hesaplandı. Literatürde
% (Moosavi vd. 2020) yüksek basınçta geometri, düşük basınçta CO2 için
% kimya öne çıkar; Rishi vd. (2021) CH4'te boşluk oranı, hacimsel yüzey
% alanı ve yoğunluğu en önemli bulmuştur. Proje yönergesindeki beklenti:
% CO2 için P ve T etkinin ~%75'i; CH4 için PLD ve gözenek hacmi kritik.
% Bizim veride T sabit (298 K) olduğundan T etkisi ölçülemez.
%
% Copilot: "If step-7 group shares exist, print the pressure, geometry and
% chemistry shares of each gas next to the literature expectation."
%
% BEKLENEN ÇIKTI: Gaz başına basınç / geometri / kimya payları ve
% Grafikler\ADIM9_onem_kiyas.csv

O = table();
for g = gazlar
    if ~isfield(gazVeri.(g), 'adim7') || ~isfield(gazVeri.(g).adim7, 'grup')
        fprintf('%s: ADIM 7 grup payları yok, 9.4 atlandı.\n', g);
        continue
    end
    Tg = gazVeri.(g).adim7.grup;
    pB = sum(Tg.SHAP_pay_yuzde(Tg.Grup == "X4 basınç"));
    pG = sum(Tg.SHAP_pay_yuzde(Tg.Grup == "X1 geometri"));
    pK = 100 - pB - pG;
    if g == "CO2"
        beklenti = "P ve T ~%75 (T bizde sabit); düşük P'de kimya önemli";
    else
        beklenti = "PLD ve gözenek hacmi kritik; yüksek P'de geometri baskın";
    end
    O = [O; table(g, pB, pG, pK, beklenti, ...
         'VariableNames', {'Gaz', 'Basinc_pay', 'Geometri_pay', 'Kimya_pay', 'Literatur_beklentisi'})]; %#ok<AGROW>
end
if ~isempty(O)
    disp(O);
    writetable(O, mofYol("ADIM9_onem_kiyas.csv"));
end

%% 9.5 Grafik ve kayıt
% Copilot: "Draw a horizontal bar chart of R² for literature and project rows,
% colored by data type, and save MOF_ADIM9.mat."
%
% BEKLENEN ÇIKTI: Grafikler\ADIM9_R2_kiyas.png ve "MOF_ADIM9.mat kaydedildi."

Kg  = K(~isnan(K.R2), :);
etk = Kg.Kaynak + " – " + Kg.Gaz + " (" + Kg.Kosul + ")";
fig = figure('Name', 'ADIM9_R2_kiyas', 'Color', 'w', 'Position', [30 30 1000 520]);
b = barh(Kg.R2, 'FaceColor', 'flat', 'EdgeColor', 'none');
renk = repmat([0.55 0.55 0.55], height(Kg), 1);                       % literatür GCMC: gri
renk(Kg.VeriTuru == "Deneysel", :) = repmat([0.85 0.60 0.25], sum(Kg.VeriTuru == "Deneysel"), 1);
renk(Kg.Kaynak == "Bu proje (ARC-MOF)", :) = repmat([0.20 0.45 0.70], sum(Kg.Kaynak == "Bu proje (ARC-MOF)"), 1);
b.CData = renk;
yticks(1:height(Kg)); yticklabels(etk);
set(gca, 'TickLabelInterpreter', 'none', 'FontSize', 8);
for k = 1:height(Kg)
    text(Kg.R2(k), k, sprintf('  %.3f', Kg.R2(k)), 'VerticalAlignment', 'middle', 'FontSize', 8);
end
xlim([0 1.1]); grid on
xlabel('R² (–)');
title({'R² kıyası: bu proje (mavi), literatür GCMC (gri), deneysel (turuncu)', ...
       'Uyarı: farklı veri setleri, koşullar ve bölme yöntemleri – yalnızca mertebe kıyası'});
kaydet(fig, "ADIM9_R2_kiyas.png", ciktiKlasor);

save(mofYol('MOF_ADIM9.mat'), 'K', 'O', 'L', 'P', '-v7.3');
fprintf('MOF_ADIM9.mat kaydedildi. Proje adımları (0–9) tamamlandı.\n');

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
