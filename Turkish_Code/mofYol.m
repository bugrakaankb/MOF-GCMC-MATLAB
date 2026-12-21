function p = mofYol(ad)
% mofYol  Eski (düz klasör) dosya adını, düzenli klasör yapısındaki tam yola çevirir.
%
%   p = mofYol("MOF_ADIM3.mat")
%       -> ...\MOF_Projesi_Duzenli\ADIM_03_Dogrusal_Model\Veri_mat\ADIM_3.6_MOF_ADIM3.mat
%   p = mofYol("ADIM4_parity_CH4.png")
%       -> ...\ADIM_04_Dogrusal_Olmayan_Modeller\Grafikler\ADIM_4.3_parity_CH4.png
%   p = mofYol(fullfile("ADIM4_ara", "CH4_N1.mat"))
%       -> ...\ADIM_04_Dogrusal_Olmayan_Modeller\Veri_mat\Ara_Sonuclar\ADIM_4.1_CH4_N1.mat
%
% Kodlar dosyaları hâlâ eski adlarıyla ister; bu fonksiyon her adı, kodda
% üretildiği alt bölümün numarasıyla (ör. ADIM_1.6_...) doğru klasöre yönlendirir.
% Hedef klasör yoksa oluşturulur. Fonksiyon, MOF_Projesi_Duzenli kök klasöründe durur.

    kok = string(fileparts(mfilename('fullpath')));      % MOF_Projesi_Duzenli
    ad  = string(ad);
    [ustKlasor, isim, uz] = fileparts(ad);
    dosya = isim + uz;
    [~, ustAd] = fileparts(ustKlasor);

    % Adım numarası -> klasör adı
    adimKlasor = containers.Map( ...
        {'0','1','1B','2','3','4','5','6','7','8','9','10'}, ...
        {'ADIM_00_Ham_Veri','ADIM_01_EDA','ADIM_01B_Sizintisiz_Bolme','ADIM_02_MI_Degisken_Secimi', ...
         'ADIM_03_Dogrusal_Model','ADIM_04_Dogrusal_Olmayan_Modeller','ADIM_05_Hiperparametre_Optimizasyonu', ...
         'ADIM_06_Performans_Tanilama','ADIM_07_Aciklanabilirlik_SHAP','ADIM_08_Regression_Learner', ...
         'ADIM_09_Literatur_Kiyasi','ADIM_10_Ogrenme_Egrileri'});

    % Kurallar: {düzenli ifade, adım, alt bölüm, silinecek önek}
    kural = {
        '^(geometric_properties|overall_process|RACs|methane|post_comb_vsa-CO2)\.csv$', '0', '', ''
        '^EDA_(DB_kaynak_dagilimi|tanimlayici_istatistik)',                     '1',  '1.2',  ''
        '^EDA_eksik_veri',                                                      '1',  '1.3',  ''
        '^EDA_(X1_boxchart|hedef_boxchart)',                                    '1',  '1.4',  ''
        '^EDA_(X1_X4_histogram|hedef_histogram|gaz_karsilastirma|RAC_dagilim)', '1',  '1.5',  ''
        '^EDA_(scatter_matrix|korelasyon_Pearson|Spearman_hedef|tum_girdiler)', '1',  '1.6',  ''
        '^EDA_(basinc_karsilastirma|scatter_geometri)',                         '1',  '1.7',  ''
        '^RACs_secili\.mat$',                                                   '1',  '1.0b', ''
        '^MOF_data_birlesik\.mat$',                                             '1',  '1.0d', ''
        '^MOF_data_EDA\.mat$',                                                  '1',  '1.8',  ''
        '^ADIM1B_bolme',                                                        '1B', '1B.4', 'ADIM1B_'
        '^MOF_bolunmus\.mat$',                                                  '1B', '1B.5', ''
        '^ADIM2_MI_siralama',                                                   '2',  '2.2',  'ADIM2_'
        '^ADIM2_MI_tablosu',                                                    '2',  '2.3',  'ADIM2_'
        '^ADIM2_(secilen_korelasyon|VIF)',                                      '2',  '2.4',  'ADIM2_'
        '^ADIM2_grup',                                                          '2',  '2.5',  'ADIM2_'
        '^MOF_ADIM2\.mat$',                                                     '2',  '2.6',  ''
        '^ADIM3_sonuc',                                                         '3',  '3.4',  'ADIM3_'
        '^ADIM3_(parity|artik|lambda|lasso)',                                   '3',  '3.5',  'ADIM3_'
        '^ADIM3_ozet',                                                          '3',  '3.6',  'ADIM3_'
        '^MOF_ADIM3\.mat$',                                                     '3',  '3.6',  ''
        '^ADIM4_(benchmark|sonuc)',                                             '4',  '4.2',  'ADIM4_'
        '^ADIM4_(CV|parity|artik)',                                             '4',  '4.3',  'ADIM4_'
        '^ADIM4_ozet',                                                          '4',  '4.4',  'ADIM4_'
        '^MOF_ADIM4\.mat$',                                                     '4',  '4.4',  ''
        '^ADIM5_(benchmark|hiperparametre)',                                    '5',  '5.3',  'ADIM5_'
        '^ADIM5_(yakinsama|CV|parity)',                                         '5',  '5.4',  'ADIM5_'
        '^ADIM5_ozet',                                                          '5',  '5.5',  'ADIM5_'
        '^MOF_ADIM5\.mat$',                                                     '5',  '5.5',  ''
        '^ADIM6_parity_artik',                                                  '6',  '6.1',  'ADIM6_'
        '^ADIM6_artik_dagilim',                                                 '6',  '6.2',  'ADIM6_'
        '^ADIM6_(tani|ceyreklik|basinc)',                                       '6',  '6.3',  'ADIM6_'
        '^ADIM6_ozet',                                                          '6',  '6.4',  'ADIM6_'
        '^MOF_ADIM6\.mat$',                                                     '6',  '6.4',  ''
        '^ADIM7_yerel',                                                         '7',  '7.1',  'ADIM7_'
        '^ADIM7_global',                                                        '7',  '7.2',  'ADIM7_'
        '^ADIM7_permutasyon',                                                   '7',  '7.3',  'ADIM7_'
        '^ADIM7_grup',                                                          '7',  '7.4',  'ADIM7_'
        '^MOF_ADIM7\.mat$',                                                     '7',  '7.5',  ''
        '^ADIM8_RL',                                                            '8',  '8.2K', 'ADIM8_'
        '^ADIM8_(benchmark|parity)',                                            '8',  '8.3',  'ADIM8_'
        '^MOF_ADIM8\.mat$',                                                     '8',  '8.4',  ''
        '^ADIM9_literatur',                                                     '9',  '9.3',  'ADIM9_'
        '^ADIM9_onem',                                                          '9',  '9.4',  'ADIM9_'
        '^ADIM9_R2',                                                            '9',  '9.5',  'ADIM9_'
        '^MOF_ADIM9\.mat$',                                                     '9',  '9.5',  ''
        '^ADIM10_YSA',                                                          '10', '10.1', 'ADIM10_'
        '^ADIM10_(agac|LSBoost|RF)',                                            '10', '10.2', 'ADIM10_'
        '^ADIM10_ogrenme',                                                      '10', '10.3', 'ADIM10_'
        '^ADIM10_asiri',                                                        '10', '10.4', 'ADIM10_'
        '^MOF_ADIM10\.mat$',                                                    '10', '10.4', ''
    };

    % Dosya türüne göre alt klasör
    switch lower(uz)
        case ".png", tur = "Grafikler";
        case ".csv", tur = "Tablolar";
        case ".mat", tur = "Veri_mat";
        otherwise,   tur = "Diger";
    end

    if ustAd == "ADIM4_ara" || ustAd == "ADIM5_ara"
        % Ara sonuçlar (model başına kayıtlar): 4.1 ve 5.1 bölümleri
        adim = extractBetween(ustAd, "ADIM", "_ara");
        alt  = adim + ".1";
        klasor = fullfile(kok, adimKlasor(char(adim)), "Veri_mat", "Ara_Sonuclar");
        yeniAd = "ADIM_" + alt + "_" + dosya;
    else
        bulundu = false;
        for k = 1:size(kural, 1)
            if ~isempty(regexp(dosya, kural{k,1}, 'once'))
                bulundu = true; break
            end
        end
        if ~bulundu
            warning('mofYol:bilinmeyen', ...
                '"%s" için kural yok; MOF_Projesi_Duzenli\\Diger klasörüne yazılıyor.', dosya);
            klasor = fullfile(kok, "Diger");
            yeniAd = dosya;
        elseif kural{k,2} == "0"
            klasor = fullfile(kok, adimKlasor('0'));        % ham veri: ad değişmez
            yeniAd = dosya;
        else
            klasor = fullfile(kok, adimKlasor(kural{k,2}), tur);
            kalan  = dosya;
            onek   = string(kural{k,4});
            if strlength(onek) > 0 && startsWith(kalan, onek)
                kalan = extractAfter(kalan, strlength(onek));
            end
            yeniAd = "ADIM_" + string(kural{k,3}) + "_" + kalan;
        end
    end

    if ~isfolder(klasor), mkdir(klasor); end
    p = string(fullfile(klasor, yeniAd));
end
