%% MOF GAZ ADSORPSİYONU – MATLAB REGRESYON PROJESİ (BİRLEŞİK KOD)
% Ders    : Kimya Mühendisliğinde Yapay Zeka
% Durum   : ADIM 0 – ADIM 2 tamamlandı (son güncelleme: 03.12.2026)
% Veri    : ARC-MOF (Zenodo 10818822, v5) – GCMC simülasyon verisi, 298 K
%           CH4 : saf metan depolama (5,8 ve 65 bar)
%           CO2 : baca gazı CO2/N2 karışımı (CO2 kısmi basıncı 0,015 ve 0,15 bar)
%           H2 ve SO2: veri setinde uygun veri olmadığı için atlandı (bkz. ADIM 0)
%
% İÇİNDEKİLER
%   ADIM 1  Bölüm 1 : 1.0 veri birleştirme, 1.1 yapı kontrolü, 1.2 tanımlayıcı istatistikler
%   ADIM 1  Bölüm 2 : 1.3 eksik veri, 1.4 aykırı değer, 1.5 dağılım, 1.6 korelasyon/VIF,
%                     1.7 basınç grafikleri, 1.8 EDA özeti
%   ADIM 1B         : MOF bazlı %80/%20 bölme ve yalnızca eğitimden ön işleme
%   ADIM 2          : Koşullu Mutual Information, tekrar filtresi (|r| > 0,90),
%                     en fazla 20 değişken, korelasyon ve VIF
%   Yerel fonksiyonlar (dosyanın sonunda)
%
% GEREKEN DOSYALAR (Masaüstü\BelgelerMATLABMOF_Projesi klasöründe; kod oraya
% kendisi geçer):
%   geometric_properties.csv, RACs.csv (veya RACs_secili.mat),
%   methane.csv + post_comb_vsa-CO2.csv  YA DA  overall_process.csv
%
% ARA KAYITLAR (her adım bir öncekinin .mat dosyasını yükleyebilir):
%   MOF_data_birlesik.mat -> MOF_data_EDA.mat -> MOF_bolunmus.mat -> MOF_ADIM2.mat
%
% ÇALIŞTIRMA: "Run" (F5) ile tümü birden ya da bölümleri sırayla
% Ctrl+Enter (Run Section) ile çalıştırabilirsiniz.


%% ======================================================================
% ADIM 1 – BÖLÜM 1: VERİ BİRLEŞTİRME + 1.1 + 1.2
% ======================================================================

%% ADIM 1 – Keşifsel Veri Analizi (EDA) | Bölüm 1: Veri birleştirme + 1.1 + 1.2
% Proje : MOF'larda CH4 ve CO2 adsorpsiyonunun regresyonla tahmini
% Veri  : ARC-MOF (Burner vd., 2023) – GCMC SİMÜLASYON verisi, T = 298 K
%         CH4 : saf metan depolama (5,8 ve 65 bar)
%         CO2 : baca gazı CO2/N2 karışımı (CO2 kısmi basıncı 0,015 ve 0,15 bar)
% Not   : Bu dosya bölümlü .m olarak yazıldı. MATLAB'da açıp
%         "Save As > MATLAB Live Code File (.mlx)" ile Live Script'e çevirebilirsiniz.
% Sürüm : R2020b veya sonrası gerekir (VariableNamingRule, renamevars).
%         İleride trainnet için R2023b veya sonrası gerekecek.
%
% GEREKEN DOSYALAR (hepsi MATLAB'ın Current Folder'ında olmalı):
%   1) geometric_properties.csv   -> X1 (gözenek/geometri)
%   2) RACs_secili.mat            -> X3 (kimya). Yoksa RACs.csv'den otomatik okunur.
%   3) methane.csv                -> CH4 hedefi + basınç
%   4) post_comb_vsa-CO2.csv      -> CO2 hedefi + basınç
%   3-4 numaralı dosyalar yoksa hedefler overall_process.csv'den türetilir (1.0c).

%% 1.0 Parametreler
% TEORİ: Tüm sabitleri (dosya adları, örneklem boyutu, tohum) tek yerde
% topluyoruz. Böylece hocanın "tekrarlanabilirlik" ilkesine uyuyoruz:
% aynı rng(42) ile kodu kim çalıştırırsa aynı MOF'ları seçer.
%
% Copilot: "Create a parameter struct holding file names, list of gases,
% number of MOFs to sample and an output folder; set rng(42)."

% --- Beyaz grafik teması (koyu MATLAB temasında da grafikler beyaz zeminli olsun) ---
set(groot, 'defaultFigureColor', 'w');   % yeni figürlerin zemini beyaz
try
    grafikAyar = settings;               % R2025a+ : grafik temasını bu oturum için açık yap
    grafikAyar.matlab.appearance.figure.GraphicsTheme.TemporaryValue = "light";
catch
end

clear; clc; close all;
rng(42);                                  % tekrarlanabilirlik (ders notu ile aynı tohum)

% --- Veri klasörü: tüm CSV'ler masaüstündeki bu klasörde. Kod oraya geçer,
%     elle import / Current Folder ayarı gerekmez. Ara .mat dosyaları ve
%     grafik klasörleri de buraya kaydedilir.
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
    error('Veri klasörü bulunamadı: %s', veriKlasoru);
end
cd(veriKlasoru);
fprintf('Çalışma klasörü: %s\n', pwd);

par.geoDosya = mofYol("geometric_properties.csv");
par.racDosya = mofYol("RACs.csv");
par.racMat   = mofYol("RACs_secili.mat");
par.gazDosya = struct('CH4', mofYol("methane.csv"), ...
                      'CO2', mofYol("post_comb_vsa-CO2.csv"));
par.gazlar   = ["CH4", "CO2"];            % H2 ve SO2 ADIM 0'da gerekçesiyle çıkarıldı
par.nMOF     = 3000;                      % iki gaz için ORTAK MOF sayısı
                                          % (3000 MOF x 2 basınç = gaz başına 6000 satır;
                                          %  GPR/SVR/SHAP için makul boyut)
par.cikti    = "EDA_cikti";               % tüm EDA grafik ve tabloları buraya
% if ~isfolder(par.cikti), mkdir(par.cikti); end   % (klasörleri artık mofYol oluşturur)

% Dosya adlarını ortak anahtara indiren yardımcı fonksiyon:
% geometri/RACs: "XXX.cif", gaz dosyaları: "XXX_repeat"  ->  "XXX"
anahtarFn = @(s) regexprep(regexprep(string(s), "_repeat$", ""), "\.cif$", "");

fprintf('Parametreler hazır. Örneklenecek ortak MOF sayısı: %d\n', par.nMOF);

%% 1.0a Geometri dosyasını oku (X1 – gözenek ve geometri)
% TEORİ: Zeo++ ile hesaplanmış 7 tanımlayıcıyı alıyoruz. Birim hücreye bağlı
% mutlak değerleri (UC_volume, ASA [Å²], AVA [Å³]) ALMIYORUZ; bunlar hücre
% büyüklüğüne bağlıdır, malzemenin kendi (yoğun/intensive) özelliği değildir.
% Sadece ARC-MOF'ta olan (hedefi hesaplanmış) ve geometrik çeşitlilik alt
% kümesindeki (bool_geo) MOF'ları tutuyoruz.
%
% Copilot: "Read only the columns filename, ARC-MOF, bool_geo, Density, gASA,
% vASA, Di, Df, POAVAg, POAVAf from geometric_properties.csv keeping original
% names, and keep rows where ARC-MOF and bool_geo are True."

if ~isfile(par.geoDosya)
    error('%s bulunamadı. Dosyayı Current Folder''a koyun.', par.geoDosya);
end

X1 = ["Density", "gASA", "vASA", "Di", "Df", "POAVAg", "POAVAf"];
geoSutun = ["filename", "ARC-MOF", "bool_geo", X1];

optsG = detectImportOptions(par.geoDosya, 'VariableNamingRule', 'preserve');
eksikSutun = setdiff(geoSutun, string(optsG.VariableNames));
if ~isempty(eksikSutun)
    error('Geometri dosyasında bulunmayan sütun(lar): %s', strjoin(eksikSutun, ', '));
end
optsG.SelectedVariableNames = cellstr(geoSutun);
optsG = setvartype(optsG, {'filename', 'ARC-MOF', 'bool_geo'}, 'string');
G = readtable(par.geoDosya, optsG);

G.MOF_ID = anahtarFn(G.filename);
G = G(G.("ARC-MOF") == "True" & G.bool_geo == "True", :);
G = removevars(G, {'filename', 'ARC-MOF', 'bool_geo'});
[~, ia] = unique(G.MOF_ID, 'stable');      % olası tekrar satırları temizle
G = G(ia, :);

fprintf('Geometri: %d MOF (ARC-MOF ve bool_geo = True)\n', height(G));

%% 1.0b Kimyasal tanımlayıcıları oku (X3 – RACs)
% TEORİ: RAC'ler (Revised Autocorrelation) metal merkezi (mc), linker (lc,
% f-lig) ve fonksiyonel grupların (func) kimyasını sayılara çevirir.
% 'D_' önekliler fark RAC'leridir (ör. metal–komşu elektronegatiflik farkı).
% 176 sütunun hepsini ADAY olarak alıyoruz; seçimi ADIM 2'de Mutual
% Information yapacak. Sütun adlarındaki '-' işaretleri MATLAB model
% fonksiyonlarında sorun çıkardığı için '_' ile değiştiriyoruz.
%
% Copilot: "Load RACs table from RACs_secili.mat, keep numeric descriptor
% columns except order_* columns, and rename them to valid MATLAB names."

if isfile(par.racMat)
    S = load(par.racMat, 'RACs');
    RACs = S.RACs;
    clear S
    fprintf('%s yüklendi.\n', par.racMat);
elseif isfile(par.racDosya)
    % --- .mat yoksa: RACs.csv'yi parça parça oku, sadece G'deki MOF'ları tut ---
    fprintf('%s yok; %s parça parça okunuyor (birkaç dakika sürebilir)...\n', ...
            par.racMat, par.racDosya);
    ds = tabularTextDatastore(par.racDosya, 'VariableNamingRule', 'preserve', ...
                              'TextType', 'string');
    ds.ReadSize = 20000;
    ds.SelectedVariableNames = ds.VariableNames(~startsWith(ds.VariableNames, "Var"));
    parcalar = {};
    reset(ds);
    while hasdata(ds)
        P = read(ds);
        tut = ismember(anahtarFn(P.filename), G.MOF_ID);
        if any(tut), parcalar{end+1} = P(tut, :); end %#ok<SAGROW>
    end
    RACs = vertcat(parcalar{:});
    clear parcalar P ds
    save(par.racMat, 'RACs', '-v7.3');      % bir dahaki sefere hızlı yükleme
    fprintf('RACs okundu ve %s olarak kaydedildi.\n', par.racMat);
else
    error('Ne %s ne de %s bulundu.', par.racMat, par.racDosya);
end

if ~ismember("filename", string(RACs.Properties.VariableNames))
    error('RACs tablosunda "filename" sütunu yok.');
end

RACs.MOF_ID = anahtarFn(RACs.filename);
adlar   = string(RACs.Properties.VariableNames);
sayisal = varfun(@isnumeric, RACs, 'OutputFormat', 'uniform');
% Tanımlayıcı = sayısal olup 'order_' (örnekleme sırası) ve 'Var' (indeks) OLMAYANLAR
racOrijinal = adlar(sayisal & ~startsWith(adlar, ["order_", "Var"]));
fprintf('RAC tanımlayıcı sayısı: %d (beklenen: 176)\n', numel(racOrijinal));

tutulacak = [racOrijinal, "MOF_ID"];
if ismember("DB_num", adlar), tutulacak = [tutulacak, "DB_num"]; end
R = RACs(:, cellstr(tutulacak));
clear RACs

% Geçerli MATLAB adları: 'mc-chi-0-all' -> 'mc_chi_0_all'
X3 = string(matlab.lang.makeValidName(strrep(racOrijinal, "-", "_")));
R  = renamevars(R, cellstr(racOrijinal), cellstr(X3));
racIsim = table(racOrijinal(:), X3(:), 'VariableNames', {'OrijinalAd', 'MATLABAdi'});

[~, ia] = unique(R.MOF_ID, 'stable');
R = R(ia, :);
fprintf('RACs: %d MOF x %d tanımlayıcı\n', height(R), numel(X3));

%% 1.0c Gaz dosyalarını oku (hedef Y ve basınç X4)
% TEORİ: Her gaz dosyasında her MOF için 2 satır var (iki basınç noktası).
% Hedef = 'mmol/g' (o basınçta 1 g MOF'un tuttuğu gaz). 'stdev' = GCMC
% simülasyon belirsizliği; GİRDİ DEĞİL, sadece "ulaşılabilecek en düşük hata"
% yorumu için saklıyoruz. v/v, wt%, molc/uc, hoa, C_v, S(g1) gibi sütunlar
% aynı simülasyonun çıktısı olduğundan OKUNMUYOR (veri sızıntısı riski).
%
% Copilot: "For each gas file read filename, T/K, p/bar, mmol/g and the first
% stdev column, rename them to valid names and add a Gas label column."

gazTab = struct();
% Gaz dosyaları (methane.csv, post_comb_vsa-CO2.csv) klasörde YOKSA hedefler
% overall_process.csv'den türetilir. ARC-MOF'ta:
%   working capacity = uptake(adsorpsiyon basıncı) - uptake(desorpsiyon basıncı)
% olduğundan düşük basınçtaki değer = uptake - working capacity.
%   CH4: methane-storage-psa  -> 65 bar (ads.) ve 5,8 bar (des.)
%   CO2: post-combustion-vsa  -> CO2 kısmi basıncı 0,15 bar ve 0,015 bar
% Bu yolda GCMC belirsizliği (stdev) yoktur -> Uptake_std = NaN (girdi değil).
par.opDosya = mofYol("overall_process.csv");
par.surec = struct( ...
    'CH4', struct('ad', "methane-storage-psa", 'pYuksek', 65,   'pDusuk', 5.8), ...
    'CO2', struct('ad', "post-combustion-vsa", 'pYuksek', 0.15, 'pDusuk', 0.015));
OP = [];                                   % overall_process.csv gerekirse BİR kez okunur

for g = par.gazlar
    f = par.gazDosya.(g);
    if isfile(f)
        % --- (a) Ham gaz dosyası varsa: orijinal yol ---
        opts = detectImportOptions(f, 'VariableNamingRule', 'preserve');
        gerekli = ["filename", "T/K", "p/bar", "mmol/g", "stdev"];
        eksikSutun = setdiff(gerekli, string(opts.VariableNames));
        if ~isempty(eksikSutun)
            error('%s dosyasında bulunmayan sütun(lar): %s', f, strjoin(eksikSutun, ', '));
        end
        opts.SelectedVariableNames = cellstr(gerekli);
        opts = setvartype(opts, 'filename', 'string');
        A = readtable(f, opts);
        A = renamevars(A, {'T/K', 'p/bar', 'mmol/g', 'stdev'}, ...
                          {'T_K', 'P_bar', 'Uptake_mmol_g', 'Uptake_std'});
    else
        % --- (b) Gaz dosyası yoksa: overall_process.csv'den türet ---
        if isempty(OP)
            if ~isfile(par.opDosya)
                error('Ne %s ne de %s bulundu.', f, par.opDosya);
            end
            fprintf('%s yok -> hedefler %s dosyasından türetiliyor (1-2 dk sürebilir)...\n', ...
                    f, par.opDosya);
            optsO = detectImportOptions(par.opDosya, 'VariableNamingRule', 'preserve');
            optsO.SelectedVariableNames = {'filename', 'process', ...
                                           'mmol/g_uptake', 'mmol/g_working_capacity'};
            optsO = setvartype(optsO, {'filename', 'process'}, 'string');
            optsO = setvartype(optsO, {'mmol/g_uptake', 'mmol/g_working_capacity'}, 'double');
            OP = readtable(par.opDosya, optsO);
        end
        s = par.surec.(g);
        B = OP(OP.process == s.ad, :);
        yuksek = B.("mmol/g_uptake");
        dusuk  = yuksek - B.("mmol/g_working_capacity");
        ok     = ~isnan(yuksek) & ~isnan(dusuk);       % iki noktası da olan MOF'lar
        B = B(ok, :); yuksek = yuksek(ok); dusuk = dusuk(ok);
        n = height(B);
        A = table([B.filename; B.filename], repmat(298, 2*n, 1), ...
                  [repmat(s.pDusuk, n, 1); repmat(s.pYuksek, n, 1)], ...
                  [dusuk; yuksek], nan(2*n, 1), ...
                  'VariableNames', {'filename', 'T_K', 'P_bar', 'Uptake_mmol_g', 'Uptake_std'});
    end
    A.MOF_ID = anahtarFn(A.filename);
    A = removevars(A, 'filename');
    A.Gas = repmat(g, height(A), 1);
    gazTab.(g) = A;

    fprintf('%s: %d satır, %d MOF | T değerleri: %s K | P değerleri: %s bar\n', ...
        g, height(A), numel(unique(A.MOF_ID)), ...
        strjoin(string(unique(A.T_K))', ', '), strjoin(string(unique(A.P_bar))', ', '));
end
clear OP B

%% 1.0d Ortak MOF kümesi, örnekleme ve birleştirme
% TEORİ: İki gaz için AYNI MOF'ları kullanıyoruz. Böylece CH4 ve CO2
% modelleri arasındaki fark yalnızca gazın fiziğinden kaynaklanır.
% Ortak küme = geometrisi + RAC'i olan VE her iki gaz dosyasında tam 2 basınç
% noktası bulunan MOF'lar. Bunlardan rng(42) ile par.nMOF tanesi seçilir.
% Not: Bu adım test/eğitim bölmesi DEĞİLDİR; hiçbir istatistik hesaplanmadığı
% için sızıntı yoktur. Bölme ADIM 1B'de MOF bazında yapılacak.
%
% Copilot: "Find MOF_IDs present in geometry, RACs and in both gas tables with
% exactly two rows, randomly sample 3000 of them and join everything into one
% long table with a Gas column."

ortak = intersect(G.MOF_ID, R.MOF_ID);
for g = par.gazlar
    sayim = groupcounts(gazTab.(g), 'MOF_ID');
    ikiNokta = sayim.MOF_ID(sayim.GroupCount == 2);
    ortak = intersect(ortak, ikiNokta);
end
fprintf('Ortak MOF sayısı (geometri + RAC + iki gazda 2 nokta): %d\n', numel(ortak));

nSec = min(par.nMOF, numel(ortak));
rng(42);
secilen = ortak(randperm(numel(ortak), nSec));

MOFtab = innerjoin(G, R, 'Keys', 'MOF_ID');
MOFtab = MOFtab(ismember(MOFtab.MOF_ID, secilen), :);

parca = cell(1, numel(par.gazlar));
for k = 1:numel(par.gazlar)
    A = gazTab.(par.gazlar(k));
    A = A(ismember(A.MOF_ID, secilen), :);
    parca{k} = innerjoin(A, MOFtab, 'Keys', 'MOF_ID');
end
data = vertcat(parca{:});
clear parca A MOFtab gazTab

% Türler: Gas -> categorical, single -> double (fitlm vb. double ister)
data.Gas = categorical(data.Gas);
if ismember("DB_num", string(data.Properties.VariableNames))
    data.DB_num = categorical(data.DB_num);
end
data = convertvars(data, @(v) isa(v, 'single'), 'double');

% X4: log10(P) terimini ekle (adsorpsiyon basınçla yaklaşık logaritmik artar)
data.log10P = log10(data.P_bar);

% T sabit mi? Sabitse X4'e GİRMEZ (yönerge kuralı)
X4 = ["P_bar", "log10P"];
for g = par.gazlar
    Tg = unique(data.T_K(data.Gas == g));
    if numel(Tg) > 1
        X4 = unique([X4, "T_K"], 'stable');
        fprintf('%s: T değişken -> X4''e eklendi.\n', g);
    else
        fprintf('%s: T sabit (%.0f K) -> girdi olarak KULLANILMAYACAK.\n', g, Tg);
    end
end

hedef = "Uptake_mmol_g";

% Sütun sırasını düzenle: kimlik | X4 | X1 | X3 | hedef
idSutun = intersect(["MOF_ID", "Gas", "DB_num", "T_K"], ...
                    string(data.Properties.VariableNames), 'stable');
data = data(:, cellstr(unique([idSutun, X4, X1, X3, hedef, "Uptake_std"], 'stable')));

save(mofYol('MOF_data_birlesik.mat'), 'data', 'X1', 'X3', 'X4', 'hedef', 'par', 'racIsim', '-v7.3');
fprintf('Birleşik veri: %d satır x %d sütun -> MOF_data_birlesik.mat\n', ...
        height(data), width(data));

%% 1.1 İçe aktarma ve yapı kontrolü
% TEORİ: Modellemeye geçmeden önce (i) boyut, (ii) veri tipleri,
% (iii) birim tutarlılığı kontrol edilir. Sayı olması gereken bir sütunun
% metin olarak okunması, modellerin sessizce hata yapmasına yol açar.
%
% Copilot: "Show size, head and summary of the merged table; check that all
% predictor columns are numeric and report the unit of the target."

if ~exist('data', 'var'), error('Önce 1.0d bölümünü çalıştırın.'); end

fprintf('\n===== 1.1 YAPI KONTROLÜ =====\n');
fprintf('Boyut: %d satır x %d sütun\n', size(data, 1), size(data, 2));
fprintf('Girdi sayıları -> X1: %d | X3: %d | X4: %d | Toplam: %d\n', ...
        numel(X1), numel(X3), numel(X4), numel(X1) + numel(X3) + numel(X4));

% Gaz ve basınç başına satır sayısı
disp(groupcounts(data, {'Gas', 'P_bar'}));
fprintf('Benzersiz MOF sayısı: %d\n', numel(unique(data.MOF_ID)));

% İlk satırlar (okunabilirlik için yalnızca X1, X4 ve hedef)
disp(head(data(:, cellstr(["MOF_ID", "Gas", X4, X1, hedef]))));

% Veri tipleri özeti
tipler = varfun(@class, data, 'OutputFormat', 'cell');
disp(groupcounts(table(string(tipler(:)), 'VariableNames', {'Tip'}), 'Tip'));

% Girdi sütunları sayısal mı? Değilse sayıya çevir ve bildir
tumX = [X1, X3, X4];
for v = tumX
    if ~isnumeric(data.(v))
        warning('%s sayısal değil (%s) -> str2double ile çevriliyor.', v, class(data.(v)));
        data.(v) = str2double(string(data.(v)));
    end
end
fprintf('Tüm %d girdi sütunu sayısal: OK\n', numel(tumX));

% Birim kontrolü
fprintf(['Hedef birimi: mmol/g (iki gaz dosyasında da aynı "mmol/g" sütunundan okundu).\n' ...
         'Birim dönüşümü GEREKMEDİ. (Referans: 1 mmol/g = 22,414 cm3(STP)/g)\n']);

summary(data(:, cellstr([X4, X1, hedef])));

%% 1.2 Tanımlayıcı istatistikler (her gaz için ayrı)
% TEORİ: Ortalama–medyan farkı ve çarpıklık (skewness) dağılımın asimetrisini,
% basıklık (kurtosis) kuyruk ağırlığını gösterir. Normal dağılımda çarpıklık
% = 0, basıklık = 3'tür. Hedefte güçlü sağa çarpıklık varsa 1.5'te log
% dönüşümünü deneyeceğiz. Not: X1 ve X3 MOF'a ait özellikler olduğundan her
% MOF iki satırda (iki basınç) tekrar eder; bu, istatistikleri değiştirmez.
%
% Copilot: "For each gas compute mean, median, std, min, max, skewness,
% kurtosis and missing count for all numeric predictors and the target;
% display X1, X4 and target, and save the full table to CSV."

if ~exist('data', 'var'), error('Önce 1.0d bölümünü çalıştırın.'); end

fprintf('\n===== 1.2 TANIMLAYICI İSTATİSTİKLER =====\n');
for g = par.gazlar
    dg = data(data.Gas == g, :);
    istTam = tanimlayiciIstatistik(dg, [X4, X1, X3, hedef]);
    writetable(istTam, mofYol("EDA_tanimlayici_istatistik_" + g + ".csv"), ...
               'WriteRowNames', true);
    fprintf('\n--- %s (X4, X1 ve hedef; tüm tablo CSV''de) ---\n', g);
    disp(istTam(cellstr([X4, X1, hedef]), :));
end

% Sabit (hiç değişmeyen) RAC sütunları: modele bilgi katmaz.
% Burada SADECE RAPORLUYORUZ; atma kararı ADIM 1B'de eğitim setinde verilecek.
sabitMi = varfun(@(x) std(x, 'omitnan') == 0, data(:, cellstr(X3)), 'OutputFormat', 'uniform');
fprintf('\nSabit RAC sütunu sayısı: %d / %d\n', sum(sabitMi), numel(X3));
if any(sabitMi), disp(X3(sabitMi)'); end

% Kategorik değişken: kaynak veritabanı (DB_num). GİRDİ DEĞİL, veri
% kökenini anlamak için (deneysel/hipotetik kaynak dağılımı).
if ismember("DB_num", string(data.Properties.VariableNames))
    mofDB = unique(data(:, {'MOF_ID', 'DB_num'}), 'rows');
    frek  = groupcounts(mofDB, 'DB_num');
    frek  = sortrows(frek, 'GroupCount', 'descend');
    disp(frek);
    azOrnek = frek.DB_num(frek.GroupCount < 30);
    if ~isempty(azOrnek)
        fprintf('30''dan az MOF içeren kaynaklar: %s\n', strjoin(string(azOrnek), ', '));
    end

    fig = figure('Name', 'EDA_DB_kaynak');
    bar(categorical(string(frek.DB_num), string(frek.DB_num)), frek.GroupCount);
    xlabel('Kaynak veritabanı (DB\_num)');
    ylabel('MOF sayısı (adet)');
    title(sprintf('CH4 ve CO2 ortak örneklemi – kaynak veritabanı dağılımı (n = %d MOF)', ...
          height(mofDB)));
    grid on
    try, theme(fig, 'light'); catch, end   % beyaz tema
    set(fig, 'Color', 'w');
    exportgraphics(fig, mofYol("EDA_DB_kaynak_dagilimi.png"), 'Resolution', 300, 'BackgroundColor', 'white');
end

fprintf('\nBölüm 1 tamamlandı. Çıktılar: %s klasörü ve MOF_data_birlesik.mat\n', par.cikti);

%% ======================================================================
% ADIM 1 – BÖLÜM 2: 1.3 – 1.8
% ======================================================================

%% ADIM 1 – Keşifsel Veri Analizi (EDA) | Bölüm 2: 1.3 – 1.8
% Ön koşul : Bölüm 1 çalıştırıldı ve MOF_data_birlesik.mat oluştu.
% Kapsam   : Eksik veri, aykırı değer, dağılım, korelasyon/VIF, basınç
%            karşılaştırması ve EDA özeti. Tüm grafikler "EDA_" önekiyle
%            par.cikti klasörüne .png olarak kaydedilir.
% KURAL    : Bu bölümde HİÇBİR değer doldurulmaz/ölçeklenmez/seçilmez.
%            EDA sadece RAPORLAR. Doldurma, ölçekleme ve sütun atma
%            ADIM 1B'de, bölmeden SONRA ve YALNIZCA eğitim setiyle yapılacak.
%            (Tek istisna: fiziksel olarak İMKÂNSIZ değerler – bunlar ölçüm/
%            hesap hatasıdır, hedefle ilgili bilgi taşımaz; burada silinir.)

%% 1.3-0 Veriyi yükle
% Copilot: "If the table 'data' is not in the workspace, load it together with
% X1, X3, X4, hedef, par and racIsim from MOF_data_birlesik.mat."

clc; close all;
if ~exist('data', 'var') || ~istable(data)
    if isfile(mofYol('MOF_data_birlesik.mat'))
        load(mofYol('MOF_data_birlesik.mat'), 'data', 'X1', 'X3', 'X4', 'hedef', 'par', 'racIsim');
        fprintf('MOF_data_birlesik.mat yüklendi: %d satır x %d sütun\n', height(data), width(data));
    else
        error('MOF_data_birlesik.mat bulunamadı. Önce Bölüm 1''i çalıştırın.');
    end
end
% if ~isfolder(par.cikti), mkdir(par.cikti); end   % (klasörleri artık mofYol oluşturur)
gazlar = par.gazlar;

% Eksen etiketleri (birimli) – grafiklerde tekrar tekrar kullanılacak
etiket = containers.Map( ...
    cellstr([X1, "P_bar", "log10P", hedef]), ...
    {'Yoğunluk (g/cm^3)', 'gASA – yüzey alanı (m^2/g)', 'vASA – hacimsel yüzey alanı (m^2/cm^3)', ...
     'Di = LCD (Å)', 'Df = PLD (Å)', 'POAVAg = gözenek hacmi (cm^3/g)', 'POAVAf = boşluk oranı (–)', ...
     'Basınç P (bar)', 'log_{10}(P / bar) (–)', 'Tutulan miktar (mmol/g)'});

%% 1.3 Eksik veri analizi
% TEORİ: Her sütundaki eksik değer sayısı ve yüzdesi raporlanır; eksiklik
% deseni (rastgele mi, belli satır/sütunlarda mı toplanmış) görselleştirilir.
% Strateji: Eksik oranı > %40 olan sütunlar çıkarılmaya aday; diğerleri
% ADIM 1B'de YALNIZCA eğitim setinden hesaplanan medyanla doldurulacak.
% Hedefi eksik olan satırlar silinir (hedefsiz satır öğretici değildir).
%
% Copilot: "Count missing values and their percentage for every predictor and
% the target in 'data', save the table as CSV, list columns with more than 40%
% missing, delete rows with missing target and plot the missingness pattern
% of ismissing(data) with imagesc."

if ~exist('data', 'var'), error('Tablo ''data'' bulunamadı.'); end

tumSutun   = [X4, X1, X3, hedef];
eksikSay   = varfun(@(x) sum(ismissing(x)), data(:, cellstr(tumSutun)), 'OutputFormat', 'uniform');
eksikYuzde = 100 * eksikSay / height(data);
eksikTablo = table(tumSutun(:), eksikSay(:), eksikYuzde(:), ...
                   'VariableNames', {'Degisken', 'EksikSayisi', 'EksikYuzde'});
eksikTablo = sortrows(eksikTablo, 'EksikSayisi', 'descend');
writetable(eksikTablo, mofYol("EDA_eksik_veri_tablosu.csv"));

fprintf('\n===== 1.3 EKSİK VERİ =====\n');
fprintf('Eksik değeri olan sütun sayısı: %d / %d\n', sum(eksikSay > 0), numel(tumSutun));
if any(eksikSay > 0)
    disp(eksikTablo(eksikTablo.EksikSayisi > 0, :));
else
    disp('Hiçbir girdi ya da hedef sütununda eksik değer yok.');
end

yuksekEksik = eksikTablo.Degisken(eksikTablo.EksikYuzde > 40);
if ~isempty(yuksekEksik)
    fprintf('%%40''tan fazla eksik -> çıkarılmaya aday: %s\n', strjoin(yuksekEksik, ', '));
else
    fprintf('%%40 eşiğini aşan sütun yok -> sütun çıkarmaya gerek yok.\n');
end

hedefEksik = ismissing(data.(hedef));
if any(hedefEksik)
    fprintf('Hedefi eksik %d satır siliniyor.\n', sum(hedefEksik));
    data(hedefEksik, :) = [];
else
    fprintf('Hedefi eksik satır yok.\n');
end
fprintf(['Doldurma stratejisi (ADIM 1B, sadece trainData): sayısal -> medyan.\n' ...
         'Kategorik girdi yok (RAC''ler sayısal), en sık değer doldurmasına gerek yok.\n']);

% Eksiklik deseni grafiği
M = ismissing(data(:, cellstr(tumSutun)));
fig = figure('Name', 'EDA_eksik_desen', 'Position', [100 100 1100 450]);
imagesc(M);
colormap(gca, [1 1 1; 0.85 0.10 0.10]);           % beyaz = dolu, kırmızı = eksik
set(gca, 'CLim', [0 1]);
xlabel(sprintf('Değişken sırası (1–%d: X4, sonra X1, sonra %d RAC, son sütun: hedef)', ...
       numel(X4), numel(X3)));
ylabel('Satır (gözlem) numarası');
title('Eksik veri deseni – CH4 ve CO2 birleşik veri (kırmızı = eksik)');
kaydet(fig, "EDA_eksik_veri_deseni.png", par.cikti);

% BEKLENEN ÇIKTI: Bölüm 1'deki 1.2 tablosunda X1, X4 ve hedefte eksik 0 idi.
% RAC'lerde eksik olup olmadığını bu bölüm gösterecek.

%% 1.4 Aykırı değerler (outliers) ve fiziksel tutarlılık
% TEORİ: İki tür "uç değer" ayırt edilir:
%  (1) Fiziksel olarak İMKÂNSIZ değerler (negatif yoğunluk, VF > 1, PLD > LCD,
%      negatif adsorpsiyon...) -> hesap hatasıdır, SİLİNİR.
%  (2) İstatistiksel olarak uç ama fiziksel olarak MÜMKÜN değerler (ör. çok
%      büyük gözenekli MOF) -> gerçek malzemelerdir, KORUNUR.
% İstatistiksel uçlar isoutlier ile (medyan ± 3 ölçekli MAD) sayılır.
% Not: X1 ve X3 MOF'a ait özelliklerdir; her MOF verde 4 kez (2 gaz x 2 basınç)
% geçtiği için X1 analizleri MOF düzeyinde (her MOF bir kez) yapılır.
%
% Copilot: "Build a one-row-per-MOF table, check physical rules (density > 0,
% 0 <= void fraction <= 1, PLD <= LCD, non-negative surface area, pore volume
% and uptake), delete MOFs that violate them, count isoutlier (median/MAD)
% outliers and draw boxcharts of geometry and of the target grouped by gas
% and pressure."

if ~exist('data', 'var'), error('Tablo ''data'' bulunamadı.'); end
fprintf('\n===== 1.4 AYKIRI DEĞERLER VE FİZİKSEL TUTARLILIK =====\n');

[~, ia] = unique(data.MOF_ID, 'stable');
mofTab  = data(ia, cellstr(["MOF_ID", X1, X3]));

% --- (1) Fiziksel kurallar (geometri, MOF düzeyinde) ---
kuralAd = ["Density <= 0"; "gASA < 0"; "vASA < 0"; "Di (LCD) <= 0"; "Df (PLD) <= 0"; ...
           "Df > Di (PLD > LCD)"; "POAVAf < 0 veya > 1"; "POAVAg < 0"];
ihlal = [mofTab.Density <= 0, mofTab.gASA < 0, mofTab.vASA < 0, mofTab.Di <= 0, ...
         mofTab.Df <= 0, mofTab.Df > mofTab.Di + 1e-6, ...
         mofTab.POAVAf < 0 | mofTab.POAVAf > 1, mofTab.POAVAg < 0];
fizikTablo = table(kuralAd, sum(ihlal, 1)', 'VariableNames', {'FizikselKural', 'IhlalEdenMOF'});
disp(fizikTablo);
imkansizMOF = mofTab.MOF_ID(any(ihlal, 2));

% --- Hedef ve basınç için fiziksel kurallar (satır düzeyinde) ---
hedefIhlal = data.(hedef) < 0 | data.P_bar <= 0;
fprintf('Negatif tutulan miktar veya P <= 0 olan satır: %d\n', sum(hedefIhlal));
imkansizMOF = unique([imkansizMOF; data.MOF_ID(hedefIhlal)]);

% --- Tutarlılık kontrolü: PV = VF / yoğunluk olmalı (tanım gereği) ---
poroz  = mofTab.POAVAg > 0;
sapma  = abs(mofTab.POAVAg(poroz) - mofTab.POAVAf(poroz) ./ mofTab.Density(poroz)) ...
         ./ mofTab.POAVAg(poroz);
fprintf('POAVAg ile POAVAf/Density arasındaki en büyük göreli sapma: %.2e\n', max(sapma));
fprintf(['  -> Sapma ~0 ise POAVAg, POAVAf ve Density birbirinden TÜRETİLMİŞTİR\n' ...
         '     (bilgi tekrarı; çoklu doğrusallık beklenir, bkz. 1.6 VIF).\n']);

% --- Gözeneksiz MOF'lar (fiziksel olarak MÜMKÜN; korunur, raporlanır) ---
sifirGozenek = mofTab.MOF_ID(mofTab.gASA == 0 & mofTab.POAVAg == 0);
fprintf('Erişilebilir yüzey alanı VE gözenek hacmi 0 olan MOF: %d (%.1f%%)\n', ...
        numel(sifirGozenek), 100 * numel(sifirGozenek) / height(mofTab));
for g = gazlar
    for p = unique(data.P_bar(data.Gas == g))'
        sec = data.Gas == g & data.P_bar == p & ismember(data.MOF_ID, sifirGozenek);
        fprintf('  %s, P = %g bar: bu MOF''larda tutulan miktar = 0 olan %d / %d\n', ...
                g, p, sum(data.(hedef)(sec) == 0), sum(sec));
    end
end

% --- İmkânsız değer içeren MOF'ları SİL (iki gazdan birlikte -> ortak küme korunur) ---
if ~isempty(imkansizMOF)
    fprintf('Fiziksel olarak imkânsız değer içeren %d MOF siliniyor.\n', numel(imkansizMOF));
    data(ismember(data.MOF_ID, imkansizMOF), :) = [];
    [~, ia] = unique(data.MOF_ID, 'stable');
    mofTab  = data(ia, cellstr(["MOF_ID", X1, X3]));
else
    fprintf('Fiziksel olarak imkânsız değer YOK -> MOF silinmedi.\n');
end

% --- (2) İstatistiksel uçlar: isoutlier (medyan/MAD) ---
aykiriX1 = varfun(@(x) sum(isoutlier(x, 'median')), mofTab(:, cellstr(X1)), 'OutputFormat', 'uniform');
aykiriTablo = table(X1(:), aykiriX1(:), 100 * aykiriX1(:) / height(mofTab), ...
                    'VariableNames', {'Degisken', 'AykiriSayisi', 'AykiriYuzde'});
fprintf('\nX1 – MOF düzeyinde isoutlier (medyan ± 3 MAD) sayıları:\n');
disp(aykiriTablo);

fprintf('Hedef – gaz ve basınç bazında isoutlier sayıları:\n');
for g = gazlar
    for p = unique(data.P_bar(data.Gas == g))'
        y = data.(hedef)(data.Gas == g & data.P_bar == p);
        fprintf('  %s, P = %g bar: %d / %d (%.1f%%)\n', g, p, ...
                sum(isoutlier(y, 'median')), numel(y), 100 * mean(isoutlier(y, 'median')));
    end
end
fprintf(['Karar: Fiziksel olarak mümkün uç değerler KORUNUR. Bunlar gerçek\n' ...
         '(ör. çok büyük gözenekli veya çok yoğun) MOF''lardır; silinirse model\n' ...
         'tam da en ilginç malzemeleri tahmin etmeyi öğrenemez.\n']);

% --- Boxchart: X1 (MOF düzeyinde) ---
fig = figure('Name', 'EDA_X1_boxchart', 'Position', [50 50 1300 600]);
tl  = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact');
for k = 1:numel(X1)
    nexttile(tl);
    boxchart(mofTab.(X1(k)));
    ylabel(etiket(char(X1(k))));
    set(gca, 'XTick', []);
    grid on
end
title(tl, sprintf('X1 geometri değişkenleri – CH4 ve CO2 ortak MOF örneklemi (n = %d MOF)', height(mofTab)));
kaydet(fig, "EDA_X1_boxchart.png", par.cikti);

% --- Boxchart: hedef, gaz ve basınç bazında (her gaz kendi ölçeğinde) ---
fig = figure('Name', 'EDA_hedef_boxchart', 'Position', [50 50 1000 450]);
tl  = tiledlayout(fig, 1, numel(gazlar), 'TileSpacing', 'compact');
for g = gazlar
    nexttile(tl);
    dg = data(data.Gas == g, :);
    boxchart(categorical(dg.P_bar), dg.(hedef));
    xlabel('Basınç P (bar)');
    ylabel(etiket(char(hedef)));
    title(sprintf('%s – tutulan miktar', g));
    grid on
end
title(tl, 'Hedef değişkenin basınca göre dağılımı (298 K, GCMC)');
kaydet(fig, "EDA_hedef_boxchart_gaz_basinc.png", par.cikti);

%% 1.5 Dağılım görselleştirme ve hedef dönüşümü
% TEORİ: Histogramlar dağılımın şeklini (simetrik, sağa çarpık, çok tepeli)
% gösterir. Sağa çarpık hedefte model, az sayıdaki büyük değerlere aşırı
% ağırlık verir; log dönüşümü dağılımı simetrikleştirir. Hedefte 0 değerler
% olduğu için log(y) yerine ln(1 + y) (log1p) kullanıyoruz.
% Not: Tüm 176 RAC için ayrı histogram okunamaz; RAC'ler için çarpıklık
% değerlerinin dağılımını ve 6 temsilci RAC'i çiziyoruz.
%
% Copilot: "Plot histograms of the geometry and pressure variables in one
% tiledlayout figure. For each gas plot histograms of the target for each
% pressure before and after log1p transformation and report skewness."

if ~exist('mofTab', 'var'), error('Önce 1.4 bölümünü çalıştırın.'); end
fprintf('\n===== 1.5 DAĞILIMLAR =====\n');

% --- X1 (MOF düzeyinde) ve X4 histogramları ---
fig = figure('Name', 'EDA_X1_X4_hist', 'Position', [50 50 1300 650]);
tl  = tiledlayout(fig, 'flow', 'TileSpacing', 'compact');
for v = X1
    nexttile(tl);
    histogram(mofTab.(v), 40);
    xlabel(etiket(char(v)));
    ylabel('MOF sayısı (adet)');
    grid on
end
for v = ["P_bar", "log10P"]
    for g = gazlar
        nexttile(tl);
        histogram(categorical(data.(v)(data.Gas == g)));
        xlabel(etiket(char(v)));
        ylabel('Satır sayısı (adet)');
        title(char(g));
    end
end
title(tl, 'Girdi değişkenlerinin dağılımı (X1: MOF düzeyinde, X4: gaz bazında) – CH4 ve CO2');
kaydet(fig, "EDA_X1_X4_histogram.png", par.cikti);

% --- Hedef: ham ve log1p, gaz ve basınç bazında ---
carpiklikTablo = table();
for g = gazlar
    dg = data(data.Gas == g, :);
    pler = unique(dg.P_bar)';
    fig = figure('Name', "EDA_hedef_hist_" + g, 'Position', [50 50 1000 650]);
    tl  = tiledlayout(fig, 2, numel(pler), 'TileSpacing', 'compact');
    for k = 1:numel(pler)                                  % üst satır: ham
        y = dg.(hedef)(dg.P_bar == pler(k));
        nexttile(tl, k);
        histogram(y, 50);
        xlabel(etiket(char(hedef))); ylabel('MOF sayısı (adet)');
        title(sprintf('%s, P = %g bar – ham (çarpıklık = %.2f)', g, pler(k), skewness(y)));
        grid on
        nexttile(tl, k + numel(pler));                     % alt satır: log1p
        histogram(log1p(y), 50);
        xlabel('ln(1 + tutulan miktar [mmol/g]) (–)'); ylabel('MOF sayısı (adet)');
        title(sprintf('%s, P = %g bar – log1p (çarpıklık = %.2f)', g, pler(k), skewness(log1p(y))));
        grid on
        carpiklikTablo = [carpiklikTablo; table(g, pler(k), skewness(y), skewness(log1p(y)), ...
            'VariableNames', {'Gaz', 'P_bar', 'Carpiklik_ham', 'Carpiklik_log1p'})]; %#ok<AGROW>
    end
    title(tl, sprintf('%s – hedefin log dönüşümü öncesi/sonrası', g));
    kaydet(fig, "EDA_hedef_histogram_log_" + g + ".png", par.cikti);
end
disp(carpiklikTablo);
fprintf(['Yorum kuralı: |çarpıklık| < 0,5 yaklaşık simetrik; 0,5–1 orta; > 1 güçlü çarpık.\n' ...
         'Dönüşüm kararı ADIM 3''te (MLR artıklarına bakarak) verilecek.\n']);

% --- Gazlar arası karşılaştırma (tek eksen: büyüklük farkını göstermek için) ---
grup = categorical(string(data.Gas) + " – " + string(data.P_bar) + " bar");
fig = figure('Name', 'EDA_gaz_karsilastirma', 'Position', [50 50 900 450]);
boxchart(grup, data.(hedef));
xlabel('Gaz – basınç');
ylabel(etiket(char(hedef)));
title('CH4 ve CO2 tutulan miktarlarının karşılaştırılması (298 K)');
grid on
kaydet(fig, "EDA_gaz_karsilastirma_boxchart.png", par.cikti);

% --- RAC'ler: sabit olmayanların çarpıklık dağılımı + 6 temsilci RAC ---
sabitRAC = X3(varfun(@(x) std(x, 'omitnan') == 0, mofTab(:, cellstr(X3)), 'OutputFormat', 'uniform'));
X3deg    = setdiff(X3, sabitRAC, 'stable');            % EDA için: değişen RAC'ler
racCarp  = varfun(@(x) skewness(x(~isnan(x))), mofTab(:, cellstr(X3deg)), 'OutputFormat', 'uniform');
fprintf('Sabit olmayan RAC sayısı: %d | |çarpıklık| > 1 olan: %d\n', numel(X3deg), sum(abs(racCarp) > 1));

temsilci = intersect(["mc_chi_0_all", "mc_chi_1_all", "D_mc_chi_1_all", ...
                      "lc_alpha_0_all", "func_chi_0_all", "f_lig_chi_0"], X3deg, 'stable');
fig = figure('Name', 'EDA_RAC_dagilim', 'Position', [50 50 1300 600]);
tl  = tiledlayout(fig, 'flow', 'TileSpacing', 'compact');
nexttile(tl);
histogram(racCarp, 40);
xlabel('RAC sütununun çarpıklığı (–)'); ylabel('RAC sütunu sayısı (adet)');
title(sprintf('%d değişen RAC''in çarpıklık dağılımı', numel(X3deg)));
grid on
for v = temsilci
    nexttile(tl);
    histogram(mofTab.(v), 40);
    xlabel(sprintf('%s (RAC, birimsiz)', strrep(v, '_', '\_')));
    ylabel('MOF sayısı (adet)');
    grid on
end
title(tl, 'X3 kimyasal tanımlayıcılar (RAC) – CH4 ve CO2 ortak MOF örneklemi');
kaydet(fig, "EDA_RAC_dagilim.png", par.cikti);

%% 1.6 İkili ilişkiler, korelasyon ve VIF
% TEORİ: Pearson korelasyonu DOĞRUSAL ilişkiyi, Spearman korelasyonu sıra
% tabanlı (MONOTON) ilişkiyi ölçer. Spearman belirgin şekilde Pearson'dan
% büyükse ilişki doğrusal olmayan ama monotondur -> doğrusal olmayan
% modellere (ağaç, GPR, sinir ağı) ihtiyaç işareti. VIF (varyans şişme
% faktörü) bir girdinin diğerleri tarafından ne kadar açıklandığını
% gösterir; VIF > 10 güçlü çoklu doğrusallıktır ve MLR katsayılarını
% kararsız yapar.
% ÖNEMLİ: Burada korelasyonlar yalnızca KEŞİF amaçlıdır. Değişken seçimi
% ADIM 2'de YALNIZCA trainData ile yapılacak.
%
% Copilot: "For each gas draw a gplotmatrix of geometry variables and the
% target grouped by pressure, plot lower-triangle Pearson and Spearman
% correlation heatmaps side by side with values in the cells, show the
% absolute correlation matrix of all varying predictors, plot the 15
% predictors with the largest |Spearman| correlation to the target, and
% compute VIF for the geometry variables."

if ~exist('X3deg', 'var'), error('Önce 1.5 bölümünü çalıştırın.'); end
fprintf('\n===== 1.6 KORELASYON VE VIF =====\n');

% --- P_bar ve log10P: 2 seviyede birebir bağlı ---
for g = gazlar
    dg = data(data.Gas == g, :);
    fprintf('%s: corr(P_bar, log10P) = %.4f\n', g, corr(dg.P_bar, dg.log10P));
end
fprintf(['  -> Sadece 2 basınç seviyesi varken log10P, P''nin doğrusal bir fonksiyonudur;\n' ...
         '     ikisi AYNI bilgiyi taşır. Korelasyon/VIF analizinde yalnızca log10P kullanıyoruz.\n']);

kisa = [X1, "log10P", hedef];                 % okunabilir küçük küme
kisaAd = [X1, "log10P", "Uptake"];

for g = gazlar
    dg = data(data.Gas == g, :);

    % (a) Scatter matrix – basınca göre renklendirilmiş
    fig = figure('Name', "EDA_scatter_matrix_" + g, 'Position', [30 30 1200 1000]);
    Xs  = dg{:, cellstr([X1, hedef])};
    grp = categorical(dg.P_bar);
    [H, ~, BigAx] = gplotmatrix(Xs, [], grp, [], '.', 4, [], 'grpbars', ...
                                cellstr(strrep([X1, "Uptake (mmol/g)"], '_', '\_')));
    legend(squeeze(H(1, 2, :)), strcat(categories(grp), " bar"), 'Location', 'eastoutside');
    title(BigAx, sprintf('%s – X1 ve tutulan miktar, basınca göre renkli', g));
    kaydet(fig, "EDA_scatter_matrix_" + g + ".png", par.cikti);

    % (b) Pearson ve Spearman – yan yana, alt üçgen
    A  = dg{:, cellstr(kisa)};
    Cp = corr(A, 'Type', 'Pearson',  'Rows', 'pairwise');
    Cs = corr(A, 'Type', 'Spearman', 'Rows', 'pairwise');
    fig = figure('Name', "EDA_korelasyon_" + g, 'Position', [30 30 1400 620]);
    tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact');
    korelasyonCiz(nexttile(tl), Cp, kisaAd, sprintf('%s – Pearson (doğrusal)', g));
    korelasyonCiz(nexttile(tl), Cs, kisaAd, sprintf('%s – Spearman (monoton)', g));
    kaydet(fig, "EDA_korelasyon_Pearson_Spearman_" + g + ".png", par.cikti);

    fark = Cs(end, 1:end-1) - Cp(end, 1:end-1);
    fprintf('%s: hedefle |Spearman| – |Pearson| farkı en büyük 3 girdi:\n', g);
    [~, o] = sort(abs(Cs(end, 1:end-1)) - abs(Cp(end, 1:end-1)), 'descend');
    for k = o(1:3)
        fprintf('   %-8s Pearson = %+.2f | Spearman = %+.2f | fark = %+.2f\n', ...
                kisaAd(k), Cp(end, k), Cs(end, k), fark(k));
    end

    % (c) Hedefle en güçlü monoton ilişkili 15 girdi (tüm değişen girdiler)
    adaylar = [X1, X3deg, "log10P"];
    rs = corr(dg{:, cellstr(adaylar)}, dg.(hedef), 'Type', 'Spearman', 'Rows', 'pairwise');
    [~, o] = sort(abs(rs), 'descend');
    ilk15 = o(1:min(15, numel(o)));
    fig = figure('Name', "EDA_spearman_top15_" + g, 'Position', [30 30 800 600]);
    barh(rs(flip(ilk15)));
    set(gca, 'YTick', 1:numel(ilk15), 'YTickLabel', adaylar(flip(ilk15)), 'TickLabelInterpreter', 'none');
    xlabel('Hedefle Spearman korelasyonu \rho (–)');
    title(sprintf('%s – hedefle en güçlü ilişkili 15 girdi (yalnızca keşif)', g));
    grid on
    kaydet(fig, "EDA_Spearman_hedef_top15_" + g + ".png", par.cikti);
end

% (d) Tüm değişen girdiler arasındaki |Pearson| korelasyonu (MOF düzeyinde)
Ctum = corr(mofTab{:, cellstr([X1, X3deg])}, 'Rows', 'pairwise');
ust  = triu(true(size(Ctum)), 1);
fprintf('\nTüm girdi çiftleri (%d girdi): |r| > 0,95 olan çift sayısı = %d / %d\n', ...
        size(Ctum, 1), sum(abs(Ctum(ust)) > 0.95), sum(ust(:)));
fig = figure('Name', 'EDA_tum_korelasyon', 'Position', [30 30 800 700]);
imagesc(abs(Ctum)); colormap(gca, parula); colorbar; set(gca, 'CLim', [0 1]);
axis square
xlabel(sprintf('Girdi sırası (1–%d: X1, sonrası: RAC)', numel(X1)));
ylabel(sprintf('Girdi sırası (1–%d: X1, sonrası: RAC)', numel(X1)));
title('Tüm girdiler arası |Pearson r| – CH4 ve CO2 ortak MOF örneklemi');
kaydet(fig, "EDA_tum_girdiler_korelasyon.png", par.cikti);

% (e) VIF – X1 (MOF düzeyinde). log10P, tasarım gereği X1'den bağımsızdır
%     (her MOF her iki basınçta yer alır) -> VIF(log10P) = 1 beklenir.
Xv = rmmissing(mofTab{:, cellstr(X1)});
R  = corrcoef(Xv);
if rcond(R) < 1e-12
    warning('Korelasyon matrisi neredeyse tekil; VIF değerleri çok büyük çıkabilir.');
end
VIF = diag(inv(R));
vifTablo = sortrows(table(X1(:), VIF, 'VariableNames', {'Degisken', 'VIF'}), 'VIF', 'descend');
disp(vifTablo);
fprintf('VIF > 10 olan X1 değişkenleri: %s\n', strjoin(vifTablo.Degisken(vifTablo.VIF > 10), ', '));

%% 1.7 MOF'a özgü görselleştirmeler
% TEORİ: Adsorpsiyon izotermi, sabit sıcaklıkta tutulan miktarın basınçla
% değişimidir. Bu veride her MOF için yalnızca 2 basınç noktası var; bu
% yüzden çizgiler gerçek izoterm değil, "iki nokta arası eğim"dir. Yine de
% hangi MOF'un basınca daha duyarlı olduğunu (gözenek dolma davranışını)
% gösterir. log10(P) ekseni, farklı mertebedeki basınçları yan yana koyar.
% Sıcaklık sabit (298 K) olduğu için farklı sıcaklık izotermleri ÇİZİLMEZ.
%
% Copilot: "Pick 6 porous MOFs spanning the range of gASA, plot uptake versus
% pressure for each gas on linear and log10 pressure axes, and draw scatter
% plots of uptake versus gASA, POAVAg, Di and Df colored by pressure."

if ~exist('mofTab', 'var'), error('Önce 1.4 bölümünü çalıştırın.'); end
fprintf('\n===== 1.7 MOF''A ÖZGÜ GRAFİKLER =====\n');
fprintf('Sıcaklık sabit (298 K) -> farklı sıcaklık karşılaştırması yapılamaz.\n');

% 6 temsilci MOF: gözenekli olanlar arasından gASA'nın %5–%95 aralığına yayılmış
porozTab = sortrows(mofTab(mofTab.gASA > 0, cellstr(["MOF_ID", "gASA"])), 'gASA');
idx      = round(linspace(0.05, 0.95, 6) * height(porozTab));
secMOF   = porozTab(idx, :);
secMOF.Etiket = "MOF " + (1:6)' + " (gASA = " + round(secMOF.gASA) + " m^2/g)";
disp(secMOF);

fig = figure('Name', 'EDA_basinc', 'Position', [30 30 1200 800]);
tl  = tiledlayout(fig, numel(gazlar), 2, 'TileSpacing', 'compact');
for g = gazlar
    for olcek = ["linear", "log"]
        ax = nexttile(tl); hold(ax, 'on');
        for k = 1:height(secMOF)
            s = data(data.Gas == g & data.MOF_ID == secMOF.MOF_ID(k), :);
            s = sortrows(s, 'P_bar');
            plot(ax, s.P_bar, s.(hedef), '-o', 'LineWidth', 1.5, 'DisplayName', secMOF.Etiket(k));
        end
        set(ax, 'XScale', olcek);
        if olcek == "linear"
            xlabel(ax, 'Basınç P (bar)');
        else
            xlabel(ax, 'Basınç P (bar, log ölçek)');
        end
        ylabel(ax, etiket(char(hedef)));
        title(ax, sprintf('%s – %s basınç ekseni', g, olcek));
        grid(ax, 'on');
        if g == gazlar(1) && olcek == "linear"
            legend(ax, 'Location', 'northwest', 'FontSize', 7);
        end
    end
end
title(tl, '6 temsilci MOF için basınç etkisi (2 nokta, 298 K)');
kaydet(fig, "EDA_basinc_karsilastirma.png", par.cikti);

% Tutulan miktar – geometri scatter grafikleri (satır: gaz, renk: basınç)
geoSec = ["gASA", "POAVAg", "Di", "Df"];
fig = figure('Name', 'EDA_scatter_geometri', 'Position', [30 30 1400 700]);
tl  = tiledlayout(fig, numel(gazlar), numel(geoSec), 'TileSpacing', 'compact');
for g = gazlar
    dg = data(data.Gas == g, :);
    pler = unique(dg.P_bar)';
    for v = geoSec
        ax = nexttile(tl); hold(ax, 'on');
        for p = pler
            s = dg.P_bar == p;
            scatter(ax, dg.(v)(s), dg.(hedef)(s), 6, 'filled', 'MarkerFaceAlpha', 0.35, ...
                    'DisplayName', sprintf('%g bar', p));
        end
        xlabel(ax, etiket(char(v)));
        ylabel(ax, etiket(char(hedef)));
        title(ax, sprintf('%s vs %s', g, v));
        grid(ax, 'on');
        if v == geoSec(1), legend(ax, 'Location', 'northwest'); end
    end
end
title(tl, 'Tutulan miktarın gözenek özellikleriyle ilişkisi – CH4 (üst) ve CO2 (alt)');
kaydet(fig, "EDA_scatter_geometri_hedef.png", par.cikti);

%% 1.8 EDA özeti ve kayıt
% TEORİ: EDA'nın amacı modellemeye girmeden önce veri kalitesini, önemli
% görünen değişkenleri, çoklu doğrusallığı ve gerekli dönüşümleri tek
% yerde toplamaktır. Aşağıdaki sayılar KODDAN hesaplanır; yorumlar bu
% sayılara göre yazılacak.
%
% Copilot: "Print a bullet-point EDA summary with data size, removed MOFs,
% missing values, constant RAC columns, highly correlated pairs, VIF > 10
% variables and target skewness, then save the cleaned table."

if ~exist('vifTablo', 'var'), error('Önce 1.6 bölümünü çalıştırın.'); end
fprintf('\n===== 1.8 EDA ÖZETİ =====\n');
fprintf('• Veri: %d satır, %d MOF, gazlar: %s\n', height(data), numel(unique(data.MOF_ID)), strjoin(gazlar, ', '));
fprintf('• Fiziksel olarak imkânsız değer nedeniyle silinen MOF: %d\n', numel(imkansizMOF));
fprintf('• Eksik değeri olan sütun: %d | %%40 üstü: %d\n', sum(eksikSay > 0), numel(yuksekEksik));
fprintf('• Gözeneksiz (gASA = PV = 0) MOF: %d (korundu)\n', numel(sifirGozenek));
fprintf('• Sabit RAC sütunu: %d -> ADIM 1B''de trainData''ya göre atılacak\n', numel(sabitRAC));
fprintf('• |r| > 0,95 olan girdi çifti: %d\n', sum(abs(Ctum(ust)) > 0.95));
fprintf('• VIF > 10 olan X1: %s\n', strjoin(vifTablo.Degisken(vifTablo.VIF > 10), ', '));
fprintf('• P_bar ve log10P birebir bağlı (2 seviye) -> modelde yalnızca log10P önerilir\n');
for k = 1:height(carpiklikTablo)
    fprintf('• %s, P = %g bar: hedef çarpıklığı ham = %.2f | log1p = %.2f\n', ...
            carpiklikTablo.Gaz(k), carpiklikTablo.P_bar(k), ...
            carpiklikTablo.Carpiklik_ham(k), carpiklikTablo.Carpiklik_log1p(k));
end

save(mofYol('MOF_data_EDA.mat'), 'data', 'X1', 'X3', 'X4', 'hedef', 'par', 'racIsim', ...
     'sabitRAC', 'X3deg', 'imkansizMOF', 'sifirGozenek', '-v7.3');
fprintf('\nTemizlenmiş veri MOF_data_EDA.mat olarak kaydedildi. Grafikler: %s\n', par.cikti);

%% ======================================================================
% ADIM 1B – SIZINTISIZ BÖLME VE ÖN İŞLEME
% ======================================================================

%% ADIM 1B – Sızıntısız bölme (MOF bazında) ve ön işleme
% Ön koşul : ADIM 1 Bölüm 2 çalıştırıldı ve MOF_data_EDA.mat oluştu.
% Çıktı    : Her gaz için trainData / testData (Chapter 2 ile aynı adlar),
%            MOF_bolunmus.mat dosyası.
%
% ALTIN KURAL (Chapter 2): Bölmeden SONRA yapılan her işlemin parametresi
% (sabit sütun listesi, medyan, ortalama, standart sapma) YALNIZCA
% trainData'dan hesaplanır ve AYNEN testData'ya uygulanır.

%% 1B.0 Veriyi yükle
% Copilot: "Load data, X1, X3, X4, hedef, par and sabitRAC from MOF_data_EDA.mat
% if they are not in the workspace, and create an output folder 'Grafikler'."

clc; close all;
if ~exist('data', 'var') || ~exist('sabitRAC', 'var')
    if isfile(mofYol('MOF_data_EDA.mat'))
        load(mofYol('MOF_data_EDA.mat'), 'data', 'X1', 'X3', 'X4', 'hedef', 'par', 'racIsim', 'sabitRAC');
        fprintf('MOF_data_EDA.mat yüklendi: %d satır, %d MOF\n', height(data), numel(unique(data.MOF_ID)));
    else
        error('MOF_data_EDA.mat bulunamadı. Önce ADIM 1 Bölüm 2''yi çalıştırın.');
    end
end
gazlar      = par.gazlar;
ciktiKlasor = "Grafikler";                 % ADIM 1B ve sonrası grafikleri
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)

%% 1B.1 MOF bazında %80 eğitim / %20 test bölmesi
% TEORİ: Chapter 2'deki "Random Holdout (cvpartition)" yöntemini kullanıyoruz,
% ancak bölmeyi SATIR değil MOF düzeyinde yapıyoruz. Neden? Her MOF verde
% 2 satır (iki basınç) olarak yer alıyor. Satır bazında bölseydik aynı MOF'un
% 5,8 bar satırı eğitime, 65 bar satırı teste düşebilirdi; model o MOF'un
% geometrisini ve kimyasını eğitimde "görmüş" olurdu -> test başarısı
% yapay olarak yüksek çıkardı (veri sızıntısı). Ayrıca iki gaz için AYNI
% test MOF'larını kullanıyoruz; böylece CH4 ve CO2 sonuçları birebir
% karşılaştırılabilir.
%
% Copilot: "Get the unique MOF_IDs of 'data', partition them 80/20 with
% cvpartition HoldOut after rng(42), and verify that no MOF appears in both
% the training and the test set."

if ~exist('data', 'var'), error('Tablo ''data'' bulunamadı.'); end

rng(42);                                          % ders notu ile aynı tohum
mofListesi = unique(data.MOF_ID);                 % alfabetik sıralı -> tekrarlanabilir
numMOF     = numel(mofListesi);
cv         = cvpartition(numMOF, 'HoldOut', 0.20);
mofTrain   = mofListesi(training(cv));
mofTest    = mofListesi(test(cv));

% Sızıntı kontrolü: hiçbir MOF iki kümede birden olmamalı
ortakMOF = intersect(mofTrain, mofTest);
if ~isempty(ortakMOF)
    error('SIZINTI: %d MOF hem eğitim hem test kümesinde!', numel(ortakMOF));
end

fprintf('\n=== 1B.1 MOF bazlı bölme tamamlandı ===\n');
fprintf('Toplam MOF      : %d\n', numMOF);
fprintf('Eğitim MOF      : %d (%.1f%%)\n', numel(mofTrain), 100 * numel(mofTrain) / numMOF);
fprintf('Test MOF        : %d (%.1f%%)\n', numel(mofTest),  100 * numel(mofTest)  / numMOF);
fprintf('Ortak MOF (sızıntı kontrolü): %d  -> OK\n', numel(ortakMOF));

%% 1B.2 Aday girdi listesi ve meta sütunlar
% TEORİ: EDA'da P_bar ile log10P arasında r = 1,0000 bulundu (yalnızca 2
% basınç seviyesi var). İkisi aynı bilgiyi taşıdığı için yalnızca log10P
% girdi olarak tutulur. log10P satır bazında hesaplanan, PARAMETRESİZ bir
% dönüşümdür (eğitimden hiçbir değer öğrenmez) -> sızıntı yaratmaz.
% MOF_ID, P_bar, Uptake_std gibi sütunlar trainData'ya KONMAZ; ayrı bir
% "meta" tabloda tutulur. Böylece Chapter 2'deki "tüm sayısal sütunlar =
% aday girdi" kodu yanlışlıkla Uptake_std'yi (hedefin belirsizliği ->
% sızıntı) girdi olarak almaz.
%
% Copilot: "Define candidate predictors as X1, X3 and log10P, and keep
% MOF_ID, Gas, P_bar, Uptake_std and DB_num in a separate metadata table."

adayGirdiler = [X1, X3, "log10P"];
metaSutun    = intersect(["MOF_ID", "Gas", "P_bar", "Uptake_std", "DB_num"], ...
                         string(data.Properties.VariableNames), 'stable');
fprintf('\nAday girdi sayısı (sabitler atılmadan önce): %d  [X1: %d, X3: %d, log10P: 1]\n', ...
        numel(adayGirdiler), numel(X1), numel(X3));
fprintf('P_bar girdi listesinden ÇIKARILDI (log10P ile r = 1).\n');

%% 1B.3 Ön işleme – her gaz için ayrı, parametreler YALNIZCA eğitimden
% TEORİ: Sıra önemlidir:
%  (a) Sabit sütunları at  : eğitimde std = 0 olan sütun bilgi taşımaz.
%  (b) Eksik değer doldur  : eğitim medyanı ile (EDA'da eksik 0 bulundu;
%                            kod yine de kuralı uygular).
%  (c) Kategorik kodlama   : girdilerimizin hepsi sayısal; kategorik bir
%                            girdi çıkarsa testte görülmeyen kategori kontrolü
%                            yapılır.
%  (d) z-score ölçekleme   : x_z = (x – μ_train) / σ_train. Hedef (mmol/g)
%                            ÖLÇEKLENMEZ; hatalar fiziksel birimde kalsın.
% Neden ölçekleme? gASA ~ 3000 m²/g, POAVAf ~ 0,6 gibi farklı mertebedeki
% girdiler SVR, GPR ve sinir ağında büyük sayılı girdiyi baskın yapar.
% (Ağaç modelleri ölçekten etkilenmez ama aynı veriyi kullanmak
% karşılaştırmayı adil kılar.) Fiziksel grafikler için ölçeklenmemiş
% kopya (trainRaw/testRaw) da saklanır.
%
% Copilot: "For each gas, split 'data' into training and test rows using the
% MOF lists, drop predictors with zero variance in the training set, impute
% missing values with training medians, z-score the predictors using the
% training mean and standard deviation, and apply the same parameters to
% the test set. Store everything in a struct 'gazVeri'."

if ~exist('mofTrain', 'var'), error('Önce 1B.1 bölümünü çalıştırın.'); end

gazVeri = struct();
ozet    = table();

for g = gazlar
    dg   = data(data.Gas == g, :);
    trIx = ismember(dg.MOF_ID, mofTrain);
    teIx = ismember(dg.MOF_ID, mofTest);

    trainRaw  = dg(trIx, cellstr([adayGirdiler, hedef]));
    testRaw   = dg(teIx, cellstr([adayGirdiler, hedef]));
    trainMeta = dg(trIx, cellstr(metaSutun));
    testMeta  = dg(teIx, cellstr(metaSutun));

    % ---- (a) Sabit sütunlar: YALNIZCA eğitim setine göre ----
    sd = varfun(@(x) std(x, 'omitnan'), trainRaw(:, cellstr(adayGirdiler)), 'OutputFormat', 'uniform');
    atilanSabit = adayGirdiler(sd == 0 | isnan(sd));
    girdiler    = setdiff(adayGirdiler, atilanSabit, 'stable');

    % ---- (b) Eksik değer doldurma: eğitim medyanı ----
    medyan = varfun(@(x) median(x, 'omitnan'), trainRaw(:, cellstr(girdiler)), 'OutputFormat', 'uniform');
    nDoldurTr = 0; nDoldurTe = 0;
    for k = 1:numel(girdiler)
        v   = girdiler(k);
        mTr = isnan(trainRaw.(v));
        mTe = isnan(testRaw.(v));
        nDoldurTr = nDoldurTr + sum(mTr);
        nDoldurTe = nDoldurTe + sum(mTe);
        trainRaw.(v)(mTr) = medyan(k);
        testRaw.(v)(mTe)  = medyan(k);                % test, EĞİTİM medyanıyla doldurulur
    end

    % ---- (c) Kategorik girdi kontrolü ----
    katMi = varfun(@(x) iscategorical(x) || isstring(x) || iscellstr(x), ...
                   trainRaw(:, cellstr(girdiler)), 'OutputFormat', 'uniform');
    if any(katMi)
        for v = girdiler(katMi)
            gorulmeyen = setdiff(unique(string(testRaw.(v))), unique(string(trainRaw.(v))));
            if ~isempty(gorulmeyen)
                warning('%s – %s: testte eğitimde olmayan kategori(ler): %s', ...
                        g, v, strjoin(gorulmeyen, ', '));
            end
        end
        error(['Kategorik girdi bulundu (%s). dummyvar kodlaması eğitim kategorileriyle ' ...
               'yapılmalı; bu blok için asistana danışın.'], strjoin(girdiler(katMi), ', '));
    end

    % ---- (d) z-score: μ ve σ YALNIZCA eğitimden ----
    Xtr   = trainRaw{:, cellstr(girdiler)};
    Xte   = testRaw{:,  cellstr(girdiler)};
    mu    = mean(Xtr, 1);
    sigma = std(Xtr, 0, 1);

    trainData = trainRaw(:, cellstr([girdiler, hedef]));
    testData  = testRaw(:,  cellstr([girdiler, hedef]));
    trainData{:, cellstr(girdiler)} = (Xtr - mu) ./ sigma;
    testData{:,  cellstr(girdiler)} = (Xte - mu) ./ sigma;   % AYNI μ, σ
    trainRaw  = trainRaw(:, cellstr([girdiler, hedef]));
    testRaw   = testRaw(:,  cellstr([girdiler, hedef]));

    % ---- Kontrol: eğitim ~N(0,1), test tam 0/1 OLMAMALI (sızıntı yok kanıtı) ----
    mTrZ = mean(trainData{:, cellstr(girdiler)}, 1);
    sTrZ = std(trainData{:, cellstr(girdiler)}, 0, 1);
    mTeZ = mean(testData{:, cellstr(girdiler)}, 1);
    fprintf('\n=== 1B.3 %s ön işleme ===\n', g);
    fprintf('Eğitim: %d satır (%d MOF) | Test: %d satır (%d MOF)\n', ...
            height(trainData), numel(unique(trainMeta.MOF_ID)), height(testData), numel(unique(testMeta.MOF_ID)));
    fprintf('Atılan sabit sütun (eğitime göre): %d | Kalan girdi: %d\n', numel(atilanSabit), numel(girdiler));
    fprintf('Doldurulan eksik değer -> eğitim: %d | test: %d\n', nDoldurTr, nDoldurTe);
    fprintf('Ölçekli eğitim: max|ortalama| = %.1e, std aralığı = [%.3f, %.3f]\n', ...
            max(abs(mTrZ)), min(sTrZ), max(sTrZ));
    fprintf('Ölçekli test  : max|ortalama| = %.3f  (0 değil -> test kendi istatistiğiyle ölçeklenmedi)\n', ...
            max(abs(mTeZ)));

    % EDA'daki sabit RAC listesiyle karşılaştır
    farkSabit = setxor(atilanSabit, sabitRAC);
    if isempty(farkSabit)
        fprintf('Atılan sabit sütunlar EDA''daki %d sabit RAC ile aynı.\n', numel(sabitRAC));
    else
        fprintf('EDA listesinden farklı sabit sütun(lar): %s\n', strjoin(farkSabit, ', '));
    end

    % ---- Sakla ----
    gazVeri.(g) = struct( ...
        'trainData', trainData, 'testData', testData, ...
        'trainRaw',  trainRaw,  'testRaw',  testRaw, ...
        'trainMeta', trainMeta, 'testMeta', testMeta, ...
        'girdiler',  girdiler,  'atilanSabit', atilanSabit, ...
        'onIsle', struct('mu', mu, 'sigma', sigma, 'medyan', medyan, 'girdiler', girdiler));

    ozet = [ozet; table(g, height(trainData), height(testData), ...
            numel(unique(trainMeta.MOF_ID)), numel(unique(testMeta.MOF_ID)), ...
            numel(girdiler), numel(atilanSabit), ...
            mean(trainData.(hedef)), mean(testData.(hedef)), ...
            'VariableNames', {'Gaz', 'EgitimSatir', 'TestSatir', 'EgitimMOF', 'TestMOF', ...
                              'GirdiSayisi', 'AtilanSabit', 'EgitimHedefOrt', 'TestHedefOrt'})]; %#ok<AGROW>
end

fprintf('\n=== 1B.3 Özet ===\n');
disp(ozet);

%% 1B.4 Görsel doğrulama: eğitim ve test dağılımları benzer mi?
% TEORİ: Rastgele bölmenin "temsil edici" olduğunu kontrol ediyoruz. Eğitim
% ve test kümelerinde hedefin dağılımı (her basınç için) birbirine benzemeli.
% Belirgin fark varsa test sonucu şansa bağlı olur.
%
% Copilot: "For each gas draw grouped boxcharts of the target by pressure,
% colored by training and test set, with labeled axes and the gas name in
% the title, and save them as png."

if ~exist('gazVeri', 'var'), error('Önce 1B.3 bölümünü çalıştırın.'); end

fig = figure('Name', 'ADIM1B_bolme_dogrulama', 'Position', [50 50 1100 450]);
tl  = tiledlayout(fig, 1, numel(gazlar), 'TileSpacing', 'compact');
for g = gazlar
    G = gazVeri.(g);
    y = [G.trainData.(hedef); G.testData.(hedef)];
    P = categorical([G.trainMeta.P_bar; G.testMeta.P_bar]);
    kume = categorical([repmat("Eğitim", height(G.trainData), 1); repmat("Test", height(G.testData), 1)]);
    nexttile(tl);
    boxchart(P, y, 'GroupByColor', kume);
    xlabel('Basınç P (bar)');
    ylabel('Tutulan miktar (mmol/g)');
    title(sprintf('%s – eğitim/test hedef dağılımı', g));
    legend('Location', 'northwest');
    grid on
end
title(tl, 'MOF bazlı %80/%20 bölmenin doğrulanması (rng = 42)');
kaydet(fig, "ADIM1B_bolme_dogrulama.png", ciktiKlasor);

%% 1B.5 Aktif gazı seç ve kaydet
% TEORİ: Chapter 2 kodları çalışma alanında 'trainData', 'testData' ve
% hedef adını bekler. Her adımı önce CH4 için çalıştıracağız; sonra yalnızca
% aktifGaz = "CO2" yapıp aynı bölümleri tekrar çalıştıracağız. (Projenin
% sonunda bu akış runGasRegression(data, targetGas) fonksiyonunda
% birleştirilecek.)
%
% Copilot: "Set aktifGaz to CH4 and copy its trainData, testData, target name
% and candidate predictors to workspace variables, then save gazVeri and the
% MOF lists to MOF_bolunmus.mat."

if ~exist('gazVeri', 'var'), error('Önce 1B.3 bölümünü çalıştırın.'); end

aktifGaz  = "CH4";                                   % CO2 için burayı değiştirin
trainData = gazVeri.(aktifGaz).trainData;
testData  = gazVeri.(aktifGaz).testData;
targetVar = char(hedef);                              % 'Uptake_mmol_g'
candidatePredictors = cellstr(gazVeri.(aktifGaz).girdiler);

save(mofYol('MOF_bolunmus.mat'), 'gazVeri', 'mofTrain', 'mofTest', 'cv', 'hedef', 'X1', 'X3', ...
     'par', 'racIsim', 'adayGirdiler', '-v7.3');
fprintf('\nAktif gaz: %s | trainData: %d x %d | testData: %d x %d\n', ...
        aktifGaz, height(trainData), width(trainData), height(testData), width(testData));
fprintf('MOF_bolunmus.mat kaydedildi. Sıradaki adım: ADIM 2 (Mutual Information).\n');

%% ======================================================================
% ADIM 2 – MUTUAL INFORMATION İLE DEĞİŞKEN SEÇİMİ
% ======================================================================

%% ADIM 2 – Mutual Information ile değişken seçimi (YALNIZCA trainData)
% Ön koşul : ADIM 1B çalıştırıldı ve MOF_bolunmus.mat oluştu.
% Çıktı    : Her gaz için 'selectedFeatures' (Chapter 2 ile aynı ad),
%            MI tabloları (CSV), grafikler ve MOF_ADIM2.mat.
%
% ALTIN KURAL (Chapter 2): Değişken seçimi YALNIZCA trainData ile yapılır.
% testData bu dosyada HİÇ kullanılmaz.

%% 2.0 Veriyi yükle ve parametreler
% TEORİ: Chapter 2'deki MI hesabını iki noktada verimize uyarlıyoruz:
%  (1) KOŞULLU MI: Veride iki basınç seviyesi var ve basınç hedefi çok güçlü
%      etkiliyor (CH4: 5,8 bar'da ~4, 65 bar'da ~15 mmol/g). Basınçları
%      karıştırıp MI hesaplarsak, bir geometri değişkeninin bilgisi bu dev
%      basınç farkının altında kaybolur. Bu yüzden MI'yı HER BASINÇTA AYRI
%      hesaplayıp ağırlıklı ortalamasını alıyoruz:
%          I(X;Y | P) = Σ_p  w_p · I(X;Y | P = p)
%      log10P bir tasarım değişkeni olduğu için (yönerge: "basınç değişkense
%      mutlaka girdi") her zaman seçilir; onun için koşulsuz MI raporlanır.
%  (2) EŞİT FREKANSLI BİNLER: Chapter 2 10 eşit GENİŞLİKLİ bin kullanır.
%      EDA'da CO2 hedefinin çarpıklığı 6,4 bulundu; eşit genişlikte binlerde
%      verinin çoğu ilk bine düşer ve MI olduğundan düşük çıkar. Bu yüzden
%      varsayılan olarak her binde eşit sayıda gözlem olan (quantile) binler
%      kullanıyoruz. Chapter 2 yöntemi için binYontemi = "esit_genislik"
%      yapmanız yeterli.
%
% Copilot: "Load gazVeri, hedef and X1 from MOF_bolunmus.mat if they are not
% in the workspace, and define numBins = 10, the binning method, the MI
% threshold ratio 0.25 and a correlation cut-off of 0.95."

clc; close all;
if ~exist('gazVeri', 'var')
    if isfile(mofYol('MOF_bolunmus.mat'))
        load(mofYol('MOF_bolunmus.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim');
        fprintf('MOF_bolunmus.mat yüklendi.\n');
    else
        error('MOF_bolunmus.mat bulunamadı. Önce ADIM 1B''yi çalıştırın.');
    end
end
gazlar      = string(fieldnames(gazVeri))';
targetVar   = char(hedef);
ciktiKlasor = "Grafikler";
% if ~isfolder(ciktiKlasor), mkdir(ciktiKlasor); end   % (klasörleri artık mofYol oluşturur)

numBins    = 10;               % Chapter 2 ile aynı
binYontemi = "esit_frekans";   % "esit_frekans" (önerilen) veya "esit_genislik" (Chapter 2)
esikOran   = 0.25;             % Chapter 2 kodu: eşik = 0,25 x maksimum MI
rKesim     = 0.90;             % |r| > 0,90 olan çiftler "aynı bilgi" (ilk çalıştırmada 0,95 idi)
maksOzellik = 20;              % log10P hariç en fazla 20 değişken (CO2'de 47 seçilip VIF 764'e çıktı)
nGoster    = 30;               % bar grafiğinde gösterilecek en iyi değişken sayısı

fprintf('Gazlar: %s | bin: %d (%s) | eşik: %.2f x maks MI | |r| kesimi: %.2f\n', ...
        strjoin(gazlar, ', '), numBins, binYontemi, esikOran, rKesim);

%% 2.1 MI skorlarının hesaplanması (yalnızca trainData)
% TEORİ: Mutual Information (karşılıklı bilgi), X'i bilmenin Y hakkındaki
% belirsizliği (Shannon entropisi) ne kadar azalttığını "bit" cinsinden
% ölçer. X ile Y bağımsızsa MI = 0'dır. Pearson korelasyonundan farkı:
% doğrusal, üstel, eşik tipi gibi HER TÜR bağımlılığı yakalar. Adsorpsiyon
% gibi doğrusal olmayan bir olayda (ör. Langmuir doygunluğu) bu önemlidir.
% Hesap Chapter 2 ile aynıdır: değişkenler 10 bine ayrılır, ortak olasılık
% P(x,y) tablosu çıkarılır, MI = Σ P(x,y)·log2[P(x,y) / (P(x)·P(y))].
%
% Copilot: "For each gas compute Shannon mutual information between every
% candidate predictor in trainData and the target, separately for each
% pressure level, and average them weighted by the share of rows. Also
% compute the pooled (unconditional) MI. Store the results in a table."

if ~exist('gazVeri', 'var'), error('gazVeri bulunamadı. 2.0 bölümünü çalıştırın.'); end

for g = gazlar
    trainData = gazVeri.(g).trainData;
    P_train   = gazVeri.(g).trainMeta.P_bar;              % basınç (meta tablodan)
    candidatePredictors = cellstr(gazVeri.(g).girdiler);
    y         = trainData.(targetVar);
    pler      = unique(P_train)';

    nAday       = numel(candidatePredictors);
    miScores    = zeros(nAday, 1);                        % koşullu MI (seçim için)
    miKosulsuz  = zeros(nAday, 1);                        % Chapter 2 tarzı (karşılaştırma)
    for i = 1:nAday
        x = trainData.(candidatePredictors{i});
        miKosulsuz(i) = shannonMI(x, y, numBins, binYontemi);
        for p = pler
            s = P_train == p;
            miScores(i) = miScores(i) + mean(s) * shannonMI(x(s), y(s), numBins, binYontemi);
        end
    end

    % log10P basınç seviyesi içinde sabittir -> koşullu MI'sı 0. Onun için
    % koşulsuz MI'yı raporlarız ve zorunlu girdi olarak işaretleriz.
    ixP = strcmp(candidatePredictors, 'log10P');
    miScores(ixP) = miKosulsuz(ixP);

    grup = string(arrayfun(@(v) degiskenGrubu(v, X1), string(candidatePredictors(:)), 'UniformOutput', false));
    miTablo = table(string(candidatePredictors(:)), grup, miScores, miKosulsuz, ...
        'VariableNames', {'Degisken', 'Grup', 'MI_kosullu_bit', 'MI_kosulsuz_bit'});
    miTablo = sortrows(miTablo, 'MI_kosullu_bit', 'descend');
    gazVeri.(g).miTablo = miTablo;

    fprintf('\n=== 2.1 %s – MI hesaplandı (%d aday, %d basınç seviyesi) ===\n', g, nAday, numel(pler));
    fprintf('log10P koşulsuz MI = %.3f bit (zorunlu girdi)\n', miScores(ixP));
    fprintf('En yüksek koşullu MI''ya sahip 10 değişken (log10P hariç):\n');
    disp(head(miTablo(miTablo.Degisken ~= "log10P", :), 10));
end

%% 2.2 Sıralı MI bar grafikleri
% TEORİ: Chapter 2'deki gibi yatay bar grafiği. 156 değişkenin hepsi
% okunamayacağı için en yüksek 30 tanesini çiziyoruz; tam liste CSV'de.
% Renkler değişken grubunu gösterir (geometri / metal / linker / fonksiyonel
% grup), böylece "bu gazı hangi tür özellik belirliyor?" sorusu grafikten
% okunabilir.
%
% Copilot: "Sort the MI scores, plot a horizontal bar chart of the top 30
% features colored by variable group, annotate the values at the end of
% each bar, and title it with the gas name and target unit."

if ~isfield(gazVeri.(gazlar(1)), 'miTablo'), error('Önce 2.1 bölümünü çalıştırın.'); end

grupSirasi = ["X1 geometri", "X4 basınç", "mc (metal)", "D_mc (metal farkı)", "lc (bağlantı atomu)", ...
              "D_lc (bağlantı farkı)", "func (fonks. grup)", "D_func (fonks. grup farkı)", ...
              "f-lig (linker)", "f (tüm yapı)"];
renkler = lines(numel(grupSirasi));

for g = gazlar
    T = gazVeri.(g).miTablo;
    writetable(T, mofYol("ADIM2_MI_tablosu_" + g + ".csv"));

    Tg = T(1:min(nGoster, height(T)), :);
    Tg = flipud(Tg);                                       % en yüksek en üstte
    fig = figure('Name', "ADIM2_MI_" + g, 'Color', 'w', 'Position', [50 50 900 750]);
    b = barh(Tg.MI_kosullu_bit, 'FaceColor', 'flat', 'EdgeColor', 'none');
    for k = 1:height(Tg)
        b.CData(k, :) = renkler(grupSirasi == Tg.Grup(k), :);
    end
    yticks(1:height(Tg));
    yticklabels(Tg.Degisken);
    set(gca, 'TickLabelInterpreter', 'none', 'Box', 'off', 'TickDir', 'out');
    xlabel('Koşullu Mutual Information I(X;Y|P) (bit)');
    title(sprintf('%s – Mutual Information ile hedef: tutulan miktar (mmol/g), ilk %d', g, height(Tg)));
    grid on
    for k = 1:height(Tg)
        text(Tg.MI_kosullu_bit(k) + max(Tg.MI_kosullu_bit) * 0.01, k, sprintf('%.3f', Tg.MI_kosullu_bit(k)), ...
             'VerticalAlignment', 'middle', 'FontSize', 8);
    end
    xlim([0, max(Tg.MI_kosullu_bit) * 1.15]);
    % Grup lejantı için görünmez yamalar
    hold on
    gorunen = intersect(grupSirasi, Tg.Grup, 'stable');
    h = gobjects(numel(gorunen), 1);
    for k = 1:numel(gorunen)
        h(k) = patch(NaN, NaN, renkler(grupSirasi == gorunen(k), :), 'DisplayName', gorunen(k));
    end
    legend(h, 'Location', 'southeast', 'Interpreter', 'none');
    hold off
    kaydet(fig, "ADIM2_MI_siralama_" + g + ".png", ciktiKlasor);
end

%% 2.3 Eşik ve tekrar (redundancy) filtresi -> selectedFeatures
% TEORİ: (a) Chapter 2 eşiği: MI >= 0,25 x (log10P hariç en yüksek MI).
% (b) EDA'da 235 girdi çiftinin |r| > 0,95 olduğunu gördük; örneğin bir RAC
%     ailesinin 0-1-2-3 derinlik sütunları neredeyse aynı bilgiyi taşıyor.
%     Hepsini birden seçmek MLR'yi kararsız yapar ve SHAP'te önemi
%     parçalara böler. Bu yüzden MI sırasına göre ilerleyip, daha önce
%     seçilmiş bir değişkenle |r| > 0,95 olan değişkeni ATLIYORUZ (daha
%     yüksek MI'lı "temsilci" kalır). Korelasyon da yalnızca trainData'dan.
% (c) log10P her zaman listede (zorunlu tasarım değişkeni).
% (d) Üst sınır: tekrar filtresinden sonra en fazla maksOzellik değişken
%     (MI sırasıyla) tutulur; ilk çalıştırmada CO2 için 47 değişken ve
%     VIF = 764 çıkması üzerine eklendi.
%
% Copilot: "Select features whose MI exceeds 25% of the maximum MI, then go
% down the ranked list and drop any feature whose absolute Pearson
% correlation with an already selected feature exceeds 0.95 on trainData.
% Always keep log10P. Store the names in 'selectedFeatures' and report which
% feature replaced each dropped one."

if ~isfield(gazVeri.(gazlar(1)), 'miTablo'), error('Önce 2.1 bölümünü çalıştırın.'); end

for g = gazlar
    T         = gazVeri.(g).miTablo;
    trainData = gazVeri.(g).trainData;

    Tx        = T(T.Degisken ~= "log10P", :);
    threshold = esikOran * max(Tx.MI_kosullu_bit);
    esikUstu  = Tx.Degisken(Tx.MI_kosullu_bit >= threshold);     % MI sırasına göre

    % (b) Tekrar filtresi: daha yüksek MI'lı bir değişkenle |r| > rKesim ise atla
    C = corr(trainData{:, cellstr(esikUstu)}, 'Rows', 'pairwise');
    tut    = false(numel(esikUstu), 1);
    yerine = strings(numel(esikUstu), 1);
    for k = 1:numel(esikUstu)
        oncekiler = find(tut);
        [rMaks, j] = max(abs(C(k, oncekiler)));
        if isempty(oncekiler) || rMaks <= rKesim
            tut(k) = true;
        else
            yerine(k) = esikUstu(oncekiler(j));
        end
    end

    % (d) Üst sınır: MI sırasına göre ilk maksOzellik temsilci kalır
    secIdx    = find(tut);
    sinirDisi = false(size(tut));
    if numel(secIdx) > maksOzellik
        sinirDisi(secIdx(maksOzellik+1:end)) = true;
        tut(sinirDisi) = false;
    end
    tekrar = ~tut & ~sinirDisi;
    selectedFeatures = [cellstr(esikUstu(tut))', {'log10P'}];

    % MI tablosuna seçim bilgisini ekle
    T.Durum = repmat("eşik altı", height(T), 1);
    T.Durum(ismember(T.Degisken, esikUstu(tekrar)))    = "tekrar (|r|>" + rKesim + ")";
    T.Durum(ismember(T.Degisken, esikUstu(sinirDisi))) = "üst sınır dışı";
    T.Temsilci = strings(height(T), 1);
    for k = find(tekrar)'
        T.Temsilci(T.Degisken == esikUstu(k)) = yerine(k);
    end
    T.Durum(ismember(T.Degisken, string(selectedFeatures))) = "SEÇİLDİ";
    gazVeri.(g).miTablo          = T;
    gazVeri.(g).selectedFeatures = selectedFeatures;
    gazVeri.(g).threshold        = threshold;
    writetable(T, mofYol("ADIM2_MI_tablosu_" + g + ".csv"));

    fprintf('\n=== 2.3 %s – değişken seçimi ===\n', g);
    fprintf('Eşik (%.2f x maks MI): %.3f bit | |r| kesimi: %.2f | üst sınır: %d\n', ...
            esikOran, threshold, rKesim, maksOzellik);
    fprintf('Eşiği geçen: %d | tekrar: %d | üst sınır dışı: %d | SEÇİLEN (log10P dahil): %d\n', ...
            numel(esikUstu), sum(tekrar), sum(sinirDisi), numel(selectedFeatures));
    disp(T(T.Durum == "SEÇİLDİ", {'Degisken', 'Grup', 'MI_kosullu_bit'}));
    if any(tekrar)
        fprintf('Tekrar nedeniyle atılanlar (ilk 15) ve yerine kalan temsilci:\n');
        D = T(startsWith(T.Durum, "tekrar"), {'Degisken', 'Temsilci', 'MI_kosullu_bit'});
        disp(head(D, 15));
    end
end

%% 2.4 Seçilen değişkenler: korelasyon ısı haritası ve VIF
% TEORİ: Filtreden sonra kalan değişkenler arasında hâlâ orta düzey
% korelasyon olabilir. VIF_j = 1 / (1 – R²_j); R²_j, j. değişkenin diğer
% seçilenlerle açıklanma oranıdır. VIF > 10 ise MLR katsayısı güvenilmez
% (ADIM 3'te Ridge/Lasso bu yüzden var). Gözenek değişkenlerinin (gASA,
% PV, VF, yoğunluk) birbirine bağlı olması fiziksel olarak beklenir:
% PV = VF / ρ (EDA'da 10^-6 hassasiyetle doğrulandı).
%
% Copilot: "For the selected features of each gas, plot a lower-triangle
% Pearson correlation heatmap on trainData and compute the VIF of each
% selected feature, listing those above 10 and plotting VIF as a bar chart
% with a reference line at 10."

if ~isfield(gazVeri.(gazlar(1)), 'selectedFeatures'), error('Önce 2.3 bölümünü çalıştırın.'); end

for g = gazlar
    selectedFeatures = gazVeri.(g).selectedFeatures;
    trainData = gazVeri.(g).trainData;
    Xs = trainData{:, selectedFeatures};

    % Korelasyon ısı haritası (seçilenler + hedef)
    C = corr([Xs, trainData.(targetVar)], 'Rows', 'pairwise');
    adlar = [string(selectedFeatures), "Uptake"];
    fig = figure('Name', "ADIM2_korelasyon_" + g, 'Color', 'w', 'Position', [50 50 900 800]);
    korelasyonCiz(gca, C, adlar, sprintf('%s – seçilen değişkenler ve hedef (trainData, Pearson)', g), ...
                  numel(adlar) <= 20);
    kaydet(fig, "ADIM2_secilen_korelasyon_" + g + ".png", ciktiKlasor);

    % VIF
    R = corrcoef(Xs);
    if rcond(R) < 1e-12
        warning('%s: korelasyon matrisi neredeyse tekil -> VIF çok büyük çıkabilir.', g);
    end
    VIF = diag(pinv(R));
    vifTablo = sortrows(table(string(selectedFeatures(:)), VIF, ...
                        'VariableNames', {'Degisken', 'VIF'}), 'VIF', 'descend');
    gazVeri.(g).vifTablo = vifTablo;
    fprintf('\n=== 2.4 %s – VIF (seçilen %d değişken) ===\n', g, numel(selectedFeatures));
    disp(vifTablo);
    yuksek = vifTablo.Degisken(vifTablo.VIF > 10);
    if isempty(yuksek)
        fprintf('VIF > 10 olan değişken yok.\n');
    else
        fprintf('VIF > 10: %s\n', strjoin(yuksek, ', '));
    end

    fig = figure('Name', "ADIM2_VIF_" + g, 'Color', 'w', 'Position', [50 50 800 600]);
    vt = flipud(vifTablo);
    barh(vt.VIF, 'FaceColor', [0.20 0.45 0.70], 'EdgeColor', 'none');
    yticks(1:height(vt)); yticklabels(vt.Degisken);
    set(gca, 'TickLabelInterpreter', 'none', 'XScale', 'log', 'Box', 'off', 'TickDir', 'out');
    xline(10, '--r', 'VIF = 10', 'LineWidth', 1.5);
    xlabel('Varyans şişme faktörü VIF (–, log ölçek)');
    title(sprintf('%s – seçilen değişkenlerin VIF değerleri (trainData)', g));
    grid on
    kaydet(fig, "ADIM2_VIF_" + g + ".png", ciktiKlasor);
end

%% 2.5 Gazlar arası karşılaştırma
% TEORİ: Aynı MOF'lar, aynı aday değişkenler -> farklı seçilen değişkenler,
% iki gazın adsorpsiyon mekanizmasının farklı olduğunu gösterir. Beklenti
% (rapor ve EDA): CH4 (apolar, yüksek basınç) -> gözenek hacmi/yüzey alanı;
% CO2 (kuadrupol, düşük basınç) -> küçük gözenek + metal/fonksiyonel grup
% kimyası (elektronegatiflik farkı = D_ RAC'leri).
%
% Copilot: "Compare the selected features of CH4 and CO2: list features
% selected for both and for only one gas, and plot a grouped bar chart of
% how many selected features fall into each variable group for each gas."

if ~isfield(gazVeri.(gazlar(1)), 'selectedFeatures'), error('Önce 2.3 bölümünü çalıştırın.'); end

fprintf('\n=== 2.5 Gazlar arası karşılaştırma ===\n');
if numel(gazlar) >= 2
    s1 = string(gazVeri.(gazlar(1)).selectedFeatures);
    s2 = string(gazVeri.(gazlar(2)).selectedFeatures);
    fprintf('İki gazda da seçilen (%d): %s\n', numel(intersect(s1, s2)), strjoin(intersect(s1, s2), ', '));
    fprintf('Yalnızca %s (%d): %s\n', gazlar(1), numel(setdiff(s1, s2)), strjoin(setdiff(s1, s2), ', '));
    fprintf('Yalnızca %s (%d): %s\n', gazlar(2), numel(setdiff(s2, s1)), strjoin(setdiff(s2, s1), ', '));
end

sayim = zeros(numel(grupSirasi), numel(gazlar));
for k = 1:numel(gazlar)
    grpSec = string(arrayfun(@(v) degiskenGrubu(v, X1), string(gazVeri.(gazlar(k)).selectedFeatures), 'UniformOutput', false));
    for j = 1:numel(grupSirasi)
        sayim(j, k) = sum(grpSec == grupSirasi(j));
    end
end
grupTablo = array2table(sayim, 'RowNames', cellstr(grupSirasi), 'VariableNames', cellstr(gazlar));
disp(grupTablo);

fig = figure('Name', 'ADIM2_grup_karsilastirma', 'Color', 'w', 'Position', [50 50 1000 500]);
bar(categorical(grupSirasi, grupSirasi), sayim);
ylabel('Seçilen değişken sayısı (adet)');
xlabel('Değişken grubu');
legend(gazlar, 'Location', 'northeast');
title('CH4 ve CO2 için seçilen değişkenlerin gruplara dağılımı (trainData, koşullu MI)');
set(gca, 'TickLabelInterpreter', 'none');
grid on
kaydet(fig, "ADIM2_grup_karsilastirma.png", ciktiKlasor);

%% 2.6 Aktif gazı ayarla ve kaydet
% Copilot: "Set aktifGaz to CH4, copy its trainData, testData and
% selectedFeatures to the workspace and save gazVeri to MOF_ADIM2.mat."

aktifGaz         = "CH4";                         % CO2 için burayı değiştirin
trainData        = gazVeri.(aktifGaz).trainData;
testData         = gazVeri.(aktifGaz).testData;
selectedFeatures = gazVeri.(aktifGaz).selectedFeatures;

save(mofYol('MOF_ADIM2.mat'), 'gazVeri', 'hedef', 'X1', 'X3', 'par', 'racIsim', ...
     'numBins', 'binYontemi', 'esikOran', 'rKesim', 'maksOzellik', '-v7.3');
fprintf('\nAktif gaz: %s | selectedFeatures: %d değişken\n', aktifGaz, numel(selectedFeatures));
fprintf('MOF_ADIM2.mat kaydedildi. Sıradaki adım: ADIM 3 (MLR baseline).\n');

%% ======================================================================
% YEREL FONKSİYONLAR (Live Script'te de dosyanın EN SONUNDA olmalı)
% ======================================================================
function S = tanimlayiciIstatistik(T, degiskenler)
% Verilen sütunlar için ortalama, medyan, std, min, maks, çarpıklık,
% basıklık ve eksik değer sayısını tek tabloda döndürür.
    degiskenler = string(degiskenler);
    n = numel(degiskenler);
    [Ortalama, Medyan, StdSapma, Min, Maks, Carpiklik, Basiklik, EksikSayisi] = deal(nan(n, 1));
    for k = 1:n
        x = double(T.(char(degiskenler(k))));
        EksikSayisi(k) = sum(isnan(x));
        x = x(~isnan(x));
        if isempty(x), continue; end
        Ortalama(k)  = mean(x);
        Medyan(k)    = median(x);
        StdSapma(k)  = std(x);
        Min(k)       = min(x);
        Maks(k)      = max(x);
        Carpiklik(k) = skewness(x);   % Statistics and Machine Learning Toolbox
        Basiklik(k)  = kurtosis(x);   % Statistics and Machine Learning Toolbox
    end
    S = table(Ortalama, Medyan, StdSapma, Min, Maks, Carpiklik, Basiklik, EksikSayisi, ...
              'RowNames', cellstr(degiskenler));
end

function mi = shannonMI(x, y, numBins, yontem)
% Chapter 2'deki Shannon MI hesabı: binle -> ortak olasılık -> Σ P log2(P/PxPy)
    xb = binle(x, numBins, yontem);
    yb = binle(y, numBins, yontem);
    ok = ~isnan(xb) & ~isnan(yb);
    xb = xb(ok); yb = yb(ok);
    if numel(xb) < 2 || numel(unique(xb)) < 2 || numel(unique(yb)) < 2
        mi = 0;
        return
    end
    Pxy  = accumarray([xb, yb], 1, [max(xb), max(yb)]) / numel(xb);
    Px   = sum(Pxy, 2);
    Py   = sum(Pxy, 1);
    PxPy = Px * Py;
    nz   = Pxy > 0;
    mi   = sum(Pxy(nz) .* log2(Pxy(nz) ./ PxPy(nz)));
end

function b = binle(v, numBins, yontem)
% Sürekli değişkeni numBins bine ayırır. Az sayıda farklı değeri olan
% (ör. 2 basınç seviyeli log10P) değişkenler doğrudan kategori sayılır.
    v = double(v(:));
    u = unique(v(~isnan(v)));
    if numel(u) <= numBins
        [~, ~, b] = unique(v);
        b = double(b);
        b(isnan(v)) = NaN;
        return
    end
    switch yontem
        case "esit_genislik"                       % Chapter 2
            b = discretize(v, numBins);
        case "esit_frekans"                        % çarpık dağılımlar için
            kenar = unique(quantile(v, linspace(0, 1, numBins + 1)));
            if numel(kenar) < 2
                b = ones(size(v));
            else
                b = discretize(v, kenar);
            end
        otherwise
            error('Bilinmeyen bin yöntemi: %s', yontem);
    end
end

function grp = degiskenGrubu(ad, X1)
% Değişken adından grubunu döndürür (sıra önemli: önce uzun önekler).
    ad = string(ad);
    if ismember(ad, X1),                 grp = "X1 geometri";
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

function korelasyonCiz(ax, C, isimler, baslik, degerYaz)
% Alt üçgen korelasyon ısı haritası (Chapter 1 stili: jet, [-1, 1]).
% degerYaz verilmezse hücrelere değerler yazılır (EDA 1.6 kullanımı).
    if nargin < 5
        degerYaz = true;
    end
    n  = size(C, 1);
    Cg = C;
    Cg(triu(true(n), 1)) = NaN;
    im = imagesc(ax, Cg);
    set(im, 'AlphaData', ~isnan(Cg));
    colormap(ax, jet);
    set(ax, 'CLim', [-1 1]);
    cb = colorbar(ax);
    cb.Label.String = 'Pearson r (–)';
    axis(ax, 'square');
    set(ax, 'XTick', 1:n, 'XTickLabel', isimler, 'YTick', 1:n, 'YTickLabel', isimler, ...
            'TickLabelInterpreter', 'none', 'FontSize', 7);
    xtickangle(ax, 60);
    if degerYaz
        for r = 1:n
            for c = 1:r
                text(ax, c, r, sprintf('%.2f', C(r, c)), 'HorizontalAlignment', 'center', 'FontSize', 7);
            end
        end
    end
    title(ax, baslik, 'Interpreter', 'none');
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
