# Mistral: son iki biti hangi projeksiyonlar gerçekten istiyor?

## Deney ön kaydı

HQKA0001 kodları ve eksik düşük bit için 2 tamamlaması değişmeyecek.
Şu ana kadar tam K-önek kaliteyi korudu; 32 Q6 projeksiyonun tümünün
son düzlemini atmak başarısızdı. Bu deney, aynı kalibrasyon maliyetiyle
her olası politikayı taramak yerine **tek projeksiyon müdahalelerinden**
eşit maliyetli bir seçim yapılıp yapılamayacağını sınar.

- Fit: WikiText train'den 32×64 hedef, tohum 620311. Kabul: yeni
  WikiText test ve Shakespeare pencereleri, her biri 64×64 hedef,
  tohumlar 620312/620313. HQRA/HQKA eski panellerinin koordinatlarını,
  eski tarihsel WikiText aralıklarını ve 64 token boşluğu dışla.
  Panellerde ortak ardışık 12 ID olmasın. Üç panel çıkarımdan önce
  mühürlenir; fit worker'a yalnız fit ID'leri verilir.
- GPU 0, aynı Matris → FP32 → GEMM yürütücüsü. Tam kol ve 32 tekil
  müdahale: ilgili Q6 matriste son iki bit yok, diğer her şey tam.
  Her matris için fit'te pencere ortalaması NLL(kısa) − NLL(tam).
  16 attention V ve 16 FFN down kendi içinde sıralanır; her rolde en
  küçük sekiz farkın son paketini atla (eşitlikte küçük blok numarası).
  Kontrol ters yarıdır. Norm, embedding, başlık değişmez. Tabloları
  kabul kayıplarını okumadan önce SHA ile kilitle. Tek aday; yeniden seçim yok.
- Birleşik müdahaleyi fit üzerinde de çalıştırıp toplamsal tahmin ile
  arasındaki farkı raporla. Gerçek modelde tam, seçili ve tamamlayıcı
  yollar iki yeni panelde koşulur. Dış kontrol sabit llama.cpp b6000
  Q4_K_M (33/33 offload). Adayın iki panelde **ayrı ayrı** hem tam
  K-önek hem dış kontrole karşı eşlenik tek yönlü %95 üst NLL sınırı
  ≤ ln(1,01), eşit-bayt tamamlayıcıya karşı üst sınır <0 olmalı. Komşu
  iki pencere bir küme; 32 küme, 10.000 örnek, PCG64 620300. Her paket
  ve H2D faturası doğrulanmalı. Bir koşul bile kaçarsa bu politika
  terfi etmez; iyi kolu ayıklamak veya bütçeyi küçültüp yeniden sınamak yok.
  Açık hedef kalite ve mantıksal dosya tasarrufu; hız, fiziksel NAND
  ve toplam VRAM iddiası yok. Başarılıysa bir sonraki adım kaynak/atlanan
  dosyalar görünmezken gerçek GPU-KV decode, sonra sistem kabulüdür.

## Sonuç: paket seçimi etkili; bu aday kalite eşiğini geçmedi

RTX 4090 GPU 0 üzerinde aynı Mistral-7B-v0.1 ile yeni 8.192 hedef
puanlandı. PPL (perplexity) düşükken daha iyi. “Ters seçim”, aynı
rollerde **tam olarak aynı bayt bütçesiyle** diğer 16 son paketi atlar;
“tam” ise hiçbirini atmaz. Dış kontrol gerçek llama.cpp b6000 Q4_K_M.

| Yeni metin (64 × 64 hedef) | Tam | Seçilen | Ters seçim | llama.cpp | Karar |
|---|---:|---:|---:|---:|---|
| WikiText test | 16,8854 | 16,9148 | 18,5839 | 17,0119 | Geçti |
| Shakespeare | 20,5288 | 20,7262 | 23,0924 | 20,6417 | Geçmedi |

| Seçilenin göreli PPL farkı: nokta tahmini / tek yönlü %95 üst sınır | Tam öneğe göre | Dış kontrole göre | Ters seçime göre |
|---|---:|---:|---:|
| WikiText | +%0,174 / +%0,674 | −%0,571 / +%0,073 | −%8,982 / −%7,429 |
| Shakespeare | +%0,962 / **+%1,754** | +%0,409 / **+%1,272** | −%10,247 / −%8,228 |

Yüzdeler eşlenik ortalama NLL farkı ve üst sınırının `100 × expm1`
dönüşümüdür; 4.096 token birbirinden bağımsız gözlemler sayılmadı.
Eşit baytta seçilen politika tersinden WikiText'te 55/64,
Shakespeare'de 56/64 pencerede daha iyiydi. Shakespeare'de *ölçülen*
kayıp iki referansa göre de %1'den küçük, ancak belirsizlik %1'den
büyük bir kaybı dışlamıyor. Bu, hasarın kesinlikle %1'i aştığı anlamına
da gelmez. Ön kayda göre **iki panelden biri yetmez**.

### Ne seçildi, ne okunmadı?

- Yalnız eğitim metnindeki 32 pencerede ölçülen tekil son-paket
  müdahalelerinden, attention V için 0, 1, 2, 9, 12, 24, 27, 31;
  FFN down için 3, 6, 9, 15, 18, 21, 24, 28 numaralı bloklar seçildi
  (sıfır tabanlı). Tekil farkların toplamı −0,010513 nat/hedef,
  birlikte ölçülen fark −0,008478; eğitimdeki bu iyileşme yeni metinde
  tam öneğe karşı tekrarlanmadı. Ek, keşifsel kontrol: eğitim pencereleri
  tek/çift sıraya ayrılıp bağımsız sıralanınca her iki rolde de sekiz
  seçimin altısı ortaktı. Bu kontrol politikayı veya kararı değiştirmedi.
- Her kol ayrı dosya görünümünde, özgün BF16/GGUF kaynağı gizliyken
  çalıştı. Tam kola 551 dosya (manifest + 65 norm + 485 aşama) görünürken
  iki kısaltılmış kolun her birine 535 dosya görünüyordu. Atlanan dosyayı
  okumak mümkün değildi. Embedding ve çıktı başlığı üç kolda da tamdı.
- 224 projeksiyonun bir ileri geçişteki hizalı dosya bedeli
  4.187.357.184 → 4.061.462.528 B: **125.894.656 B (%3,007) daha az**.
  Sıkıştırılmış H2D gövdesi 4.185.391.104 → 4.059.561.984 B:
  **120 MiB daha az**. Bunlar paket muhasebesi; fiziksel NAND baytı,
  toplam VRAM, token başına süre veya hızlanma değil. Teacher-forced FP32
  toplu geçişte KV ve TF32 kapalıydı. Üretim zamanı ölçülmedi.

### Kanıt ve yeniden denetim

Kod: `edac195` (ön kayıt, seçim, fit) ve `f368feb` (dosya görünümleri,
dış puanlayıcı ve denetim). WSL çalışma dizini `$r/ktail.q0eNje`;
Mac'te küçük kayıtlar `build/ktail-q0eNje`. Dış kontrolün her iki
paneldeki 32'şer pencerelik iki çalışmasında 33/33 katman GPU'ya
yüklendi. Ham FP32 skorlar WSL'de tutuldu; bu skorlardan CPU'da bağımsız
hesaplanan pencere kayıpları raporla 1e-11 içinde eşleşti. Mac, kopyalanan
makbuzlardan, HARP'ın hedef başına kayıplarından ve mühürlü girdilerden
seçimi, faturayı ve kararı yeniden üretti. İki denetim dosyası bayt bayt
aynı: SHA-256 `d7bf6464bdee52cc3fb516ae871d29086d6eef71e41e4e13c3f6f58648a015c3`.
Mac Python: 694 geçti, 2 platform atlaması; Mac native: 13 geçti, 20
platform atlaması. WSL: 696 Python testi geçti. Yeniden denetim (depo kökünde):

```sh
PYTHONPATH=src python scripts/audit_k_tail.py build/ktail-q0eNje \
  build/kanchor-Zb7skB/packs/manifest.json build/anchor-allocate-LRK8uR/panels \
  build/anchor-causal-jtPIT7/panels build/anchor-causal-jtPIT7/confirmation/panels \
  0535bf9e260a5f89f00ea80b2002e19ccbbd7670274d86cc3b576faa7c3f84a6
```

**Sonraki karar:** Bu politikayla hız testi veya yeni model ailesine
geçiş yok. Bu iki panel artık açık; yeni seçim için kullanılmayacak.
Sıradaki araştırma sorusu: atılan son iki biti her yerde aynı orta
değerle doldurmak yerine, yalnız eğitim aktivasyonlarından öğrenilen
küçük bir düzeltme aynı 16 dosya yokken kaliteyi korur mu? Önce ayrı
bir eğitim/doğrulama ayrımıyla ölç; düzeltmenin kendi dosya ve H2D
bedelini de tam say. Ancak bu taramayı geçen sabit bir aday için yeni
kapalı paneller aç. Bu, henüz gösterilmiş bir kazanım değil.
