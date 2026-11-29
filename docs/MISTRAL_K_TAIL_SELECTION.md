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
