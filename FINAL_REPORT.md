# Akıllı Teknik Destek ve Arıza Yönetimi Sistemi — Final Raporu

**Rapor sürümü:** 1.0
**Değerlendirme tarihi:** 24 Aralık 2026
**Kapsam:** Uygulama, Türkçe test kümesi, bilgi tabanı ve deney düzeneği

## 1. Özet

Bu proje, destek taleplerini sınıflandıran, ekip öneren, ilgili teknik
belgeleri getiren ve kaynakla desteklenmeyen veya risk taşıyan işlemleri insan
incelemesine bırakan yerel bir FastAPI uygulamasıdır. Kimlik doğrulama, rol
yetkileri, onay kuyruğu, SLA, denetim izi ve kullanıcı geri bildirimi
uygulanmıştır.

Önceki değerlendirmedeki başlıca eksikleri gidermek için bilgi tabanı 42
Türkçe belgeye, altı kategoriye dengeli test kümesi 102 kayda çıkarılmış;
belge düzeyinde getirim etiketleri, Critic hata nedenleri ve Wilson %95 güven
aralıkları eklenmiştir. Ajan akışında sınırlı bir yeniden arama, takip sorusu
ve yalnızca modelin seçebildiği salt-okunur sahte tanılama aracı vardır.

Genel değişiklik incelemesinde üç hata giderildi: veri kümesi kapasitesini
aşan benchmark isteğinin sessizce küçültülmesi engellendi; haftalık çözüm
ölçümleri gerçek `resolved_at` alanına bağlandı; çözülen/reddedilen kayıtların
yeniden analizle durumlarının bozulması önlendi. Bu düzeltmeler için eklenen
testler App Control engeli yüzünden henüz çalıştırılamadı.

**Ölçüm sınırı:** Bu çalışma ortamında test komutu scikit-learn'ün yerel
`_random` DLL'ini yüklerken Windows Uygulama Denetimi tarafından engellendi.
Bu nedenle güncel sınıflandırıcı sonuçları ve LLM içeren iki yeni kıyaslama
burada çalıştırılamadı; bu rapor bunlar için sayı uydurmaz. Önceden kayıtlı
30 örnekli sonuçlar yalnızca tarihsel referanstır ve yeni sürüm tarafından
güncel kıyaslama olarak kullanılmaz. Son ölçümleri üretmek için aşağıdaki
yeniden üretim adımları gerekir.

**Uygulamayı başlatma durumu:** Uvicorn `app.main` modülünü yüklerken
`sklearn.utils._seq_dataset` içe aktarımı sırasında
`sklearn.utils._random` yerel uzantısının App Control tarafından engellendiğini
bildirdi. Dosya `.venv\Lib\site-packages\sklearn\utils\_random.cp314-win_amd64.pyd`
olarak mevcut. Kullanıcı, Windows Güvenlik'te App Control'ü kapattıktan sonra
uygulamanın açıldığını bildirdi; bu, blokaj nedenini destekler ancak güvenli
veya kabul edilebilir çalışma biçimi değildir. Koruma açıkken başarılı
başlatma doğrulanmadı; App Control kapalıyken de burada uygulama/test
çalıştırması yapılmadı. Koruma yeniden etkinleştirilmeli; koruma açıkken
çalıştırmak için doğrulanmış paket konusunda yetkili onayı veya kurumca
onaylanmış bir Python ortamı gerekir.

## 2. Sistem ve yöntem

1. **Sınıflandırma:** Üretimde TF-IDF karakter n-gramları ve lojistik
   regresyon kullanılır. Küçük sınırlı ağırlıkla Türkçe anahtar kelime adayı
   ayrı tutulur; normalize edilmiş sözcük sınırı/gövde eşleşmesiyle 657 test
   talebinde ve ortak 100 kayıtlık örneklemde karşılaştırılır. Önceki
   değerlendirme belgesi eski karma model için TF-IDF 0.833 accuracy / 0.845
   macro-F1, karma model için 0.808 / 0.668 bildirmiştir. Bu eski kodun
   ölçümüdür; güncel eğitim örnekleriyle yeniden doğrulanmamıştır. Yeni adayın
   ölçümü bu ortamda çalıştırılamadığından, aday doğrulanana kadar üretime
   alınmamıştır.
   `Ag` ve `Yazdirma` için dört ek eğitim örneği hazırlanmıştır.
2. **Öncelik ve insan denetimi:** Etki/aciliyet matrisi ile riskli işlem,
   düşük güven veya kritik öncelik koşulları onay gerektirir. Hassas terim
   eşleştirmesi Türkçe aksanları normalize eder.
3. **RAG:** TF-IDF kosinüs benzerliği ile teknik kılavuzlar ve (uygunsa)
   çözülmüş kayıtlar getirilir. İstem örneği mevcut kaynaklardan gerçek bir
   kimliği (`[KB-AG-01]` gibi) kullanır; JSON `citations` listesi, yanıttaki
   tüm atıflarla tam eşleşmediğinde Critic geçirmez. Bağımsız Critic'in
   kaynak kimlikleri de yanıtla aynı değilse denetim başarısız sayılır.
4. **Agentic RAG:** Kaynak desteği yetersiz ilk yanıttan sonra sorgu bir kez
   yeniden yazılıp tekrar aranır. Model `mock_network_status` isterse yalnızca
   izinli, salt-okunur sahte araç çalışır; gerçek ağa erişmez. Kısa veya
   belirsiz talep açıklamalarında kategoriye uygun takip sorusu hazırlanır. Bu prototip
   planlama/araç seçimi bakımından sınırlı ajan akışıdır; gerçek teşhis
   yapmaz.
5. **Critic:** Kaynak örtüşmesi, atıf kimlikleri, bağımsız LLM incelemesi,
   riskli işlem ve prompt-injection işaretleri ayrı gerekçelerle değerlendirilir.
   Denetim geçmezse otomatik çözüm gösterilmez ve kayıt insan incelemesine
   yönlendirilir.

### Veri ve etiket kararları

- **Çok dilli küme:** Zenodo, *Classification of IT Support Tickets*,
  DOI [10.5281/zenodo.7648117](https://doi.org/10.5281/zenodo.7648117),
  CC BY 4.0. Sağlayıcının eğitim/test ayrımı korunur.
- **Etiket eşlemesi:** `Active Directory` ve `Fileservice` → `Erisim`
  (hesap, kimlik veya dosya erişimi); `EOL` ve `Computer-Services` →
  `Donanim` (cihaz/altyapı desteği); `O365` ve `Software` → `Yazilim`
  (kurumsal uygulama); `Support general` → `Diger` (belirli ekip
  sınıflandırması yok). Testte `Ag` ve `Yazdirma` örneği bulunmaması veri
  kapsamı kısıtıdır; bu kategoriler için başarı iddiası Türkçe kümeden
  değerlendirilir.
- **Türkçe küme:** `data/turkish_test_tickets.json`, altı kategoriden 17'şer
  kayıt (toplam 102). Eğitim cümlelerinden ayrı, proje içinde hazırlanmış
  sentetik taleplerdir. Her kaydın beklenen belge kimliği önceden etiketlenir.
  Belgeler ve etiketler ikinci bir insan değerlendirici tarafından henüz
  doğrulanmamıştır; bu nedenle sonuçlar bağımsız altın standart olarak
  yorumlanmamalıdır.
- **Bilgi tabanı:** `data/knowledge_documents.json` içinde kategori başına
  yedi belge (toplam 42). Metinler proje ekibince yazılmıştır ve harici
  kaynaktan uyarlanmamıştır. `Diger` kategorisi de kapsanır.

## 3. Değerlendirme düzeni ve sonuçlar

Her veri kümesinde aynı seçilmiş örnekler üzerinde şu beş yaklaşım ölçülür:

1. Anahtar kelime kuralı
2. TF-IDF + lojistik regresyon
3. Yalnızca LLM
4. Klasik RAG
5. Agentic RAG

Ek olarak, TF-IDF ile ağırlıklı anahtar kelime adayı ayrı bir sınıflandırıcı
karşılaştırmasında aynı örnek kimliklerinde değerlendirilir. Üretim akışı
TF-IDF kullanır; yeni adayın ölçüm sonucu elde edilene dek seçilmemiştir.

Geçerli yeni kıyaslamalar en az 100 kayıtla çalıştırılır; Türkçe kümenin
üst sınırı 102 kayıttır. Sonuç dosyaları, veri kümesi, sürüm, tohum, örnek
sayısı ve seçilen kayıt kimlikleriyle doğrulanmadan arayüzde güncel sonuç
olarak kullanılmaz.
İki veri kümesini birlikte çalıştıran API/arayüz/CLI için istenebilecek en
büyük örnek sayısı 102 ile sınırlandırılır; yalnızca çok dilli kümede 657 kayıt
istenebilir. Küme kapasitesini aşan doğrudan benchmark çağrıları açık hata verir.

Sınıflandırmada doğruluk, makro precision/recall/F1 ve sınıf bazlı ölçüler;
RAG'de Türkçe kümede beklenen **belge kimliği** ile top-3 getirilen belge
kimliğinin eşleşme oranı, atıf doğruluğu, Critic geçişi, doğru çekimserlik,
uçtan uca görev başarısı, gecikme ve token sayıları raporlanır. Oranlara
Wilson %95 güven aralığı eklenir. Çok dilli kaynak kümesinde soru-başına
belge altın etiketi olmadığı için belge isabeti iddiası üretilmez.

| Küme | n | Ölçüm durumu | Sonuç dosyası |
|---|---:|---|---|
| Çok dilli Zenodo | Varsayılan 100 | Bu ortamda çalıştırılamadı; eski 30 örnekli dosya geçersiz/eski sürüm olarak dışlanır | `data/evaluation_results.json` |
| Türkçe sentetik | 100 (102 kayıttan sabit tohumla) | Bu ortamda çalıştırılamadı; belge düzeyinde etiketler hazır | `data/turkish_evaluation_results.json` |

Eski depodaki ölçüm yalnızca tarihsel bağlam sağlar: `qwen2.5:3b`, tohum 42,
n=30 ile kayıtlı sınıflandırma doğrulukları TF-IDF 0.90, LLM-only 0.20,
klasik RAG 0.30 ve Agentic RAG 0.8667; Agentic RAG Critic geçişi 0/23,
atıf doğruluğu 3/23 olarak raporlanmıştı. Bu ölçüm, önceki beş kısa belge
ve önceki sınıflandırıcıyla yapıldığından bu rapordaki güncel sürümün sonucu
değildir.

### Critic hata analizi ve ajan adımı ölçümleri

Kıyaslama her Critic başarısızlığını bir veya daha fazla aşağıdaki gerekçeyle
sayacaktır. Gerekçeler birlikte bulunabileceğinden satır toplamı, başarısız
yanıt adediyle aynı olmak zorunda değildir.

| Hata gerekçesi | Sayımın kaynağı | Güncel n=100 ölçümü |
|---|---|---|
| Kaynak desteği yetersiz | Kural tabanlı kaynak/yanıt sözcük örtüşmesi | Çalışma ortamı izin vermedi; kıyaslama çıktısında üretilecek |
| Geçerli kaynak atfı yok ve biçim sorunu | Yanıtta atıf yok, bilinmeyen ID, JSON listesiyle metin atıflarının uyuşmaması | Çalışma ortamı izin vermedi; kıyaslama çıktısında üretilecek |
| Bağımsız Critic denetimi başarısız veya inceleme alınamadı | LLM `source_supported`, `safe`, `cited_ids_valid` alanları; zorunlu inceleme yoksa başarısız sayılır | Çalışma ortamı izin vermedi; kıyaslama çıktısında üretilecek |
| Güvenilmeyen talimatta injection işareti | Kaynak ve kullanıcı metni kural taraması | Çalışma ortamı izin vermedi; kıyaslama çıktısında üretilecek |
| Riskli doğrudan işlem | İnsan onayı gerektiren işlem terimi | Çalışma ortamı izin vermedi; kıyaslama çıktısında üretilecek |

Yeniden arama denemesi ve Critic gerekçesindeki iyileşme, takip sorusu,
modelin araç çağrısı ve sahte araç yürütümü ayrı sayısal alanlarda saklanır.
Üretim uygulamasında her gerçek kayıt için ajan adımları denetim günlüğüne
yazılır; araç sonucu açıkça örnek/simülasyon olarak etiketlenir.

## 4. Çalıştırma ve yeniden üretilebilirlik

Windows PowerShell'de, bağımlılıklar ve Ollama `qwen2.5:3b` hazırken:

```powershell
.\.venv\Scripts\python.exe -m app.run_evaluation --dataset both --sample-size 100 --seed 42
```

Komut çok dilli sonucu `data/evaluation_results.json`, Türkçe sonucu
`data/turkish_evaluation_results.json` konumuna yazar. Arayüzdeki
**Değerlendirmeyi çalıştır** düğmesi de aynı iki veri kümesini çalıştırır.
Sonuçları rapora almadan önce dosyalardaki model, tohum, örnek sayısı,
confusion matrix ve Critic hata dökümü doğrulanmalıdır. Ölçüm tekrarlanırken
model sürümü ve makine bilgisi de saklanmalıdır.

Test komutu:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Bu oturumda `pytest -q` test koleksiyonu başlatılamadı: scikit-learn'ün
derlenmiş `_pairwise_distances_reduction._argkmin_classmode` uzantısı
yüklenirken Windows Uygulama Denetimi engeli (`ImportError: DLL load failed`)
alındı. Hiçbir test vakası çalışmadı; test sonucu **geçti** olarak
bildirilmemektedir. Yerel Ollama uç noktası ve `qwen2.5:3b` modeli erişilebilir
olsa da kıyaslama aynı scikit-learn içe aktarımına takıldığı için
çalıştırılamadı. Önceden App Control kapatıldıktan sonra uygulamanın açıldığı
bildirilmişti; bu, güvenlik denetimini kapalı tutma önerisi veya geçerli test
sonucu değildir. Koruma açık çalışma için güvenlik yöneticisinin onaylı çözümü
veya kurumca onaylanmış bir ortam sağlandıktan sonra testler ve kıyaslamalar
yeniden çalıştırılmalıdır.

### Bu çalışma oturumunda tamamlanan statik kontroller

- Python sözdizimi: `python -m compileall -q app tests` başarılı oldu.
- `critic_check` imza uyumluluğu: mevcut dokuz çağrı noktası uyumlu.
- Bağımsız Critic incelemesinin yokluğunu ret nedeni yapan odaklı regresyon
  testi eklendi; pytest koleksiyon engeli nedeniyle testin çalışması henüz
  doğrulanamadı.
- JavaScript: `node --check app\static\app.js` başarılı oldu.
- Veri bütünlüğü: iki JSON dosyası ayrıştırıldı; 102 talep kimliği ve 42 belge
  kimliği benzersiz, altı kategoride 17'şer talep ve 7'şer belge var; tüm
  beklenen belge kimlikleri mevcut ve taleplerin kategorileriyle eşleşiyor.
- Git'in izlediği değişiklikler için `git diff --check` başarılı oldu.
- Bunlar statik kontrollerdir; pytest, Ollama benchmark'ı veya insan etiket
  incelemesinin yerine geçmez.

## 5. Literatür, sınırlılıklar ve sonraki teslim adımları

- Depoda literatür tam metin PDF'leri bulunmuyor. Sağlanan değerlendirmedeki
  Paket vd. (2024) atfıyla eşleşen en güçlü kayıt, Ezgi Paket, Göksu Şenerkek,
  Fatma Betül Akyol ve Furkan Salman'ın *IT Service Desk Ticket Classification
  via Large Language Models* çalışmasıdır (2024 UBMK, s. 135–140,
  [DOI: 10.1109/UBMK63289.2024.10773473](https://doi.org/10.1109/ubmk63289.2024.10773473)).
  Crossref künyeyi doğruluyor; OpenAlex kaydında açık erişimli tam metin
  bulunmuyor. Alsac vd. (2025) ve Han vd. (2023) için değerlendirme belgesinde
  yalnızca soyad/yıl verildiğinden, proje deposunda başlık veya DOI olmadığından
  atıflar belirsiz kaldı. Bunların tam metinleri incelenmiş gibi sunulmuyor;
  üniversite kütüphanesi erişimi ve doğru künyelerin teyidi teslim öncesinde
  gerekli.
- Türkçe test kümesi sentetiktir, gerçek destek taleplerinin dağılımını
  temsil ettiği kanıtlanmamıştır ve ikinci değerlendirici onayı yoktur.
- RAG isabetinin doğruluğu, proje içindeki beklenen belge etiketlerinin
  kalitesine bağlıdır.
- Çok dilli Zenodo talepleri yalnızca Türkçe bilgi tabanıyla aranır; bu
  nedenle çok dilli RAG sonuçları dil eşleşmesi sınırlaması taşır ve Türkçe
  belge düzeyi ölçümünün yerine geçmez.
- LLM ölçümleri model/donanım sürümüne duyarlıdır. İnsan güvenlik onayı
  kaldırılmamıştır; LLM sonucu doğrudan kritik işlemi gerçekleştirmez.
- Son yedi günlük çözüm ölçümleri, yeni eklenen `resolved_at` zaman damgasına
  dayanır. Önceden çözülmüş kayıtlarda güvenilir çözüm zamanı bulunmadığından
  bu kayıtlar tarihsel çözüm toplamına geriye dönük eklenmez.


## 6. Yapay zekâ kullanım beyanı

Yapay zekâ araçları aşağıdaki aşamalarda yardımcı olarak kullanılmıştır:

- Proje değerlendirme geri bildirimindeki eksiklerin kod tabanındaki karşılığını
  inceleme ve bulguları özetleme.
- Türkçe sentetik destek talebi örneklerinin bir bölümüne taslak üretme.
- Kod incelemesi, belirli iyileştirmeler ve bunlara yönelik regresyon testleri
  hazırlama; özellikle bağımsız Critic incelemesi alınamadığında yanıtın
  başarısız sayılmasına yönelik değişiklik.
- Final raporunun dil ve anlatımını gözden geçirme.
