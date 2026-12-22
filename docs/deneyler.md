# Deney günlüğü

UR5e kolunu rastgele hedeflere götüren TD3 modelinde yapılan değişiklikler, deneme sırasıyla. Bütün denemeler 22 Aralık 2026'da simülasyonda yapıldı. Gerçek robotta deneme yapılmadı.

## Özet

| | Eski model (`auto_ep4000`) | Gazebo'da test edilen son model (`v3_fine_s0`) |
|---|---|---|
| Kontrol | eklem konumu, adım başına 1 s | eklem hızı, 0,05 s'de bir komut |
| Gazebo'da 2 cm başarısı | 91 hedefte 1 (test erken durduruldu) | 100 hedefte 100 |
| Çarpışma | 84 | 0 |
| Hedefe ortalama süre | – | 1,35 s |

Daha hızlı olan `v4_fast` aynı sınırlarla hızlı simülatörde ortalama 1,14–1,18 s'ye indi (deneme 11). Gazebo'da henüz test edilmedi.

En büyük sıçrama ödül değişikliğinde geldi (deneme 4). Yalnızca hatayı düzeltmek yetmedi (deneme 2). Toleransı doğrudan 2 cm'ye indirmek sonucu kötüleştirdi (deneme 6), kademeli indirmek çözdü (deneme 7).

## Test kuralları

- **Hedefler:** yerden 10–80 cm yüksekte, tabandan en fazla 80 cm uzakta, taban ekseninden en az 20 cm uzakta.
- **Hızlı simülatör testi:** her model için aynı 2000 hedef. Her deneme üç farklı başlangıç tohumuyla (seed 0, 1, 2) tekrarlandı. Tablolardaki üç değer bu sırayla verilir.
- **Gazebo testi:** hedefler sırayla denenir, çarpışmayı MoveIt kontrol eder. Bütün modeller aynı hedef sırasını kullanır.
- **Ulaşma:** kolun ucu, çarpışmadan önce, hedefe belirtilen mesafeden daha yakın olmalıdır. Yalnızca konum ölçülür, uç yönelimi ölçülmez.

## Başlangıç: eski model

Kayıtlı model hızlı simülatörde ölçüldü:

| 20 cm | 5 cm | 2 cm | Çarpışma | En yakın mesafe (medyan) |
|---|---|---|---|---|
| %12,8 | %0,9 | %0 | %99,1 | 45 cm |

Eski eğitim kayıtlarında da 4000 bölümün 383'ü (%9,6) 20 cm'ye ulaşmıştı. Kodda üç sorun bulundu:

1. **Critic hedefinin şekli yanlıştı.** `squeeze()` yüzünden `(B,1)` ile `(B,)` çarpılıyor ve sonuç `(B,B)` oluyordu. Critic, her örneğin kendi ödülü yerine grubun ortalama ödülünü öğreniyordu. Küçük bir kontrol testinde critic çıktısının standart sapması 0,0025, ödülünki 1,16 idi. Düzeltmeden sonra çıktı 1,159 oldu ve ödülle korelasyonu 0,70'ten 0,9995'e çıktı.
2. **Çarpışmalar belleğe yazılmıyordu.** Model çarpmanın kötü olduğunu hiç görmedi.
3. **Başarı sınırı 20 cm idi.** Hassas ulaşma zaten istenmiyordu.

## Hazırlık: hızlı simülatör

Gazebo'da eğitim çok yavaştı; eski eğitimde toplam 30.219 geçiş toplanmıştı. `fast/sim.py`, 256 kolu GPU'da aynı anda hesaplar. 5000 iterasyon 1,28 milyon geçiş üretir ve yaklaşık 5 dakika sürer (üç eğitim aynı anda çalışırken).

Bu simülatör yalnızca kinematiktir: motor torku ve ağırlık yoktur. Doğruluğu iki şekilde kontrol edildi:

- Uç konumu hesabı Gazebo kayıtlarıyla karşılaştırıldı: medyan fark 1,7e-10 m.
- Çarpışma hesabı 4000 rastgele duruşta MoveIt ile karşılaştırıldı: yaklaşık %98 uyum. Çarpışmaların kaçırıldığı duruşlar %1,35, yanlış alarmlar %0,63.

---

## Bölüm A: konum kontrolü

Model her adımda eklem açılarını en fazla 0,2 rad değiştirir. Her deneme, öncekinin değişikliklerini korur.

### Deneme 1: `1_original`

**Amaç:** eski yöntemi yeni simülatörde baştan eğitip karşılaştırma noktası almak.

| 20 cm | 5 cm | 2 cm | 5 cm'den önce çarpışma | En yakın (medyan, cm) |
|---|---|---|---|---|
| 2,1 / 6,6 / 2,6 | 0 / 0,3 / 0,1 | 0 / 0,1 / 0 | 100 / 99,8 / 100 | 63,8 / 58,3 / 67,2 |

**Sonuç:** daha çok veri eski yöntemi kurtarmadı. Sorun eğitim süresi değil, yöntemdi.

### Deneme 2: `2_bugfix`

**Değişiklik:** critic hedefinin şekli düzeltildi. Hedef gürültüsü hareket sınırına göre küçültüldü. Actor iki critic güncellemesinde bir güncellendi.

| 20 cm | 5 cm | 2 cm | 5 cm'den önce çarpışma | En yakın (medyan, cm) |
|---|---|---|---|---|
| 5,5 / 2,6 / 6,0 | 0,4 / 0 / 0 | 0,1 / 0 / 0 | 98,5 / 3,1 / 100 | 34,5 / 28,5 / 28,4 |

**Sonuç:** kol hedefe daha çok yaklaştı ama başarı artmadı. Hata düzeltmesi gerekliydi, tek başına yeterli değildi.

### Deneme 3: `3_tolerance`

**Değişiklik:** bölüm 20 cm yerine 5 cm'de bitiyor.

| 20 cm | 5 cm | 2 cm | 5 cm'den önce çarpışma | En yakın (medyan, cm) |
|---|---|---|---|---|
| 21,0 / 26,7 / 92,0 | 1,6 / 2,3 / 20,5 | 0,2 / 0,2 / 1,9 | 98,4 / 79,8 / 6,8 | 33,2 / 48,7 / 8,8 |

**Sonuç:** iyileşme var ama tohumlar arasında fark çok büyük. Tek tohumla test etseydik yanlış sonuca varabilirdik.

### Deneme 4: `4_reward`

**Değişiklik:** ödül baştan yazıldı ve çarpışmalar belleğe eklendi.

```
ödül = 10 · (eski mesafe − yeni mesafe) − 0,05 + 5 · ulaştı − 5 · çarptı
```

- İlk terim yaklaşmayı ödüllendirir, uzaklaşmayı aynı ölçüde cezalandırır. İleri geri gidip puan toplanamaz. Eski ödülde yaklaşmanın puanı, uzaklaşmanın cezasından çok daha büyüktü: hedefe 10 cm kala aynı miktar hareket için yaklaşık 36 kat. Kol ileri geri giderek puan toplayabilirdi.
- Adım başına −0,05, oyalanmayı pahalı yapar.
- Çarpışma cezası modele neden kaçınması gerektiğini öğretir.

| 20 cm | 5 cm | 2 cm | 5 cm'den önce çarpışma | En yakın (medyan, cm) |
|---|---|---|---|---|
| 100 / 100 / 100 | 96,3 / 92,7 / 98,8 | 41,9 / 48,5 / 54,6 | 0 / 0 / 0,3 | 2,27 / 2,04 / 1,89 |

**Sonuç:** en büyük sıçrama. Ödül ile çarpışma kaydı birlikte değiştiği için ikisinin payı ayrı ölçülmedi.

**Gazebo:** 5 cm sınırıyla 38 hedefin 35'ine ulaştı (test yarıda kesildi, kaydı depoda yok).

### Deneme 5: `5_state`

**Değişiklik:** modele hedefin uca göre konumu verildi, açılar yerine sin/cos kullanıldı, kullanılmayan yönelim bilgisi çıkarıldı. Öğrenme hızı 1e-3'ten 3e-4'e indi.

| 20 cm | 5 cm | 2 cm | 5 cm'den önce çarpışma | En yakın (medyan, cm) |
|---|---|---|---|---|
| 100 / 100 / 100 | 95,0 / 94,9 / 95,6 | 41,9 / 40,1 / 46,6 | 0 / 0,1 / 0 | 2,25 / 2,27 / 2,10 |

**Sonuç:** ortalama başarı artmadı, 2 cm başarısı biraz düştü. Tohumlar arasındaki fark 5 cm'de azaldı.

### Deneme 6: `6_precise`

**Değişiklik:** sınır doğrudan 2 cm'ye indirildi. Hedefe yakınken keşif gürültüsü küçültüldü.

| 20 cm | 5 cm | 2 cm | 5 cm'den önce çarpışma | En yakın (medyan, cm) |
|---|---|---|---|---|
| 100 / 99,3 / 97,5 | 92,3 / 73,6 / 78,8 | 50,6 / 27,3 / 34,6 | 0 / 1,2 / 0,4 | 1,98 / 3,15 / 2,62 |

**Sonuç:** başarısız deneme. Olası neden: model eğitimin başında 2 cm'ye çok seyrek ulaşıyor ve başarı ödülünü az görüyor.

### Deneme 7: `7_curriculum`

**Değişiklik:**

- Sınır eğitim sırasında 10 cm'den 1 cm'ye kademeli indi.
- Ödüle hedefin yakınında dikleşen bir terim eklendi: `2 · e^(−mesafe / 0,05)` değerindeki artış.
- Eğitimde çarpışmaya 2 cm pay bırakıldı.
- Öğrenme hızı zamanla azaldı.
- Eğitim üç kat uzadı: 15.000 iterasyon, yaklaşık 13 dakika.

| 20 cm | 5 cm | 2 cm | 5 cm'den önce çarpışma | En yakın (medyan, cm) |
|---|---|---|---|---|
| 100 / 100 / 99,9 | 100 / 99,9 / 99,9 | 99,5 / 98,6 / 98,9 | 0 / 0 / 0,1 | 0,45 / 0,54 / 0,54 |

**Sonuç:** 2 cm sorunu çözüldü. Kazancın bir kısmı daha uzun eğitimden gelmiş olabilir; ayrı ölçülmedi.

### Gazebo testleri ve adım süresi

| Model | Adım süresi | 2 cm'ye ulaşan | Çarpışma | Ortalama |
|---|---|---|---|---|
| `auto_ep4000` | 1 s | 91 hedefte 1 | 84 | – |
| `7_curriculum_s0` | 1 s | 100 hedefte 100 | 0 | 7,93 adım |
| `7_curriculum_s0` | 1 rad/s hız sınırından hesaplanır | 20 hedefte 20 | 0 | 1,85 s |

100 hedeflik test 19 dakika sürdü, çünkü her adım sabit 1 saniyeydi. Bunun yerine adım süresi, en çok dönen eklemin açısı bölü hız sınırı olarak hesaplandı (en az 0,05 s). Model yeniden eğitilmedi. Hızı yine de model değil, bizim verdiğimiz sınır belirliyordu. Bu yüzden Bölüm B'ye geçildi.

---

## Bölüm B: hız kontrolü

Model 0,05 saniyede bir eklem hızlarını ne kadar değiştireceğini seçer. Hızlanmayı ve frenlemeyi kendisi öğrenir.

- **Hız sınırı:** 3,0 rad/s. UR5e sınırı 3,14 rad/s, küçük bir pay bırakıldı.
- **İvme sınırı:** 5,0 rad/s². Bu değer MoveIt ayarından alındı; UR ivme sınırı yayımlamıyor.
- **Bölüm süresi:** en fazla 5 saniye.

**Dokunma**, ucun hedefe yeterince yaklaşmasıdır. **Durma**, buna ek olarak bütün eklemlerin 0,1 rad/s'den yavaş olmasıdır.

Ödül:

```
Φ    = −10 · mesafe + 2 · e^(−mesafe / 0,05) − 1,5 · e^(−mesafe / 0,1) · ‖eklem hızı‖
ödül = Φ(yeni) − Φ(eski) − 0,03 − 0,002 · ‖hareket‖² + 5 · ulaştı − 5 · çarptı
```

Φ'nin son terimi hedefe yakınken hızlı olmayı pahalı yapar ve yalnızca durma istenen denemelerde kullanılır. −0,03 hızlı bitirmeyi, `‖hareket‖²` cezası yumuşak hareketi teşvik eder.

### Deneme 8: `v1_reach`

**Amaç:** hız komutuyla 5 cm'ye dokunmayı öğrenmek. Durma istenmedi. 12.000 iterasyon, 8,5 dakika.

| 5 cm dokunma | 2 cm dokunma | 2 cm durma |
|---|---|---|
| 99,3 / 98,8 / 98,5 | 59,1 / 51,2 / 55,7 | 2,9 / 2,3 / 4,0 |

**Sonuç:** kol hedefe yaklaşık 1 saniyede vardı ama durmadan geçti. Durmayı ödüle yazmadığımız için beklenen sonuç.

### Deneme 9: `v2_stop`

**Değişiklik:** 2 cm içinde durma şartı ve Φ'nin fren terimi eklendi. Sınırlar kademeli daraltıldı: 10 cm'den 2 cm'ye, 1,0'dan 0,1 rad/s'ye. Eğitim `v1_reach` modelinden başladı. 15.000 iterasyon, 10,7 dakika.

| 5 cm dokunma | 2 cm dokunma | 2 cm durma | Durma süresi (ortalama, s) |
|---|---|---|---|
| 99,0 / 98,2 / 99,5 | 84,3 / 85,2 / 90,4 | 68,3 / 70,9 / 80,4 | 2,09 / 1,97 / 1,76 |

**Sonuç:** kol durmayı öğrendi ama iki sorun kaldı:

- Kaçırılan hedeflerde kol medyan 2,5–3,2 cm uzakta park ediyordu. Son santimetreler modelin girdisinde çok küçük bir fark olarak görünüyordu.
- 10.000. iterasyonda durma başarısı %88,2 / 87,3 / 88,4 idi, sonra düştü. En son modeli kaydetmek iyi modeli kaybettirdi.

### Deneme 10: `v3_fine`

**Değişiklik:**

- **Girdi:** mesafenin ±5 cm aralığını −1 ile 1 arasına yayan üç değer eklendi.
- **Critic:** gizli katmanlara LayerNorm eklendi. Amaç, eğitimin ilerleyen kısmındaki bozulmayı azaltmaktı.
- **Model seçimi:** eğitimin %40'ından sonra her 500 iterasyonda ayrı 2000 hedefle ölçüm yapıldı ve en iyi model saklandı. Tablodaki sonuçlar, seçimde kullanılmayan başka 2000 hedeftendir.
- Eğitim sıfırdan başladı: 20.000 iterasyon, 16,7 dakika.

| 5 cm dokunma | 2 cm dokunma | 2 cm durma | Durma süresi (ortalama, s) |
|---|---|---|---|
| 100 / 100 / 100 | 100 / 99,8 / 99,9 | 99,9 / 99,3 / 99,8 | 1,36 / 1,27 / 1,34 |

Model seçiminin etkisi, seçim hedeflerinde 2 cm durma başarısı:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Son model | 96,2 | 99,1 | 97,3 |
| Saklanan en iyi model | 99,8 | 99,5 | 99,9 |

**Sonuç:** iki sorun da çözüldü. Son model bile v2'den çok iyi, yani kazancın çoğu model seçiminden gelmiyor. Girdi, LayerNorm, sıfırdan başlama ve daha uzun eğitim birlikte değişti; payları ayrı ölçülmedi.

### Gazebo testi: `v3_fine_s0`

100 hedef, 2 cm içinde durma şartı:

| Ölçüm | Sonuç |
|---|---|
| Ulaşan | 100 hedefte 100 |
| Çarpışma | 0 |
| Süre | ortalama 1,35 s (1,05–3,55 s) |
| Durduktan 0,5 s sonra hâlâ 2 cm içinde | 100 hedefte 99 (en kötüsü 2,01 cm) |
| En yüksek eklem hızı | 2,91 rad/s |
| En yüksek ölçülen ivme | 6,08 rad/s² |

İvme ölçümü 5,0 sınırını aşıyor. Komut zamanlamasındaki küçük kaymalar buna neden olabilir; doğrulanmadı.

### Ne kadar hızlanabilir?

Aynı 100 hedef için, kolun doğrudan ve çarpışmasız gidip tam frenlediği en kısa süre hesaplandı. Bu bir tahmindir, kanıtlanmış alt sınır değildir.

| Hız sınırı | İvme sınırı | Mümkün olan ortalama süre |
|---|---|---|
| 3 rad/s | 5 rad/s² | 0,99 s |
| 2 rad/s | 5 rad/s² | 1,02 s |
| 3 rad/s | 8 rad/s² | 0,79 s |
| 3 rad/s | 10 rad/s² | 0,71 s |

`v3_fine_s0` aynı hedeflerde 1,35 s sürüyordu. Darboğaz hız sınırı değil, ivme sınırıdır.

### Deneme 11: `v4_fast`

**Değişiklik:** eğitim `v3_fine` modelinden devam etti. Adım cezası ilk yarıda 0,03'ten 0,10'a çıktı. Model seçiminde başarı %99,5'e ulaşınca ortalama süresi kısa olan kazandı. İvme sınırı 5 rad/s² kaldı. 10.000 iterasyon, 8,5 dakika.

| Model | 2 cm durma | Ortalama süre (s) | Hedeflerin %95'inin bittiği süre (s) |
|---|---|---|---|
| `v3_fine` | 99,9 / 99,3 / 99,8 | 1,36 / 1,27 / 1,34 | 1,80 / 1,80 / 1,75 |
| `v4_fast` | 100 / 99,7 / 99,6 | 1,17 / 1,18 / 1,14 | 1,45 / 1,55 / 1,40 |

**Sonuç:** başarı düşmeden süre yaklaşık %12 kısaldı. Adım cezası, seçim kuralı ve ek eğitim birlikte değişti; payları ayrı ölçülmedi.

### Deneme 12: `v5_acc8` ve `v5_acc10`

**Soru:** ivme sınırı artsa ne kazanılır? Bu bir sınır denemesidir, robotta kullanılacak model değildir. Üretici sabit bir ivme sınırı yayımlamıyor.

**Değişiklik:** eğitim `v4_fast` modelinden devam etti, ivme sınırı 8 veya 10 rad/s² oldu. Adım cezası 0,10. 10.000 iterasyon, yaklaşık 8,5 dakika.

| Model | 2 cm durma | Ortalama süre (s) | Hedeflerin %95'inin bittiği süre (s) |
|---|---|---|---|
| `v5_acc8` | 99,8 / 100 / 100 | 0,93 / 0,93 / 0,92 | 1,15 / 1,15 / 1,10 |
| `v5_acc10` | 99,9 / 99,8 / 100 | 0,90 / 0,92 / 0,88 | 1,10 / 1,15 / 1,10 |

**Sonuç:** 8 rad/s² süreyi yaklaşık %20 kısalttı. 10 rad/s² buna çok az şey ekledi.

### Tork kontrolü

`fast/torque.py`, 2000 hedefte hareketlerin gerektirdiği eklem torkunu hesaplar ve UR5e sınırlarıyla karşılaştırır: üç büyük eklemde 150 Nm, bileklerde 28 Nm. Kütle, atalet ve sınırlar `ur_description` paketinden alındı. Hesap, enerji denklemleriyle yapılan bağımsız ikinci bir hesapla 10⁻¹³ Nm'den küçük farkla uyuştu.

Değerler üç tohumun en düşüğü ve en yükseğidir. Yük, uçta bir nokta kütledir. 5 kg, UR5e'nin en yüksek yüküdür.

| Model | İvme sınırı | Boş kol: en yüksek tork / sınır | 5 kg: en yüksek tork / sınır | 5 kg: sınırı aşan hedef |
|---|---|---|---|---|
| `v3_fine` | 5 rad/s² | %53–56 | %101–106 | %0,2–1,7 |
| `v4_fast` | 5 rad/s² | %56–58 | %106–111 | %2,3–9,3 |
| `v5_acc8` | 8 rad/s² | %69–72 | %135–142 | %43–45 |
| `v5_acc10` | 10 rad/s² | %73–78 | %145–153 | %55–68 |

En çok zorlanan eklem her durumda omuz kaldırma eklemidir (`shoulder_lift_joint`).

**Sonuç:** boş kolda hiçbir model hesaplanan tork sınırını aşmadı. 5 kg yükle 8 ve 10 rad/s² uygun değil; 5 rad/s² bile bazı hedeflerde sınırı aşıyor. Gerçek tork daha yüksektir, çünkü sürtünme, motor ataleti ve dişli kaybı hesapta yoktur. Bu kontrol robotun hareketi kaldıracağını kanıtlamaz.

---

## Test programında bulunan hatalar

Bunlar modelle ilgili değildi ama düzeltilmeseydi sonuçları bozardı:

- Eklem verisi gelmeden test başlayınca hedef "ulaşıldı" sayılıyordu. Artık veri beklenir ve mesafe ayrıca kontrol edilir.
- Denetleyici değişiminden hemen sonra kol bir an başlangıç konumunda görünüyor ve test erken başlıyordu. Artık hareketin bitmesi beklenir ve konum tekrar kontrol edilir.
- `add_ground.py` işini yaptıktan sonra kapanmıyor. Dosya değiştirilmedi; `timeout -k 2 8 python add_ground.py` ile çalıştırıldı.

## Bilinen sınırlar

- Gazebo burada motor torkunu ve kolun dinamiğini gerçekçi hesaplamıyor. Sonuçlar gerçek robot için kanıt değildir.
- Konum ve hız modellerinin süreleri doğrudan karşılaştırılamaz: ilkinin hız sınırı 1 rad/s, ikincisinin 3 rad/s idi.
- Gazebo'da her yöntemden yalnızca seed 0 denendi. Deneme 11 ve 12 Gazebo'da denenmedi.
- Modeller uçtaki yükü bilmez ve yükle eğitilmedi.
- Ortamda kolun kendisi ve zemin dışında engel yok.

## Tekrar çalıştırma

```bash
# Konum kontrolü, deneme 1–6
python fast/train.py --stages 1_original 2_bugfix 3_tolerance 4_reward 5_state 6_precise --seeds 0 1 2

# Deneme 7
python fast/train.py --stages 7_curriculum --seeds 0 1 2 --iterations 15000

# Deneme 10
python fast/velocity.py --name v3_fine --tolerance 0.02 --stop --iterations 20000 --seeds 0 1 2

# Deneme 11
python fast/velocity.py --name v4_fast --tolerance 0.02 --stop --init "fast/runs/v3_fine_s{seed}.pt" --time-cost-end 0.10 --iterations 10000 --seeds 0 1 2

# Deneme 12 (10 rad/s² için --name v5_acc10 --max-acc 10)
python fast/velocity.py --name v5_acc8 --tolerance 0.02 --stop --init "fast/runs/v4_fast_s{seed}.pt" --time-cost 0.10 --max-acc 8 --iterations 10000 --seeds 0 1 2

# Tork kontrolü
python fast/torque.py --models fast/runs/v4_fast_s0.pt --payloads 0 5

# Gazebo testleri: UR5e simülasyonu, MoveIt ve add_ground.py açıkken
python evaluate.py --model fast/runs/7_curriculum_s0.pt --targets 100 --tolerance 0.02 --out konum.csv
python evaluate_velocity.py --model fast/runs/v3_fine_s0.pt --targets 100 --out hiz.csv
```

Deneme 8 ve 9 şu anki `fast/velocity.py` ile aynen tekrarlanamaz, çünkü dosya deneme 10'da değişti. Deneme 10'un model seçimi de artık süreye bakar, bu yüzden yeni sonuç biraz farklı çıkabilir. Bütün sonuçlar kayıtlıdır.

## Ham sonuçlar

- `fast/runs/results.jsonl`: deneme 1–7
- `fast/runs/velocity_results.jsonl`: deneme 8–12
- `fast/runs/torque_results.jsonl`: tork kontrolü
- `fast/gazebo/old_model_2cm.csv`: eski model
- `fast/gazebo/stage7_2cm.csv` ve `fast/gazebo/speed_1rad_20.csv`: deneme 7
- `fast/gazebo/velocity_2cm.csv`: deneme 10
