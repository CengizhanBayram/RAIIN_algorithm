# RAIIN_algorithm

What is RAIIN?"RAIIN" stands for Plateau-Aware Local Stochastic Hyperparameter Search for Adam2.It is a lightweight, validation-driven control policy designed to augment the Adam optimizer3. Unlike traditional, pre-scripted learning rate (LR) schedules (like Step or Cosine decay)4, RAIIN reacts online to the model's performance. When it detects that the validation metric has stopped improving (a "plateau"), it actively searches for better local hyperparameters without changing Adam's core update rule55.The Core ProblemMost deep learning training uses fixed or pre-defined LR schedules6. These schedules cannot adapt if the model gets stuck in a region where the validation loss stops improving7. This "plateau" might require small, critical adjustments to the learning rate (or momentum) that a static schedule will miss8.How RAIIN WorksRAIIN operates as a "single callback" that makes decisions at the end of each epoch, leaving the forward and backward passes unchanged999.Its logic is built on three phases:Plateau Detection:RAIIN monitors the validation loss ($L_t$). If the improvement in loss ($\Delta_t = L_{t-1} - L_t$) remains below a small threshold ($\delta$) for a specified number of consecutive epochs ($p$, or patience), it declares a plateau10.Local Stochastic Search:Once a plateau is detected, RAIIN performs a "local, log-scale stochastic search"11. It samples a new learning rate ($\eta_{t+1}$) from a log-uniform distribution centered around the best-known LR ($\eta_t^*$) within a given search span ($s_t^{(\eta)}$)12. It can optionally perform a similar search for Adam's $\beta_1$ (momentum) parameter13131313.The "Shrink-Expand-Rollback" Triad:This is the core decision-making engine that runs after the trial epoch14.Accept & Shrink (Exploitation): If the trial parameters result in a significant improvement (i.e., $L_{t+1} \le L_t^* - \delta$), the trial is accepted. The new parameters become the "best" ($\eta_{t+1}^*$, $\beta_{1t+1}^*$), and the search span is shrunk (multiplied by $\gamma < 1$) to focus on this new, promising region15.Degrade & Rollback (Safety): If the trial parameters cause a significant degradation in loss (i.e., $L_{t+1} \ge L_t^* + \rho$), the trial is rejected. The algorithm "rolls back" and resets the optimizer's parameters to the previous best-known settings ($\eta_t^*$, $\beta_{1t}^*$)16.Stall & Expand (Exploration): If the trial loss is neither significantly better nor worse (it "stalls"), a stall counter ($r$) is incremented. If the model stalls for $r_{max}$ consecutive epochs, RAIIN expands the search span (multiplied by $\alpha > 1$) to explore a wider area and escape the flat region17.Key AdvantagesNegligible Overhead: Because it is implemented as a simple, epoch-end callback and does not add any forward/backward passes, it adds "negligible overhead" to the wall-clock training time18181818181818.Effective: Across eight vision datasets, RAIIN improved the best-achieved validation loss on 6/8 datasets and the best validation accuracy on 6/8 datasets19. It showed the most pronounced gains on complex, many-class datasets like CIFAR-100, Food-101, and EuroSAT20202020.Drop-in Enhancement: It is a "practical" add-on 21that works on top of Adam without requiring changes to the model or the optimizer's internal state22.Safe: The "rollback" mechanism 23and hard bounds on the search space ($[\eta_{min}, \eta_{max}]$) 24 protect the training run from catastrophic divergence caused by a poor hyperparameter choice.
# RAIIN: Plateau-Aware Local Stochastic Hyperparameter Search for Adam

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17444126.svg)](https://doi.org/10.5281/zenodo.17444126)

[cite_start]Bu repo, "RAIIN: Plateau-Aware Local Stochastic Hyperparameter Search for Adam" [cite: 1] başlıklı makalede sunulan algoritmanın implementasyonunu içerir.

[cite_start]RAIIN, Adam optimizer'ın temel güncelleme kuralını değiştirmeden [cite: 5] [cite_start]onu destekleyen, doğrulama (validation) kayıplarına duyarlı, hafif bir kontrol politikasıdır[cite: 5]. [cite_start]Geleneksel sabit veya önceden ayarlanmış öğrenme oranı (LR) programlarının aksine [cite: 4][cite_start], RAIIN, model eğitimi bir platoya ulaştığında "online" olarak tepki verir[cite: 13, 15].

## Temel Özellikler

* [cite_start]**Adam ile Uyumlu:** Adam'ın temel güncelleme denklemlerini değiştirmez; sadece her epoch başında kullanılacak LR'yi (ve isteğe bağlı olarak $\beta_1$'i) seçer[cite: 27].
* [cite_start]**Plato Odaklı:** Yalnızca doğrulama metrikleri (örn. kayıp) ilerlemeyi durdurduğunda (bir plato tespit edildiğinde) devreye girer[cite: 29, 31].
* [cite_start]**Düşük Maliyet (Negligible Overhead):** İleri/geri hesaplama adımları eklemez[cite: 19, 123]. [cite_start]Bir "single callback" (geri çağırım) olarak uygulanır ve epoch sonunda çalışır[cite: 7, 81].
* [cite_start]**Güvenli Arama:** "Shrink-Expand-Rollback" üçlüsü sayesinde riskli hiperparametre denemelerine karşı koruma sağlar[cite: 6, 15].

## Nasıl Çalışır: Shrink-Expand-Rollback

[cite_start]RAIIN bir platoya (belirlenen `patience` süresi boyunca `min_improve` eşiğinden daha az iyileşme) ulaştığında [cite: 29][cite_start], o anki en iyi öğrenme oranı ($\eta^*$) etrafında log-ölçekli rastgele bir deneme yapar[cite: 32]. Bu denemenin sonucuna göre üç karar verir:

1.  **Accept & Shrink (Kabul Et & Daralt):** Kayıp belirgin şekilde iyileşirse (`L_{t+1} \le L_t^* - \delta`), yeni LR'yi "en iyi" olarak kabul eder ve daha hassas arama için arama aralığını (span) daraltır (exploitation)[cite: 39, 40].
2.  [cite_start]**Degrade & Rollback (Bozulma & Geri Al):** Kayıp belirgin şekilde kötüleşirse (`L_{t+1} \ge L_t^* + \rho`), denemeyi reddeder ve güvenli olan önceki en iyi ayarlara geri döner (safety)[cite: 44, 45, 46].
3.  **Stall & Expand (Duraksama & Genişlet):** Kayıp değişmezse (duraksarsa), bir sayaç artar. [cite_start]Bu sayaç bir eşiği (`r_max`) aşarsa, mevcut bölgeden çıkmak için arama aralığını genişletir (exploration)[cite: 48, 49, 51].

## Kullanım (TensorFlow/Keras Örneği)

[cite_start]RAIIN, makalede bir TensorFlow/Keras callback'i olarak uygulanmıştır[cite: 77, 81].

```python
import tensorflow as tf
# Bu callback'in implemente edildiği varsayılır
from raiin_callback import RAIIN 

# 1. Modeli ve Adam optimizer'ı hazırla
model = build_my_cnn_model()
# Başlangıç LR'si Adam optimizer'a verilir
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001) 
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

# 2. RAIIN Callback'ini başlat
# (Parametre isimleri makaledeki tanımlara göre uyarlanmıştır)
raii_controller = RAIIN(
    validation_data=(x_val, y_val),
    patience=5,                   # p [cite: 75]
    min_improve=1e-3,             # δ [cite: 75]
    lr_span_init=2.0,             # s_0^(η) [cite: 75]
    lr_span_decay=0.75,           # γ [cite: 75]
    expand_on_stall=1.4,          # α [cite: 75]
    stall_patience=3,             # r_max [cite: 75]
    revert_margin=5e-4,           # ρ [cite: 75]
    lr_min=1e-7,                  # η_min [cite: 54]
    lr_max=1e-2,                  # η_max [cite: 54]
    
    # Opsiyonel Beta1 Araması
    beta1_search=True,            # Momentum aramasını aç/kapa [cite: 55]
    beta1_min=0.85,               # β_1min [cite: 76]
    beta1_max=0.95,               # β_1max [cite: 76]
    beta1_k=4                     # beta1'i her k epoch'ta bir sına (coordinate search) [cite: 76]
)

# 3. Modeli eğit
model.fit(
    x_train, 
    y_train,
    epochs=100,
    batch_size=512,               # [cite: 72]
    validation_data=(x_val, y_val),
    callbacks=[raii_controller]   # Callback'i modele ekle
)
