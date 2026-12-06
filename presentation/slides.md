---
marp: true
theme: default
paginate: true
size: 16:9
---

<!-- _paginate: false -->

# Predikce komerčního úspěchu videoher

Binární klasifikace na datasetu *Video Game Sales with Ratings*

ZSU — Projekt, část 2  
Dataset: `Video_Games_Sales_as_at_22_Dec_2016.csv` | `mrusnokk`

---

## 1. Úloha a čištění dat

* **Cíl:** `is_hit = 1` pro `Global_Sales >= 1,0 mil.`, jinak `0`
* **Příznaky (9):**
  * číselné: `Year_of_Release`, `Critic_Score`, `Critic_Count`, `User_Score`
  * kategorické: `Platform`, `Genre`, `Rating`, `Publisher`, `Developer`
* **Čištění (`16 719 → 16 713` her):**
  * `User_Score == "tbd"` (2 425×) → `NaN` + převod na `float`
  * smazány 2 řádky bez názvu/žánru a 4 řádky s rokem `> 2016`
  * 51,3 % chybějících `Critic_Score` ponecháno

---

## 2. Nevyváženost tříd a chybějící recenze

![w:1050](figures/fig_1_eda.png)

* **12,4 % hitů vs. 87,6 % běžných her** — accuracy nestačí (samé nuly = 87,6 %, F1 = 0)
* **Absence `Critic_Score` nese signál:** 8,4 % vs. 16,7 % hitů → řádky nemažeme

---

## 3. Data Leakage a příprava dat

**Odstraněno (Data Leakage):**
* `NA / EU / JP / Other_Sales`, `Global_Sales` — přímý součet cíle
* `User_Count` — roste až po prodejích
* `Name` — jen bokem (`meta_df`) pro Error Analysis

**Split & Pipeline:**
* **80 / 20** (`stratify=y`) před úpravami — `test` (`3 343` her) uzamčen
* Čísla: medián + `add_indicator=True` + `StandardScaler`
* Kategorie: `"Missing"` + `OneHotEncoder(min_frequency=20)` → **199 rysů, 0 NaN**

---

## 4. Porovnání modelů (5-fold StratifiedKFold)

![w:1020](figures/fig_2_models.png)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | **0,905** | **0,708** | **0,402** | **0,512** | **0,879** | **0,609** |
| Random Forest | 0,903 | 0,702 | 0,390 | 0,500 | 0,871 | 0,573 |
| Logistic Regression | 0,901 | 0,698 | 0,356 | 0,470 | 0,863 | 0,565 |
| Dummy (`most_frequent`) | 0,876 | 0,000 | 0,000 | 0,000 | 0,500 | 0,124 |

* Vítězí **HistGradientBoosting**, všechny modely ale mají při prahu `0,50` nízký Recall (~40 %)

---

## 5. Ladění hyperparametrů (Optuna)

![w:1060](figures/fig_3_optuna.png)

* 30 pokusů (`TPESampler`), 5-fold CV na `X_train` podle `ROC-AUC`
* CV `ROC-AUC`: **0,8786 → 0,8805** (výchozí nastavení už bylo silné)
* Největší vliv: **`max_leaf_nodes`** (>50 %), `max_iter`, `min_samples_leaf`

---

## 6. Ladění rozhodovacího prahu (CV)

![w:640](figures/fig_4_threshold.png)

| Varianta (CV) | Práh | Precision | Recall | **F1** |
|---|---:|---:|---:|---:|
| Default HGB | 0,50 | 0,708 | 0,402 | 0,513 |
| Tuned HGB | 0,50 | 0,700 | 0,402 | 0,511 |
| **Tuned HGB** | **0,26** | **0,547** | **0,608** | **0,576** |

* Out-of-fold na `X_train`: práh **`0,26`** zvedl **Recall 40 % → 61 %** a **F1 0,51 → 0,58**

---

## 7. Finální výsledky na Test setu

![w:980](figures/fig_5_confusion.png)

* **Test set (`3 343` her, `415` hitů):** `ROC-AUC 0,893` (CV 0,880) | `PR-AUC 0,634` | **`F1 0,589`**
* **Žádné přeučení** — práh `0,26` zachytil **254 hitů místo 163** (Recall `61,2 %`, Precision `56,7 %`)

---

## 8. Důležitost příznaků a Error Analysis

![w:540](figures/fig_6_perm.png)

* **Top příznaky:** `Publisher` (`0,075`), `Critic_Score` (`0,064`) *(neznamená kauzalitu)*
* **False Positives (194):** vysoce hodnocené menší prodeje (*ICO*, *Doom 3* PC), těsně pod 1M (*DiRT 2*: 0,99M)
* **False Negatives (161):** bundly (*Kinect Adventures!* 21,8M), velké značky bez `Critic_Score` (*CoD: BO3*, *FIFA 12*, *Minecraft*)
* **Hlavní slabina:** bez `Critic_Score` klesá Recall **66,6 % → 49,2 %**; nejvíc chyb u *Platform / Sports / Shooter*

---

## 9. Závěr a limitace

* **Výsledek:** `HistGradientBoosting` + práh `0,26` → Test **ROC-AUC 0,893**, **F1 0,589**, **Recall 61,2 %**
* **Největší přínos:** prevence data leakage + snížení rozhodovacího prahu
* **Limitace dat:**
  * 51 % chybějících `Critic_Score`
  * převážně krabicové konzolové prodeje (chybí digitál, PC, mobily — např. *Minecraft*)
  * chybí marketing, síla série a informace o bundlech
* **Další krok:** doplnit chybějící recenze z externích zdrojů a digitální prodeje
