---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 23px;
    color: #1e293b;
    padding: 46px 56px;
  }
  h1 { color: #0f172a; font-size: 42px; margin-bottom: 12px; }
  h2 { color: #1d4ed8; font-size: 30px; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; margin-bottom: 18px; }
  table { font-size: 18px; width: 100%; }
  .cols { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; align-items: center; }
  .box { background: #f8fafc; border-left: 4px solid #1d4ed8; padding: 14px 18px; border-radius: 6px; }
---

<!-- _paginate: false -->

# Predikce komerčního úspěchu videoher

### Binární klasifikace na datasetu Video Game Sales with Ratings

Základy strojového učení (ZSU) — Projekt, část 2  
Dataset: `Video_Games_Sales_as_at_22_Dec_2016.csv` (Kaggle)

* **16 713** vyčištěných her | **HistGradientBoosting** (Optuna + práh 0,26) | **Test ROC-AUC: 0,893**

---

## 1. Cíl projektu a příprava dat

* **Úloha:** Binární klasifikace — předpovědět, zda se hra stane **komerčním hitem** (`Global_Sales >= 1,0 mil.` kusů → třída `1`), nebo běžnou hrou (`< 1,0 mil.` → třída `0`).
* **Vstupní příznaky (9 sloupců):**
  * parametry hry: `Platform`, `Genre`, `Publisher`, `Developer`, `Rating`, `Year_of_Release`
  * úvodní recenze z Metacritic: `Critic_Score`, `Critic_Count`, `User_Score`
* **Čištění surových dat (`16 719 → 16 713` her):**
  * převod `User_Score == "tbd"` (2 425×) na `NaN` a datový typ `float`
  * odstranění 2 poškozených řádků bez `Name`/`Genre` a 4 anomálií s `Year_of_Release > 2016`
  * u více než poloviny her chybí `Critic_Score` (51,3 %) — nebyly odstraněny

---

## 2. Nevyváženost tříd a signál v chybějících datech

![w:1050](figures/fig_1_eda.png)

* **Nevyvážený target:** pouze **12,42 %** her (2 075) jsou hity, **87,58 %** (14 638) běžné hry.
  * Samotná **accuracy klame** (tipování samých nul dá 87,6 %, ale nezachytí žádný hit) → hodnotíme **F1, Precision, Recall, ROC-AUC a PR-AUC**.
* **Absence recenze nese informaci:** hry bez `Critic_Score` jsou hitem jen v **8,36 %** případů vs. **16,69 %** u her s recenzí → řádky zachováme a přidáme indikátor chybění.

---

## 3. Data Leakage a experimentální design

<div class="cols">
<div class="box">

**Odstranění Data Leakage**
* `NA / EU / JP / Other_Sales` + `Global_Sales` — přímý součet dává cílovou proměnnou
* `User_Count` — roste až zpětně podle počtu kupujících (*post-release leakage*)
* `Name` — identifikátor odložený do `meta_df` pro Error Analysis

</div>
<div class="box">

**Bezpečná validace & Pipeline**
* **Stratifikovaný split 80 / 20** ještě před úpravami:
  * Train: `13 370` her (`12,42 %` hitů)
  * Test: `3 343` her (`12,41 %` hitů) — **uzamčeno**
* `ColumnTransformer` + `Pipeline` uvnitř 5-fold CV:
  * Čísla: medián + `add_indicator=True` + `StandardScaler`
  * Kategorie: `"Missing"` + `OneHotEncoder(min_frequency=20)` → **199 rysů, 0 NaN**

</div>
</div>

---

## 4. Baseline a porovnání modelů (5-fold StratifiedKFold)

![w:1020](figures/fig_2_models.png)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC (± std) | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | **0,905** | **0,708** | **0,402** | **0,512** | **0,879 (±0,009)** | **0,609** |
| Random Forest | 0,903 | 0,702 | 0,390 | 0,500 | 0,871 (±0,010) | 0,573 |
| Logistic Regression (baseline) | 0,901 | 0,698 | 0,356 | 0,470 | 0,863 (±0,011) | 0,565 |
| Dummy (most_frequent) | 0,876 | 0,000 | 0,000 | 0,000 | 0,500 (±0,000) | 0,124 |

* `Dummy` potvrdil past accuracy (`87,6 %`, ale `F1 = 0`). Vítězí **HistGradientBoosting**, ale při prahu `0,50` zachytí jen **40 % hitů** (nízký Recall).

---

## 5. Optimalizace hyperparametrů v Optuně

![w:1050](figures/fig_3_optuna.png)

* **Nastavení:** 30 pokusů (`TPESampler`), 5-fold `StratifiedKFold` uvnitř `X_train`, cílová metrika `ROC-AUC`.
* **Výsledek:** CV `ROC-AUC` se mírně zvedlo z `0,8786` na **`0,8805`** (již výchozí `HistGradientBoosting` bylo silné).
* **Nejvlivnější parametry:** jasně dominuje **`max_leaf_nodes`** (>50 %), následováno `max_iter` a `min_samples_leaf`.

---

## 6. Ladění rozhodovacího prahu (CV out-of-fold)

<div class="cols">
<div>

![w:560](figures/fig_4_threshold.png)

</div>
<div>

| Varianta (CV) | Práh | Prec. | Recall | **F1** |
|---|---:|---:|---:|---:|
| Default HGB | 0,50 | 0,708 | 0,402 | 0,513 |
| Tuned HGB | 0,50 | 0,700 | 0,402 | 0,511 |
| **Tuned HGB** | **0,26** | **0,547** | **0,608** | **0,576** |

* Hledáno čistě na out-of-fold predikcích `X_train`.
* Snížení prahu z `0,50` na **`0,26`** zvedlo **Recall ze 40 % na 61 %** a **F1 z 0,51 na 0,58**.

</div>
</div>

---

## 7. Finální vyhodnocení na uzamčeném Test setu

![w:960](figures/fig_5_confusion.png)

* **Jednorázový test** na `3 343` neviděných hrách (`415` hitů): **žádné přeučení!**
  * `CV ROC-AUC 0,880` → **`Test ROC-AUC 0,893`** | **`Test PR-AUC 0,634`** (5× lepší než náhoda `0,124`)
* **Efekt prahu `0,26` na Test setu:** zachyceno **`254` hitů místo `163`** (**Recall `61,2 %`**, **F1 `0,589`**) za cenu vyššího počtu False Positives (`194` vs. `58`, Precision `56,7 %`).

---

## 8. Důležitost příznaků a Error Analysis

<div class="cols">
<div>

![w:560](figures/fig_6_perm.png)

* Nejvíc rozhoduje **`Publisher`** (`0,075`) a **`Critic_Score`** (`0,064`), nejméně `User_Score`, `Developer`, `Rating`.
* *Pozn.: ukazuje chování modelu, ne kauzalitu.*

</div>
<div>

**Kde model selhává?**
* **False Positives (194):** skvěle hodnocené hry s nižšími prodeji (*ICO* skóre 90, *Doom 3* PC) + těsně pod 1M (*DiRT 2*: `0,99M`).
* **False Negatives (161):** bundly ke konzoli (*Kinect Adventures!* `21,8M`, skóre 61) + velké značky bez `Critic_Score` (*Call of Duty: BO3*, *FIFA 12*, *Minecraft*).
* **Klíčová slabina:** bez `Critic_Score` klesá Recall ze **`66,6 %` → `49,2 %`**.
* **Podle žánru:** nejvyšší chybovost u *Platform (18 %)*, *Sports (15 %)*, *Shooter (14 %)*.

</div>
</div>

---

## 9. Závěr a možná zlepšení

* **Výsledek projektu:**
  * Naladěný **`HistGradientBoosting`** s optimálním prahem **`0,26`** dosáhl na uzamčeném test setu **`ROC-AUC 0,893`**, **`PR-AUC 0,634`**, **`F1 0,589`** a **`Recall 61,2 %`** bez známek přeučení.
  * Rigorózní experimentální postup (`Pipeline`, stratifikace, odstranění leakage, 5-fold CV, Optuna, jednorázový test) potvrdil, že u nevyvážených dat má vedle modelu zásadní dopad **volba prahu**.
* **Hlavní limitace datasetu:**
  * Chybějící `Critic_Score` u 51 % her (přímý pokles Recallu o 17 p.b.).
  * Převážně **krabicové konzolové prodeje** — chybí digitální, PC a mobilní prodeje (např. *Minecraft* na PS4 má v datech jen `4,32M`, *Doom 3* PC jen `0,10M`).
  * Chybí informace o marketingovém rozpočtu, síle série a bundlech ke konzolím.
* **Další krok v praxi:** doplnit chybějící recenze z externích zdrojů (Metacritic / OpenCritic) a přidat příznaky pro sérii a digitální distribuci.
