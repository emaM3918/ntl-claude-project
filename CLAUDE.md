# NTL Claude projekt: atribucija teksta Claude modelima

Studentski projekt (2 članice tima). Cilj: klasificirati koji je od 5 Claude modela (`claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`) napisao zadani odlomak. Skup podataka: Kaggle `seyitkaangunes/ntl-extra-api-passages`.

Projekt slijedi zadanu strukturu od 6 faza: 1. EDA, 2. predobrada, 3. inženjerstvo značajki, 4. modeliranje, 5. evaluacija, 6. interpretacija i zaključak. Svaka faza ima kod, tekstualna obrazloženja i vizualizacije. Traži se: referentni model (baseline) i ablacijska analiza, metodološki ispravna evaluacija bez curenja podataka, **testni skup se ne smije koristiti za optimizaciju**, reproducibilnost i obrazložene odluke.

## Status (prosinac 2026.)
- Faze 1–3 su gotove. **Sljedeća je faza 4 (modeliranje).**
- Tekst u notebookovima pišemo **na hrvatskom**: zapažanja nakon svakog koraka, uz konkretne brojke iz izlaza.

## Struktura i pokretanje
```
data/raw/                 # izvorni CSV-ovi (u gitu)
data/processed/           # GENERIRANO, nije u gitu (stvaraju ga notebookovi 02 i 03)
notebooks/01_eda.ipynb
notebooks/02_preprocessing.ipynb         # -> data/processed/passages_clean.csv
notebooks/03_feature_engineering.ipynb   # -> split.csv, passages_features.csv, feature_sets.json
outputs/figures/          # grafovi, prefiks = broj faze (01_, 03_, ...)
outputs/03_feature_engineering_results.csv
```
- Python okruženje: `.venv` u korijenu (sklearn 1.7, pandas, seaborn). Kernel notebooka koristi ga.
- Notebookovi se pokreću **redom 01 → 02 → 03**. Svaki mora raditi samostalno od vrha prema dnu (putanje su relativne iz `notebooks/`: `../data/...`).
- `03_feature_engineering` traje oko 11 minuta (TF-IDF kombinacije unutar CV-a).
- `RANDOM_STATE = 42` svugdje.

## Podaci: ključne činjenice
- 4.998 redaka; uklonjene su 2 nepotpune `prompt_id` grupe (`g0678`, `g0829`), pa ostaje **4.990 = 998 promptova × 5 modela**. Klase su savršeno uravnotežene (998 po klasi).
- Svih 5 modela odgovara na **isti prompt**. Tema je zato zajednička unutar grupe i ne razlikuje modele.
- `domain`, `task_type` i `topic` jednaki su unutar grupe. `target_words` je nasumično dodijeljen po tekstu i ima istu raspodjelu za sve modele. Sami po sebi nose 0 informacije (MI = 0).
- Modeli gotovo točno pogađaju `target_words` (r(`n_words`, `target_words`) = 1,00). Informacija je u **odstupanju**: `word_ratio` i `word_diff` imaju najveći MI.
- Nema NaN vrijednosti ni duplikata; `line_breaks` je konstantan i uklonjen.

## Metodološka pravila (ne kršiti)
- **Grupna podjela po `prompt_id`**: `GroupKFold(5)` za CV, `GroupShuffleSplit` za testni skup. Odgovori na isti prompt nikad ne smiju biti i u treningu i u validaciji.
- **Testni skup** = 20 % grupa (1.000 zapisa, 200 po klasi), spremljen u `data/processed/split.csv` (stupci `id`, `prompt_id`, `split`). Koristi se **samo za konačnu evaluaciju u fazi 5**. Sve odluke donose se CV-om na trening skupu (3.990 zapisa).
- Sve što uči iz podataka (scaler, TF-IDF, odabir, PCA/SVD) ide **unutar `Pipeline`/`ColumnTransformer`**.
- Metrika: **macro F1** (svaka klasa jednako važna), uz std kroz foldove. Razlike manje od std (≈ 0,01–0,02) ne smatramo značajnima.
- `topic` se ne koristi kao značajka (pamćenje teme umjesto stila).

## Donesene odluke i obrazloženja
- **Ekstremne vrijednosti (IQR 1,5)** su zadržane: nisu greške nego stilski signal, a 201 od 225 ekstrema u `word_diff` dolazi od `sonnet-5` i `opus-4-6`. Brisanje bi narušilo ravnotežu klasa i potpunost grupa. `StandardScaler` **ne** ublažava ekstreme; za fazu 4/5 se kao eksperiment mogu isprobati `RobustScaler`, `log1p` ili winsorizacija naučena na trening foldu.
- **Bez SMOTE-a i augmentacije**: klase su uravnotežene, a sintetička interpolacija ne daje stvarne tekstove i razvodnila bi stil.
- **Faza 3, konačna reprezentacija** (`data/processed/feature_sets.json`):
  - TF-IDF riječi: n-grami 1–2, `min_df=2`, `sublinear_tf`, `lowercase=False`, `token_pattern=r"(?u)\b\w+\b|[^\w\s]"` (interpunkcija kao tokeni)
  - TF-IDF znakova: `char_wb` 2–5, `min_df=3`, `sublinear_tf`
  - 19 stilometrijskih značajki (`numeric_selected`) uz `StandardScaler`. Izbačeni su `target_words`, `n_words` i `char_len` (duljina) te redundantni `contraction_ratio` i `long_word_ratio`.
  - Bez automatskog odabira (MI/χ² su pogoršali rezultat) i bez PCA/SVD (SVD čuva temu, a odbacuje stil).

## Rezultati faze 3 (5-fold GroupKFold, LogisticRegression, zadani C=1)
| Reprezentacija | macro F1 |
|---|---|
| Slučajni klasifikator | 0,226 |
| Baseline faze 2 (11 num. + one-hot) | 0,430 |
| Stilometrija 24 / 19 | 0,479 / 0,473 |
| TF-IDF riječi s interpunkcijom / znakova | 0,450 / 0,455 |
| **TF-IDF riječi + znakova + stilometrija 19** | **0,554 ± 0,013** |

Stilometrija i TF-IDF su komplementarni. HistGradientBoosting na stilometriji daje približno isto kao LR (0,485), pa zaključci ne ovise o klasifikatoru.

## Ideje za fazu 4 i dalje
- Usporediti barem 2 modela (npr. LogisticRegression, LinearSVC, SGD, Complement/Multinomial NB na TF-IDF-u, HistGradientBoosting na stilometriji) i ansambl ako ima smisla.
- Optimizacija hiperparametara (Grid/RandomSearch s `GroupKFold` na trening skupu): `C`, težine TF-IDF blokova naspram stilometrije, rasponi n-grama.
- Faza 5: usporediti nasumični KFold i GroupKFold (3. istraživačko pitanje: koliko nasumična podjela precjenjuje točnost), procjena na testnom skupu.
- Faza 6: važnost značajki / SHAP, matrica zabune (koji se modeli najčešće miješaju).

## Konvencije
- Boje modela su fiksne u svim grafovima: fable `#257de0`, opus-4-6 `#f47230`, opus-4-8 `#00b894`, opus-5 `#f2a600`, sonnet-5 `#ee7fac`.
- Grafovi se spremaju u `outputs/figures/<faza>_<naziv>.png` (dpi 150).
- Ne commitati `data/processed/` ni `.venv`.
