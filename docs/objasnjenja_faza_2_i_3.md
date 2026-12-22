# Objašnjenja: 2. faza (predobrada) i 3. faza (inženjerstvo značajki)

Bilješke uz notebookove `02_preprocessing.ipynb` i `03_feature_engineering.ipynb`: što smo radili, zašto, i kako to obrazložiti.

---

## Dio 1: 2. faza, predobrada podataka

### 1.1. Uklanjanje nepotpunih `prompt_id` grupa

Svaki prompt bi trebao imati 5 odgovora, po jedan od svakog modela. Dvije grupe (`g0678`, `g0829`) imaju samo 4, pa smo ih uklonili. Ostaje **4.990 zapisa = 998 promptova × 5 modela**, s točno 998 zapisa po klasi.

**Problem u staroj verziji notebooka.** Kod nije osiguravao da se uklanjanje stvarno izvede prije ostatka obrade. Rezultat je ovisio o redoslijedu ručnog pokretanja ćelija:
- pokretanje od vrha prema dnu javilo bi grešku, jer je ćelija za uklanjanje koristila `df` prije nego što je bio stvoren
- EDA grafovi bili su nacrtani na 4.998 redaka, prije uklanjanja
- prva ćelija 2. faze radila je `df = passages.copy()` i time poništavala uklanjanje

Završne tablice 2. faze (998 po klasi, 33 značajke) ipak su bile izračunate na ispravnih 4.990 redaka, pa su tekstualni zaključci bili točni. Model još nije bio treniran, pa ništa nije pogrešno naučeno. Riječ je o 8 od 4.998 redaka.

**Sada:** učitavanje → uklanjanje nepotpunih grupa → računanje značajki. Uklanjanje se radi i u `01_eda` (za analizu) i u `02_preprocessing` (kao stvarni korak čišćenja), pa svaki notebook radi samostalno i uvijek daje isti rezultat. To je **reproducibilnost** koju traže smjernice.

### 1.2. Ekstremne vrijednosti (IQR metoda)

**Što je IQR metoda:** ekstremom smatramo vrijednost izvan raspona [Q1 − 1,5·IQR, Q3 + 1,5·IQR], gdje je IQR = Q3 − Q1. Kod nas je takvih 2–5 % po značajki.

#### Zašto smo ih uopće tražili?
Traženje ekstrema ne znači da ćemo ih obrisati. To je **dijagnostika**: prvo pogledamo, pa onda odlučimo.
1. **Provjera jesu li greške:** ekstrem može biti pokvaren zapis (prazan ili odrezan tekst, pogrešno kodiranje) ili stvarna, neobična vrijednost. Bez provjere to ne znamo.
2. **Saznanje tko ih stvara:** raspodjela po modelima pokazala je da ekstremi nisu slučajni (tablica niže).
3. **Odluka o daljnjim koracima:** znamo da treba pripaziti kod skaliranja i kod modela osjetljivih na skalu.
4. **Smjernice** traže „analizu i obradu anomalija“ i obrazloženje svake odluke. Odluka „zadržavamo ih“ vrijedi samo ako je potkrijepljena analizom.

#### Zašto smo ih zadržali?
**1. Ekstremi nose informaciju o klasi.** Broj zapisa izvan 1,5 × IQR po modelu:

| Model | word_diff | word_ratio | avg_sentence_len | punct_ratio |
|---|---|---|---|---|
| claude-fable-5 | 5 | 1 | 17 | 20 |
| claude-opus-4-6 | 69 | 74 | 42 | 13 |
| claude-opus-4-8 | 10 | 19 | 18 | 20 |
| claude-opus-5 | 9 | 10 | 18 | 40 |
| claude-sonnet-5 | **132** | 70 | 33 | 38 |

Od 225 ekstrema u `word_diff`, njih 201 dolazi od `sonnet-5` i `opus-4-6`, koji sustavno pišu dulje od zadanog. Brisanjem bismo uklonili upravo signal po kojem ih prepoznajemo.

**2. Nisu greške.** Nema NaN ni beskonačnih vrijednosti, praznih tekstova ni duplikata. Ekstremi su stvarni tekstovi. IQR pravilo označava vrijednosti koje vrijedi pogledati, a ne neispravne vrijednosti. Primjer: `digit_ratio` ima 523 „ekstrema“ samo zato što većina tekstova nema nijednu znamenku.

**3. Brisanje bi narušilo strukturu skupa.** Barem jedan ekstrem ima 842 retka (16,9 %), raspoređena u 527 od 998 grupa. Brisanjem bi se:
- izgubila ravnoteža klasa (`sonnet-5` bi izgubio najviše zapisa)
- više od pola grupa ostalo bez svih 5 odgovora
- model učio na „uljepšanim“ podacima, a na novim tekstovima bi ipak susretao ekstreme, pa bi procjena bila previše optimistična

#### Ispravak: standardizacija ne ublažava ekstreme
U prvoj verziji pisalo je da utjecaj ekstrema „ublažavamo standardizacijom“. To **nije točno**. `StandardScaler` računa srednju vrijednost i standardnu devijaciju, a obje su i same osjetljive na ekstreme. Ekstremi nakon skaliranja ostaju jednako udaljeni u relativnom smislu. Tekst u notebooku je ispravljen.

Ako želimo smanjiti utjecaj ekstrema, to je **eksperiment za kasnije faze**:
- `RobustScaler` (skalira po medijanu i IQR-u)
- `log1p` transformacija asimetričnih omjera
- winsorizacija (odsijecanje na percentile), s granicama naučenima samo na trening foldu

Modeli temeljeni na stablima (Random Forest, gradient boosting) ionako nisu osjetljivi na ekstreme.

#### Što smo iz ekstrema stvarno zaključili

| Zaključak | Status |
|---|---|
| Ekstremi su stilski signal, pa ih zadržavamo | **odluka** (faza 2) |
| `word_diff` i `word_ratio` bi mogli biti jake značajke | **hipoteza**, potvrđena u fazi 3 (najveći MI) |
| `RobustScaler` ili `log1p` mogli bi pomoći modelima osjetljivima na skalu | **hipoteza** za fazu 4/5 |
| Modeli temeljeni na stablima nisu osjetljivi na ekstreme | opće znanje |

Analiza ekstrema ne govori što će sigurno raditi, nego **gdje vrijedi eksperimentirati**.

### 1.3. Macro F1: zašto ta metrika

Macro F1 **nije** odabran zbog ekstrema. To su dvije odvojene odluke.
- Zadatak je višeklasna klasifikacija s 5 klasa. Macro F1 izračuna F1 za svaku klasu posebno i uzme prosjek, pa **svaki model jednako vrijedi**.
- **Vidi se i slabija klasa:** ako se dva slična Opusa međusobno miješaju, macro F1 pada, dok bi točnost (accuracy) to sakrila.
- Kod nas su klase savršeno uravnotežene, pa su macro F1 i accuracy blizu. Macro F1 je ipak standardni i sigurniji izbor.

Za izvještaj odluke pišemo odvojeno: ekstremi su zadržani kao stilski signal; SMOTE nije potreban jer su klase uravnotežene; metrika je macro F1 jer svaka klasa vrijedi jednako.

### 1.4. SMOTE: što je i zašto ga nismo koristili

**SMOTE** (*Synthetic Minority Over-sampling Technique*), hrvatski opisno **tehnika sintetičkog povećanja uzorka manjinske klase**, služi za neuravnotežene klase. Za manjinsku klasu stvara umjetne primjere:
1. uzme primjer A iz manjinske klase
2. nađe njegovih k najbližih susjeda iz iste klase (obično k = 5) i izabere jednog, B
3. stvori novu točku između njih: `novi = A + λ · (B − A)`, gdje je λ nasumičan broj između 0 i 1
4. ponavlja dok se klase ne izjednače

Pametniji je od običnog kopiranja redaka (oversamplinga), jer model ne uči napamet iste točke.

**Zašto ga nismo koristili:**
1. **Nemamo problem koji SMOTE rješava:** svih 5 klasa ima točno 998 zapisa. Ovo je glavni i dovoljan razlog.
2. **Sintetički primjeri ne bi bili pravi tekstovi:** SMOTE radi s brojevima, a ne s tekstom. Interpolirani `n_words` i `char_len` međusobno se ne bi slagali, a kod TF-IDF-a bi nastalo „pola jedne riječi i trećina druge“. Stil koji želimo prepoznati bi se razvodnio.
3. **Rizik curenja podataka:** SMOTE se smije primijeniti samo na trening fold, i to samo na primjere iz trening `prompt_id` grupa. To je izvedivo, ali dodaje složenost bez koristi.

**Kad bi imao smisla:** da je npr. jedna klasa imala 200 zapisa, a ostale po 1.000, redom bismo razmotrili `class_weight="balanced"`, undersampling, pa tek onda SMOTE (samo na numeričkim značajkama i unutar trening folda).

**Hrvatski naziv:** ustaljenog nema, koristi se kratica SMOTE. Pri prvom spominjanju piše se npr. „tehnika sintetičkog povećanja uzorka manjinske klase (engl. *Synthetic Minority Over-sampling Technique*, SMOTE)“. Oversampling je *povećanje uzorka* ili *naduzorkovanje*, a undersampling *smanjenje uzorka* ili *poduzorkovanje*.

---

## Dio 2: 3. faza, inženjerstvo značajki

### 2.1. Što smo htjeli saznati

**Kako tekst pretvoriti u brojeve tako da klasifikator najbolje razlikuje 5 modela?**

Usporedba mora biti poštena, pa je model uvijek bio isti: logistička regresija sa zadanim postavkama. Mijenjali smo samo značajke. Ako se rezultat promijeni, to je zbog značajki, a ne zbog modela. Odabir i podešavanje modela slijede u 4. fazi.

### 2.2. Korak 0: testni skup i referentne točke

Prije svake usporedbe izdvojili smo **20 % `prompt_id` grupa** (1.000 zapisa, 200 po klasi) kao testni skup (`GroupShuffleSplit`) i spremili podjelu u `data/processed/split.csv`. Testni skup u ovoj fazi nismo dirali, jer smjernice zabranjuju korištenje testnog skupa za odluke, a odabir značajki je odluka. Koristit će se tek u 5. fazi.

Sve usporedbe rađene su **5-fold `GroupKFold` validacijom** na preostalih 3.990 zapisa. Sve transformacije (TF-IDF, skaliranje, odabir, PCA) nalaze se unutar `Pipeline`-a, pa se uče samo na trening dijelu svakog folda. Tako nema curenja podataka.

| Referenca | macro F1 |
|---|---|
| Nasumično pogađanje (DummyClassifier) | 0,226 |
| **Baseline**: značajke iz 2. faze | **0,430** |

### 2.3. Korak 1: ekstrakcija novih značajki

**a) 13 novih stilometrijskih značajki.** Brojali smo točka-zareze, dvotočke, crtice (—), Markdown zvjezdice, skraćenice (*don't, it's*), zagrade, navodnike i složenice sa spojnicom, sve podijeljeno s brojem riječi da ne ovisi o duljini. Dodali smo i leksičku raznolikost prvih 50 riječi (`ttr_50`), udio dugih riječi i ujednačenost duljine rečenica (`sent_len_std`). Računaju se za svaki tekst zasebno, pa ne uzrokuju curenje.

Rezultat: **0,431 → 0,479 (+0,048)**. Razlike među modelima:
- `claude-opus-5` najviše koristi točka-zarez i dvotočku, a rečenice su mu najneujednačenije
- `claude-opus-4-6` najrjeđe koristi točka-zarez i dvotočku, a najčešće Markdown zvjezdice
- `claude-sonnet-5` najviše koristi skraćenice
- `claude-opus-4-8` najrjeđe koristi crtice

**b) TF-IDF.** Tekst postaje tablica u kojoj je svaka riječ ili niz znakova jedan stupac, s vrijednošću koja govori koliko je taj element važan u tekstu.

| Varijanta | macro F1 |
|---|---|
| Riječi, standardno (mala slova, bez interpunkcije) | 0,415 |
| Riječi + interpunkcija i velika slova | 0,450 |
| Nizovi od 2 do 5 znakova (`char_wb`) | 0,455 |

- Standardni TF-IDF baca interpunkciju, a ona je jedan od najjačih tragova stila. Kad je zadržimo, rezultat raste za +0,035.
- Unatoč oko 80.000 stupaca, TF-IDF sam **ne nadmašuje 24 stilometrijske značajke**. Svih 5 modela piše na istu temu (isti prompt), pa riječi o temi ne pomažu razlikovati modele, a `GroupKFold` sprječava da klasifikator pamti teme.

### 2.4. Korak 2: odabir značajki

1. **Neinformativne značajke:** `target_words`, `domain` i `task_type` imaju međusobnu informaciju s modelom **0**. `domain` i `task_type` jednaki su za svih 5 modela unutar grupe, a `target_words` je nasumično dodijeljen i jednako raspoređen (medijan 100,5–104 za sve modele).
2. **Redundantne značajke** (|r| > 0,85):
   - `n_words`, `target_words` i `char_len` (r ≥ 0,98): modeli gotovo točno pogađaju zadanu duljinu, pa je bitno samo **odstupanje** od nje. `word_ratio` i `word_diff` su najinformativnije značajke od svih (MI 0,23 i 0,17).
   - `contraction_ratio`–`apostrophe_ratio` (r = 0,98) i `long_word_ratio`–`avg_word_len` (r = 0,89)
3. **Ablacija:** uklanjanje tih 5 značajki mijenja rezultat s 0,479 na 0,473, što je **unutar šuma** (std ±0,02).
4. **Automatski odabir** (zadržavanje samo najboljih k značajki ili n-grama, `SelectKBest` s MI i χ²) svaki put je **pogoršao** rezultat. Kod n-grama F1 pada s 0,455 (svi) na 0,368 (1.000 n-grama). Informacija je raspršena po mnogo značajki, a regularizirana logistička regresija sama dobro podnosi velik broj značajki.

**Odluka:** zadržavamo ručno očišćen skup od **19 stilometrijskih značajki**. Rezultat je isti, skup je jednostavniji, a bez jako koreliranih parova lakše je tumačiti važnost značajki u 6. fazi (korelirane značajke „dijele“ važnost u SHAP-u).

### 2.5. Korak 3: redukcija dimenzionalnosti

- **PCA** na 19 stilometrijskih značajki: za 90 % varijance treba **15 od 19** komponenti, pa nema puno toga za sažeti (značajke su slabo korelirane). U 2D projekciji modeli se potpuno preklapaju. Rezultat raste s brojem komponenti (2 → 0,316, 15 → 0,466), ali ne dostiže svih 19 značajki (0,473).
- **TruncatedSVD (LSA)** na TF-IDF-u: veliki pad (0,455 → 0,315 sa 100 komponenti, 0,375 s 300). SVD čuva smjerove u kojima se tekstovi najviše razlikuju, a to je **tema**. Stilske razlike su suptilne i SVD ih odbaci. Klasični PCA se ne koristi na TF-IDF-u jer zahtijeva centriranje rijetke (*sparse*) matrice.

**Odluka:** redukciju dimenzionalnosti ne koristimo.

### 2.6. Korak 4: kombinacija i analiza utjecaja

| Reprezentacija | macro F1 |
|---|---|
| Baseline faze 2 | 0,430 |
| Samo stilometrija (19) | 0,473 |
| Samo TF-IDF (riječi + znakovi) | 0,487 |
| TF-IDF riječi + stilometrija | 0,521 |
| TF-IDF znakova + stilometrija | 0,543 |
| **TF-IDF riječi + znakova + stilometrija (19)** | **0,554 ± 0,013** |
| isto sa 24 stilometrijske značajke | 0,559 ± 0,021 |

**Glavni nalaz:** stilometrija i TF-IDF su **komplementarni**. Stilometrija opisuje opći stil (ritam, interpunkciju, duljinu), a TF-IDF konkretne navike u izboru riječi i pisanju. Zajedno daju **+0,12** u odnosu na baseline.

**Kontrola:** drugačiji, nelinearni model (HistGradientBoosting) daje na stilometriji gotovo isto što i logistička regresija (0,485 naspram 0,479). Zaključci o značajkama zato ne ovise o izboru klasifikatora.

**Ablacija, sažetak:**

| Postupak | Utjecaj na macro F1 |
|---|---|
| 13 novih stilometrijskih značajki | +0,048 |
| Interpunkcija i velika slova u TF-IDF-u riječi | +0,035 |
| Kombinacija TF-IDF-a i stilometrije | +0,067 u odnosu na najbolju pojedinačnu skupinu |
| Uklanjanje 5 redundantnih/neinformativnih značajki | −0,006 (unutar šuma) |
| Automatski odabir (MI, χ²) | pogoršava, do −0,09 |
| PCA / TruncatedSVD | pogoršava, do −0,16 |

### 2.7. Što to znači za projekt

- Macro F1 od oko 0,55 nije visok, ali je zadatak težak: to su verzije **iste obitelji** modela, a slučajno pogađanje daje 0,226.
- **Djelomičan odgovor na 2. istraživačko pitanje:** najinformativnije su značajke odstupanja od zadane duljine (`word_ratio`, `word_diff`) i interpunkcije (`punct_ratio`, `semicolon_ratio`, `comma_ratio`, `colon_ratio`). Potpuna analiza slijedi u 6. fazi.
- **Konačna reprezentacija za 4. fazu** (u `data/processed/feature_sets.json`): TF-IDF riječi s interpunkcijom (1–2), TF-IDF znakova (2–5) i 19 stilometrijskih značajki, bez automatskog odabira i bez redukcije dimenzionalnosti.
- **Ograničenja:** sve je izmjereno sa zadanim postavkama logističke regresije (`C = 1`). U 4. fazi slijede usporedba više modela i optimizacija hiperparametara, pa se očekuje još poboljšanja. Razlike manje od standardne devijacije (oko 0,01–0,02) ne smatramo značajnima.

---

## Gdje je što
- Notebookovi: `notebooks/02_preprocessing.ipynb`, `notebooks/03_feature_engineering.ipynb`
- Grafovi 3. faze: `outputs/figures/03_*.png`
- Tablica svih rezultata 3. faze: `outputs/03_feature_engineering_results.csv`
- Sažetak odluka za Claude: `CLAUDE.md`
