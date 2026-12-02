Aktivitásfelismerés okostelefon-szenzorokból
Hat hétköznapi aktivitás osztályozása 50 Hz-en mintavételezett gyorsulás- és giroszkópjelekből. Az elsődleges cél új személyek aktivitásának felismerése. Az elsődleges mérőszám a macro-F1. A módszertan és az eredmények a projekt dokumentációjában találhatók.
Adatforrás
Reyes-Ortiz, J., Anguita, D., Oneto, L. és Parra, X. (2015). Smartphone-Based Recognition of Human Activities and Postural Transitions. UCI Machine Learning Repository. A nyers jelekből saját ablakok készülnek. A projekt az eredeti archívumot automatikusan tölti le, az archívum és a nyers felvételek kimaradnak a repóból. Adatlap és DOI · CC BY 4.0
Futtatás Colabban
1. A Colab Upload notebook gombjával töltsd fel a har_colab.ipynb fájlt.
2. A Runtime → Run all menüponttal futtasd végig. Az első adatcella letölti az UCI-archívumot. A notebook CPU-n is működik, és automatikusan használja a GPU-t, ha elérhető.
3. Az utolsó cella elkészíti a har_run.zip fájlt. Ebben külön README és futási dokumentáció mellett megtalálható a modell, az adatellenőrzés, a tanulási görbék, az értékelési táblák, az ábrák és egy példa CSV. A Colab Fájlok paneljén tölthető le.
Futtatás helyben
A referenciafuttatás Python 3.12-t és PyTorch 2.8 CPU-változatot használt.
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python har_project.py
A függőséglista a referencia fő csomagverzióit rögzíti. A Colab beépített környezetében eltérő csomagverzió vagy GPU miatt a pontszámok kis mértékben változhatnak. A letöltési gyorsítótár har_data/, az új futás eredménykönyvtára har_run/. A napló rögzíti a véletlen magokat, eszközt, csomagverziókat, adatforrást és az UCI-archívum SHA-256 lenyomatát. A har_project.py percent formátumú notebookforrás, így a Markdown- és kódcellák abban is követhetők.
Módszer
- Az UCI gyorsulás- és giroszkópsorozataiból 128 × 6-os, egyetlen címkeintervallumon belüli ablakokat építünk. Az átmeneteket kihagyjuk. A normalizálás paramétereit a train adatokból becsüljük.
- 16 résztvevő kerül train, 5 validation és 9 test felosztásba. A tesztalanyok megfelelnek a forrás hivatalos tesztfelosztásának. Az előfeldolgozás ellenőrzi a személyek és a nyers ablakok átfedését.
- A többségi és a statisztikai logisztikus baseline mellett egy 1D CNN és egy kétirányú GRU szerepel. A CNN két tanulási rátáját, az összes neurális konfigurációt három rögzített maggal vizsgáljuk. A validációs macro-F1 rögzíti az epochot és a fő modellt. A független teszten a kijelölt CNN- és GRU-konfigurációt az előre rögzített 42-es maggal hasonlítjuk össze.
- A teszten a tévesztési mátrix mellett személyenként, aktivitáscsoportonként és osztályonként is mérünk. Idő- és szenzormaszkolással vizsgáljuk két ablak döntését. A kész checkpointból a notebook új CSV-ablakot is osztályoz.
Projektfájlok
A har_github_projekt_teljes.zip kibontásakor a README, a projekt dokumentációja és a notebook egyből a legfelső szinten jelenik meg.
Fájl	Tartalom
DOKUMENTACIO.md	A probléma, az adat, a tanítás, a mérések és a következtetések összefoglalója
har_colab.ipynb	Önállóan futtatható notebook magyar magyarázatokkal
har_project.py	Adatelőkészítés, modellek, tanítás, értékelés és demó Python-forrása
requirements.txt	A referenciafuttatás fő Python-függőségei
results/	Referenciaeredmények, ábrák és a kiértékelés magyar összefoglalója
model/	A teljes ZIP-ben lévő betanított modell és a hozzá tartozó minta CSV
har_project.bundle	A teljes ZIP-ben lévő Git-előzmények


Bemutató
1. Mutass be egy nyers 2,56 másodperces ablakot, és mondd el, mit jósol a modell.
2. Magyarázd el, miért személyek szerint osztottuk fel az adatot, és mi szivárogna egy ablakonkénti véletlen felosztásnál.
3. Hasonlítsd össze a CNN és a GRU tanulási görbéit, majd mutasd be a tesztpontszámot a baseline mellett.
4. Mutass be egy tipikus tévesztést és egy maszkolási ábrát. Zárásként futtasd le a CSV-demót, és nevezd meg a telefon elhelyezésének korlátját.
A lokális commitok az elkészült fejlesztési lépéseket rögzítik. Üres saját GitHub-repóhoz csatlakoztatva a commitok megőrizhetők. A további kísérleteket érdemes külön, a tényleges elvégzésük idején rögzíteni.
Referenciaeredmény és Git-előzmények
A CNN teszt macro-F1-e 0,8971, a kétirányú GRU-é 0,8645, a logisztikus baseline-é 0,8995. A kiválasztott CNN teljesítette a 0,85-ös küszöböt. A leggyakoribb hibája az ülés állásnak becslése volt. Részletes mérőszámok, személyenkénti eredmények és értelmezés a referenciaelemzésben találhatók.

A ZIP a projektfájlok mellett har_project.bundle néven a Git-előzményeket is tartalmazza. A bundle-t tartalmazó könyvtárból a következő paranccsal nyitható meg önálló Git-repóként.
git clone -b main har_project.bundle aktivitasfelismeres