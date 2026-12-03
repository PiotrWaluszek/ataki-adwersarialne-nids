# Ataki adwersarialne na sieciowy IDS (CIC-IDS2017)

Projekt z przedmiotu Metody Sztucznej Inteligencji w Cyberbezpieczeństwie, Scenariusz 2. Zespół nr 2, grupa CY4.

W repozytorium są notatniki z wynikami, kod, liczby i wykresy, na których opiera się sprawozdanie. Samo sprawozdanie oddajemy osobno.

## O projekcie

Sprawdzamy, czy niewielka, celowa zmiana cech przepływu wystarczy, żeby detektor ataków uznał atak za zwykły ruch, i czy trening adwersarialny przed tym chroni. Detektory to las losowy i sieć MLP, uczone na dwóch atakach ze zbioru CIC-IDS2017: FTP-Patator (wtorek) i DoS Hulk (środa). Poniedziałek, w którym nie ma żadnych ataków, służy do sprawdzenia, ile fałszywych alarmów modele dają na nowym dniu.

## Notatniki

Najlepiej zacząć od folderu `notebooks/`. Notatniki są zapisane razem z wynikami, więc GitHub pokazuje je bez uruchamiania. Każdy kończy się wnioskami z tabelą najważniejszych liczb.

| Notatnik | Co robi | Eksperymenty z konspektu | Rozdział sprawozdania |
|---|---|---|---|
| `01_dane` | czyszczenie danych, analiza ruchu TCP, wybór 60 cech, podział 70/15/15, normalizacja, przygotowanie poniedziałku | – | 3 |
| `02_modele` | drzewo jako punkt odniesienia, las losowy, MLP, selekcja cech (20 z 60), test końcowy na 5 ziarnach | E1, E2 | 4 |
| `03_atak` | FGSM i PGD na MLP w trzech wariantach (bez ograniczeń, z maską, spójny), atak transferowy na las, wpływ selekcji cech na atak, realizm próbek | E2, E3, E4, E8 | 5 |
| `04_obrona` | trening adwersarialny MLP, las uczony na danych uzupełnionych o zaburzone próbki, koszt i odporność obrony, silny atak, próbki z drugiej sieci | E5, E6 | 6 |
| `05_poniedzialek` | test na ruchu bez ataków: fałszywe alarmy, alarmy na godzinę, porty, zgodność modeli, wpływ obrony, co zostało oznaczone | E7 | 7 |
| `06_wydajnosc` | rozmiar modeli, czas uczenia, przepustowość, opóźnienie jednej decyzji, czas wygenerowania ataku | E9 | 8 |

Notatniki 03–06 mają osobną sekcję z kryteriami sukcesu z konspektu. W sprawozdaniu wszystkie kryteria są zebrane w jednej tabeli w rozdziale 9.

## Co gdzie jest

- `notebooks/`: sześć notatników opisanych wyżej.
- `results/`: wszystkie liczby w plikach CSV i JSON. Nazwa zaczyna się od numeru notatnika, który ją zapisał. Na przykład `03_atak_ziarna.csv` to wyniki ataku dla każdego ziarna osobno, a `03_atak_podsumowanie.csv` ich podsumowanie (ε₅₀, ASR).
- `figures/`: wykresy w PDF i PNG, nazwane tak samo. W sprawozdaniu są te same pliki PDF.
- `src/nids_adv/`: kod wspólny dla notatników.
  - `data.py`: wczytywanie plików CSV,
  - `preprocess.py`: czyszczenie, podział i skalowanie (logarytm, potem Min-Max),
  - `models.py`: sieć MLP i wagi klas,
  - `metrics.py`: miary, wybór progu decyzyjnego, przedział Wilsona,
  - `attacks.py`: FGSM, PGD, losowe zaburzenie, reguły spójności przepływu (`RULES`) i naprawa próbek w wariancie spójnym (`ConsistentRepair`),
  - `defense.py`: trening adwersarialny,
  - `plots.py`: wygląd wykresów, `config.py`: wczytywanie ustawień.
- `config.yaml`: ustawienia projektu (pliki z danymi, podział, usuwane kolumny, maska atakującego, ziarna i wartości ε) oraz liczby z konspektu, z którymi notatnik 01 porównuje swoje wyniki.
- `tests/`: testy czyszczenia danych, skalowania i ataków.
- `fonts/`: czcionka Latin Modern, którą `plots.py` rysuje wykresy, żeby miały ten sam krój co sprawozdanie, razem z polskimi znakami. Bez niej notatniki też działają, ale wykresy wychodzą domyślną czcionką matplotlib.

Folderów `data/` i `models/` nie ma w repozytorium. Dane trzeba pobrać (niżej), a modele zapisują notatniki 02 i 04:

- `rf_seed0–4` i `mlp_seed0–4`: las i sieć przed obroną, po jednym modelu na ziarno,
- `mlp_adv_seed0–4`: sieć po treningu adwersarialnym,
- `rf_adv_seed0–4`: las po obronie w wersji z konspektu (zaburzone próbki z maską), `rf_adv2_seed0–4`: w wersji „maska + spójne”,
- `mlp_b`: druga sieć (warstwy 256 i 128, tanh), niezależne źródło próbek do oceny obrony,
- `mlp_60`: sieć na wszystkich 60 cechach, do porównania odporności z selekcją cech i bez niej.

## Uruchomienie

Do przeczytania notatników nie trzeba niczego uruchamiać. Żeby policzyć wszystko od nowa:

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

Dane to trzy pliki CSV z wersji zbioru na Kaggle (`chethuhn/network-intrusion-dataset`), które trzeba umieścić w `data/raw/`. Sumy SHA-256:

```
852c4beb34eda186f32561fa79df7a0747e92e1a6535b01270820dd9ffe17f34  Monday-WorkingHours.pcap_ISCX.csv
52b8692ae8c7d2ed04671fe2b98335693c0a92c7ab157d8c8b534d6523080851  Tuesday-WorkingHours.pcap_ISCX.csv
893c27dc968bf7a8adef1689f90be55ca4a4dc3088fb63d6ff247ac56856df2a  Wednesday-workingHours.pcap_ISCX.csv
```

Notatniki uruchamia się po kolei (01, 02, ...) z folderu `notebooks/`, bo każdy czyta z dysku wyniki poprzednich. Na Apple M5 Pro całość trwa około 30 minut: 01 ok. 1 min, 02 ok. 7 min, 03 ok. 1 min, 04 ok. 18 min, 05 i 06 po ok. 1 min. Na Macu najlepiej uruchamiać je przez `caffeinate -i`, bo uśpienie komputera wydłuża obliczenia, a w notatniku 06 zawyża zmierzone czasy:

```bash
cd notebooks
caffeinate -i ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_dane.ipynb
```

## Środowisko i powtarzalność

Python 3.13, macOS, Apple M5 Pro (15 rdzeni CPU), obliczenia wyłącznie na CPU. Wersje bibliotek są w `requirements.txt`.

Na tym samym komputerze ponowne uruchomienie daje te same wyniki: te same decyzje, liczby pomyłek i wybory. Progi lasu losowego mogą się różnić najwyżej o około 10⁻¹³, bo drzewa liczą się równolegle. Na innym procesorze las wychodzi tak samo, ale TensorFlow zaokrągla obliczenia trochę inaczej, więc wagi sieci MLP minimalnie się różnią, a z nimi może się zmienić wybór w siatce MLP i progi. U nas dało to różnicę około 0,0015 MCC na zbiorze testowym, bez zmiany wniosków. Czasy w notatniku 06 zależą od komputera i stanu procesora, dlatego wnioski z nich opieramy na rzędach wielkości.
