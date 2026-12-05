<<<<<<< HEAD
# RE:HEAR baseline

Fundament do wczytywania klipów i anotacji REHEAR, wysyłania WAV do API ASR,
cache'owania odpowiedzi, ponawiania przejściowych błędów oraz liczenia bazowego
WER.

## Instalacja

Uruchamiaj polecenia z katalogu głównego projektu:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

W razie potrzeby zaktualizuj adresy tuneli w `.env`. Zmienne środowiskowe mają
pierwszeństwo nad ustawieniami pliku `.env`.

## Dane i konfiguracja

Rozpakuj `REHEAR.zip` tak, aby `data/ground_truth.json`, `data/inputs.json`,
`data/audio/` i `data/rttm/` znajdowały się pod `REHEAR_DATA_DIR`. Loader
obsługuje także płaski układ plików WAV.

Konfiguracja:

- `REHEAR_ASR_URL` — endpoint transkrypcji.
- `REHEAR_LLM_BASE_URL` — bazowy adres API LLM dla kolejnych etapów.
- `REHEAR_LLM_MODEL` — model LLM (domyślnie `gpt-oss-local`).
- `REHEAR_LLM_API_KEY` — opcjonalny klucz API.
- `REHEAR_LLM_TIMEOUT` — timeout LLM w sekundach (domyślnie `60`).
- `REHEAR_HF_TOKEN` — token Hugging Face do pobrania lokalnego modelu diarizacji.
- `REHEAR_DATA_DIR` — katalog danych (domyślnie `data`).
- `REHEAR_CACHE_DIR` — katalog cache (domyślnie `cache`).
- `REHEAR_OUT_DIR` — katalog wyników (domyślnie `outputs`).

## Testy

```powershell
python -m pytest -q
```

Testy używają lokalnych WAV i atrap odpowiedzi HTTP — nie wywołują API.

## Baseline ASR

```powershell
python -m rehear.run_asr
python -m rehear.run_asr --clips hear_p_001 --no-cache
python -m rehear.run_asr --clips hear_p_001 hear_p_002 --language en --audio-mode enhanced
```

Polecenie domyślnie przetwarza wszystkie klipy. Każdy WAV jest lokalnie
sprawdzany przed wysłaniem: musi być PCM 16-bit, 8–48 kHz, maksymalnie 120 s
i 16 MiB. Ponawiane są błędy sieciowe oraz odpowiedzi HTTP 429, 502, 503 i 504;
błędy pozostałe nie są ponawiane. Cache uwzględnia SHA-256 pliku, język i tryb
audio.

Surowe odpowiedzi są zapisywane w `cache/asr/`, parsowane wyniki w
`outputs/asr/<id>.json`, a zbiorcze podsumowanie WER w
`outputs/baseline_asr.json`. WER porównuje słowa wszystkich mówców w kolejności
czasowej, więc nakładające się wypowiedzi mogą obniżać wiarygodność tej
jednotorowej miary; wiersze raportu zawierają też liczbę mówców i czas overlapu.

### Wnioski z obecnego baseline'u

W ostatnim przebiegu średni WER wyniósł 0,275. Klip `hear_p_002` miał 30,08 s
overlapu i WER 0,684, podczas gdy `hear_p_003` nie miał overlapu i osiągnął WER
0,107. To mały zbiór, więc nie dowodzi związku przyczynowego, ale pokazuje, że
pojedyncza transkrypcja nie wystarcza do niezawodnej obsługi mowy nakładającej
się. Obecne segmenty ASR nie zawierają identyfikatorów mówców.

## Pytania o nagranie

Po wykonaniu ASR można zadać pytanie o treść klipu:

```powershell
python -m rehear.run_qa --clip hear_p_001 --question "What did they say about the search?"
```

Odpowiedź jest oparta na segmentach transkrypcji, zawiera cytowane identyfikatory
i czasy do odsłuchu oraz trafia do `outputs/qa/`. LLM ma obowiązek odmówić
odpowiedzi bez wystarczającego dowodu. Bez skonfigurowanej diarizacji
transkrypcja nie zawiera etykiet mówców, więc system nie przypisuje wypowiedzi
do konkretnej osoby.
Przy nakładającej się mowie brakujące słowa mogą uniemożliwić odpowiedź; cytat
wskazuje czas z ASR, nie gwarantuje poprawności rozpoznanego tekstu.

## Lokalna diarizacja mówców

Interfejs może wykrywać przedziały wypowiedzi i przypisywać im anonimowe etykiety
(„Mówca 1”, „Mówca 2”). Nie rozpoznaje prawdziwych osób ani nie separuje ścieżek
audio; przy nakładającej się mowie jeden segment ASR może mieć kilka etykiet.
Pytania o mówcę korzystają z tych etykiet, gdy są dostępne, a bez diarizacji
system odmawia przypisania wypowiedzi.

Model `pyannote/speaker-diarization-community-1` działa lokalnie. Aby go użyć:

1. Zaloguj się na Hugging Face, zaakceptuj warunki dostępu do modelu
   `pyannote/speaker-diarization-community-1` oraz utwórz token z prawem odczytu.
2. Wpisz token jako `REHEAR_HF_TOKEN=hf_...` w lokalnym pliku `.env`. Nie
   wklejaj tokenu do kodu ani nie udostępniaj go.
3. Zainstaluj zależności zgodnie z sekcją Instalacja i uruchom interfejs.
   Przy pierwszym uruchomieniu model zostanie pobrany; na CPU analiza może być
   wolna.

Diarizacja uruchamia się automatycznie po transkrypcji nowych nagrań oraz dla
istniejących klipów z transkrypcją. Przedziały i etykiety trafiają do
`outputs/diarization/`, a etykiety segmentów ASR do `outputs/asr/`. Jeżeli token
nie jest skonfigurowany, interfejs pokaże instrukcję konfiguracji, a pozostałe
funkcje transkrypcji i Q&A nadal będą dostępne. Wagi modelu pobierane są z
Hugging Face; samo audio jest przekazywane lokalnemu pipeline'owi diarizacji.
Niezależnie od tego ASR nadal wysyła audio do usługi skonfigurowanej w
`REHEAR_ASR_URL`.

Po diarizacji działa dodatkowo lokalny `faster-whisper` (`small.en`, CPU/int8),
który tworzy znaczniki czasu pojedynczych angielskich słów i przypisuje im
wykryte etykiety mówców. Wynik jest zapisywany w `outputs/word_asr/` i widoczny
w interfejsie w sekcji słów. Model pobiera się przy pierwszym użyciu; transkrypcja
ta jest niezależna od tekstu ASR używanego przez Q&A. Word-level nie gwarantuje
odzyskania słów zamaskowanych przez nakładającą się mowę ani wykrycia nowego
mówcy, którego nie znalazła diarizacja.

## Prosty interfejs

Po wykonaniu ASR uruchom lokalny interfejs:

```powershell
python -m rehear.web_ui
```

Otworzy się przeglądarka z listą klipów, odtwarzaczem i polem pytania. Wgraj
własne nagranie, przeciągając plik WAV na wyznaczoną strefę (albo wybierając go
z komputera). Plik zostanie zapisany w `data/audio/`, dodany do listy i
transkrybowany w tle; po zakończeniu można zadawać pytania. Można też skopiować
WAV bezpośrednio do `data/audio/` — strona wykryje go automatycznie.
Obsługiwany jest WAV PCM 16-bit, 8–48 kHz, maksymalnie 120 s i 16 MiB. Plik
jest wysyłany do endpointu ustawionego w `REHEAR_ASR_URL`.
Nowe nagrania są transkrybowane z automatycznym wykrywaniem języka. Obsługiwany
jest angielski; inny lub nierozpoznany język zostanie oznaczony, a pytania do
takiego nagrania będą zablokowane.

Transkrypcje są zapisywane w `outputs/asr/`. Błędy, na przykład nieobsługiwany
format pliku lub problem z usługą ASR, pojawią się na stronie. Kliknięcie cytatu
w odpowiedzi odtwarza wskazany fragment audio. Serwer jest dostępny wyłącznie
lokalnie pod `http://127.0.0.1:8765`; zatrzymasz go przez `Ctrl+C`.
=======
# hackaton
>>>>>>> 223937b49bbf6fbd8237266c03ca76e8d46c7a20
