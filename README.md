# 🎤 Karaoke Maker AI — turn any song into a karaoke video with one command

**[English](#english) · [Русский](#русский)**

Give it a song (mp3 / mp4) and its lyrics (.txt) and get a **ready karaoke video**:
the vocals are removed by AI, every word is synced to the singer's voice (~20 ms),
and the lyrics fill with color exactly in time — like in a real karaoke bar.
Runs **locally**, no cloud and no API keys. Made on a Mac, works with Uzbek, Russian, English and ~100 other languages.

![Lyrics fill word by word](docs/demo-wipe.gif)

---

## English

### What you get for each song
| File | What it is |
|---|---|
| `output/1 клипы/Song (караоке).mp4` | karaoke video, 1080p/25 (or 4K/60) |
| `output/2 минусы/Song (минус).wav/.mp3` | instrumental (backing track), mastered |
| `output/3 голос/Song (голос).mp3` | isolated vocals |
| `output/4 сравнения/Song (сравнение).mp4` | side-by-side check: karaoke left, original right |
| `output/5 тексты/…` | lyrics, recognized text and a "check by ear" list of uncertain spots |

### Features
- **AI vocal removal** — Roformer ensemble ([audio-separator](https://github.com/nomadkaraoke/python-audio-separator)) if installed, otherwise [Demucs](https://github.com/facebookresearch/demucs) `htdemucs`.
- **Mastered backing track** — brighter and denser, loudness matched to the original (−1 LU), peaks ≤ −1 dB.
- **Word-level sync** — Whisper ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)) finds the words, then forced alignment with Meta **MMS** (torchaudio) pins every word to the voice.
- **Your lyrics win** — if you give a .txt, only its words are shown; recognition is used just for timing.
- **No lyrics? No problem** — the song is transcribed automatically and saved for you to check.
- **Already have a backing track?** Name it `Song.mp3`, put the original as `Song (оригинал).mp4` — the track is used untouched and the lyrics are shifted to match it.
- **Karaoke look** — intro title, 3-2-1 countdown before verses, two lines on screen, smooth pink wipe, fade-out at the end. Optional own logo, spinning corner logo and background.
- **Uzbek done right** — Latin script with correct `oʻ`, `gʻ` and `ʼ`, Cyrillic → Latin conversion.
- **Fast re-runs** — separated stems and timings are cached; fixing a typo in lyrics rebuilds in a couple of minutes.

### Demo

| Intro | Lyrics |
|---|---|
| ![intro](docs/demo-intro.jpg) | ![lyrics](docs/demo-frame.jpg) |

### Install (macOS)

```bash
brew install ffmpeg python@3.12
git clone https://github.com/Shohruh3523/karaoke-maker-ai.git
cd karaoke-maker-ai
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
```

Optional — better vocal removal (Roformer models), in its own environment:

```bash
python3.12 -m venv sepvenv
sepvenv/bin/pip install "audio-separator[cpu]"
```

Optional — a dedicated Uzbek speech model: put a CTranslate2-converted Whisper model into `models/buzzasr-uzbek-ct2/`.
Without it, `large-v3-turbo` is used (downloaded automatically on first run, ~1.6 GB).

Linux / Windows: works too; set a font with `KARAOKE_FONT=/path/to/Font-Bold.ttf` (the default is macOS Arial).

### Run

1. Put the song and its lyrics into `input/`:
   - `Artist - Title.mp3` (or .mp4 / .wav / .m4a)
   - `Artist - Title.txt` — one sung line per line. The first line may be `# Artist - Title` for the intro.
2. Run:

```bash
venv/bin/python karaoke.py                       # all songs in input/
KARAOKE_LANG=en venv/bin/python karaoke.py       # language: uz (default), ru, en, … or auto
KARAOKE_QUALITY=4k venv/bin/python karaoke.py    # 4K / 60 fps
```

A 3–4 minute song takes about 5 minutes after the first run (the first run downloads the models).
Processed files move from `input/` to `output/6 исходники/`.

**Your own design (optional):** create a folder `материалы видео/` next to the script with
`intro_logo.png` (intro logo instead of the word KARAOKE), `logo.png` (round spinning logo) and `background.png`.
A photo named like the song (`Song.jpg`) becomes that song's background.

### License
MIT — see `LICENSE`. Use only songs you have the rights to publish.

---

## Русский

### 🎤 Караоке-клип из любой песни одной командой

Даёте песню (mp3 / mp4) и текст (.txt) — получаете **готовый караоке-клип**:
нейросеть убирает голос, каждое слово привязывается к голосу певца (~20 мс),
и текст заливается цветом точно в такт, как в настоящем караоке.
Всё работает **на своём компьютере**, без облака и API-ключей. Узбекский, русский, английский и ещё ~100 языков.

### Что получается для каждой песни
| Файл | Что это |
|---|---|
| `output/1 клипы/Песня (караоке).mp4` | караоке-клип, 1080p/25 (или 4K/60) |
| `output/2 минусы/Песня (минус).wav/.mp3` | минус с мастерингом |
| `output/3 голос/Песня (голос).mp3` | голос отдельно |
| `output/4 сравнения/Песня (сравнение).mp4` | проверка: слева караоке, справа оригинал |
| `output/5 тексты/…` | тексты, распознанный текст и список мест «проверить на слух» |

### Возможности
- **Минус нейросетью** — связка Roformer-моделей ([audio-separator](https://github.com/nomadkaraoke/python-audio-separator)), если установлена, иначе [Demucs](https://github.com/facebookresearch/demucs) `htdemucs`.
- **Мастеринг минуса** — ярче и плотнее, громкость под оригинал (−1 LU), пики не выше −1 дБ.
- **Синхрон по словам** — Whisper ([faster-whisper](https://github.com/SYSTRAN/faster-whisper)) находит слова, затем точная привязка моделью Meta **MMS** (torchaudio).
- **Ваш текст главнее** — если есть .txt, на экране только его слова; распознавание нужно лишь для времени.
- **Нет текста** — песня распознаётся сама, текст сохраняется для проверки.
- **Есть готовый минус** — назовите его `Песня.mp3`, оригинал — `Песня (оригинал).mp4`: минус не меняется, текст сдвигается под него.
- **Оформление как в караоке** — заставка, отсчёт 3-2-1 перед куплетом, две строки на экране, плавная розовая заливка, затухание в конце. По желанию — свой логотип, крутящийся логотип в углу и фон.
- **Узбекский правильно** — латиница с `oʻ`, `gʻ` и `ʼ`, перевод с кириллицы.
- **Быстрая пересборка** — разделённые дорожки и тайминги кешируются; исправили опечатку — пара минут.

### Установка (macOS)

```bash
brew install ffmpeg python@3.12
git clone https://github.com/Shohruh3523/karaoke-maker-ai.git
cd karaoke-maker-ai
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
```

По желанию — более качественный минус (модели Roformer), в отдельном окружении:

```bash
python3.12 -m venv sepvenv
sepvenv/bin/pip install "audio-separator[cpu]"
```

По желанию — отдельная модель для узбекской речи: положите Whisper-модель в формате CTranslate2 в `models/buzzasr-uzbek-ct2/`.
Без неё используется `large-v3-turbo` (скачается сама при первом запуске, ~1,6 ГБ).

Linux / Windows: тоже работает, укажите шрифт: `KARAOKE_FONT=/путь/к/Font-Bold.ttf` (по умолчанию Arial из macOS).

### Запуск

1. Положите в `input/` песню и текст:
   - `Исполнитель - Название.mp3` (или .mp4 / .wav / .m4a)
   - `Исполнитель - Название.txt` — одна строчка песни = одна строка. Первой строкой можно `# Исполнитель - Название` — для заставки.
2. Запустите:

```bash
venv/bin/python karaoke.py                       # все песни из input/
KARAOKE_LANG=ru venv/bin/python karaoke.py       # язык: uz (по умолчанию), ru, en… или auto
KARAOKE_QUALITY=4k venv/bin/python karaoke.py    # 4K / 60 кадров
```

Песня на 3–4 минуты делается примерно за 5 минут (первый запуск дольше — скачиваются модели).
Обработанные файлы переезжают из `input/` в `output/6 исходники/`.

**Своё оформление (необязательно):** создайте рядом со скриптом папку `материалы видео/` с файлами
`intro_logo.png` (логотип в заставке вместо слова KARAOKE), `logo.png` (круглый крутящийся логотип) и `background.png` (фон).
Фото с именем песни (`Песня.jpg`) станет фоном этой песни.

### Лицензия
MIT — см. `LICENSE`. Публикуйте только песни, на которые у вас есть права.
