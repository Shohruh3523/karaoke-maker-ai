#!/usr/bin/env python3
"""
Karaoke Maker AI — вся программа в одном файле / the whole program in one file.

Кладёшь в папку input песню (mp3/mp4) и её текст «Песня.txt»
(первой строкой можно «# Исполнитель - Название»). Если есть готовый минус —
«Песня.mp3» = минус, «Песня (оригинал).mp4» = оригинал с голосом.
Запуск / run:  python karaoke.py [файлы…]
Язык песен / song language:  KARAOKE_LANG=uz|ru|en|auto  (по умолчанию uz)
Разово в 4K/60:  KARAOKE_QUALITY=4k python karaoke.py

В папке output:
  • «Песня (караоке).mp4»   — клип; минус в нём — с мастерингом
  • «Песня (караоке).wav / .mp3» — минус с мастерингом (если минус делала программа)
  • «Песня (голос).mp3»     — голос отдельно
  • «Песня (сравнение).mp4» — слева караоке, справа оригинал; минус в левом ухе, певец в правом
  • «Песня (текст).txt»     — распознанный текст (если своего текста не было)
  • «Песня (проверить на слух).txt» — места, где привязка слов не уверена

Разделы файла:  1) узбекская латиница  2) текст и тайминги  3) точная привязка слов к голосу
                4) мастеринг минуса  5) отрисовка видео  6) главная программа
"""
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent


# ============================================================================
# 1. УЗБЕКСКАЯ ЛАТИНИЦА
# ============================================================================

VOWELS_CYR = set("аеёиоуўэюяәөұүі")


_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ё": "yo", "ж": "j", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "s", "ч": "ch",
    "ш": "sh", "щ": "sh", "ъ": "ʼ", "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "ў": "oʻ", "қ": "q", "ғ": "gʻ", "ҳ": "h",
    # буквы соседних языков — на случай, если распознавание «уехало» в казахский/киргизский
    "ә": "a", "ө": "oʻ", "ұ": "u", "ү": "u", "і": "i", "ң": "ng", "һ": "h",
}


def cyr_to_lat(text: str) -> str:
    out = []
    for i, ch in enumerate(text):
        low = ch.lower()
        if low == "е":
            prev = text[i - 1].lower() if i > 0 else " "
            lat = "ye" if (not prev.isalpha() or prev in VOWELS_CYR or prev in "ъь") else "e"
        elif low in _MAP:
            lat = _MAP[low]
        else:
            out.append(ch)
            continue
        if ch != low and lat:  # заглавная
            nxt = text[i + 1] if i + 1 < len(text) else ""
            lat = lat.upper() if (nxt.isupper() or not nxt.isalpha()) and len(lat) > 1 and nxt else lat[0].upper() + lat[1:]
        out.append(lat)
    return "".join(out)


_APOS = "'`‘’´ʼʻ"


def fix_apostrophes(text: str) -> str:
    text = re.sub(rf"([oOgG])[{_APOS}]", lambda m: m.group(1) + "ʻ", text)
    text = re.sub(rf"(?<=[^\WoOgG])[{_APOS}](?=\w)", "ʼ", text)
    return text


COMMON_STEMS = [
    "koʻngil", "koʻngl", "koʻz", "koʻr", "koʻp", "koʻcha", "qoʻy", "qoʻl", "qoʻshiq", "soʻz", "soʻng",
    "soʻra", "oʻyla", "oʻyin", "oʻrgat", "oʻzing", "oʻzim", "oʻziga", "oʻzi", "oʻtgan", "oʻtdi",
    "oʻl", "boʻl", "boʻsa", "yoʻq", "yoʻl", "yoʻr", "toʻgʻri", "toʻla", "toʻy", "doʻst", "goʻzal",
    "sogʻin", "sogʻinch", "bagʻr", "bagʻir", "ogʻri", "ogʻir", "yigʻla", "togʻ", "bogʻ", "oʻg'il",
]


_NOAPOS = str.maketrans("", "", "ʻʼ")


def _match_case(src: str, repl: str) -> str:
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def restore_apostrophes(words: list[str]) -> list[str]:
    """Возвращает потерянные ʻ ʼ: по тем же словам в песне и по словарю частых слов."""
    seen: dict[str, str] = {}
    for w in words:
        if "ʻ" in w or "ʼ" in w:
            seen.setdefault(w.lower().translate(_NOAPOS), w.lower())
    stems = sorted(((s.replace("'", "ʻ").translate(_NOAPOS), s.replace("'", "ʻ")) for s in COMMON_STEMS),
                   key=lambda x: -len(x[0]))
    out = []
    for w in words:
        if "ʻ" in w or "ʼ" in w:
            out.append(w)
            continue
        core = re.match(r"^(\W*)(.*?)(\W*)$", w)
        pre, body, post = core.groups()
        low = body.lower()
        fixed = seen.get(low)
        if not fixed:
            for plain, right in stems:
                if low.startswith(plain) and len(plain) >= 3:
                    fixed = right + low[len(plain):]
                    break
        out.append(pre + _match_case(body, fixed) + post if fixed else w)
    return out


def normalize(text: str) -> str:
    if re.search(r"[А-Яа-яЁёЎўҚқҒғҲҳӘәӨөҰұҮүІіҢңҺһ]", text):
        text = cyr_to_lat(text)
    return fix_apostrophes(text)


# ============================================================================
# 2. ТЕКСТ ПЕСНИ И ТАЙМИНГИ (Whisper)
# ============================================================================

WHISPER_MODEL = "large-v3-turbo"  # ~1.6 ГБ, скачивается один раз (для всех языков, кроме узбекского)


UZ_MODEL_DIR = Path(__file__).resolve().parent / "models" / "buzzasr-uzbek-ct2"


UZ_PROMPT = "Qoʻshiq matni. Koʻnglim, qoʻyding, oʻzing, koʻzlaring, sogʻindim, bagʻrim, holim."


MAX_WORD_SEC = 3.0                # слово не тянется дольше (защита от «залипших» таймингов)


@dataclass
class Word:
    text: str
    start: float
    end: float
    conf: float = 1.0  # уверенность привязки (0…1), считается при точной привязке


Line = list[Word]


def transcribe(vocals_wav: Path, language: str | None = None) -> tuple[list[Word], str]:

    from faster_whisper import WhisperModel

    # читаем звук сами через ffmpeg (16 кГц, моно) — встроенное чтение faster-whisper капризничает
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000",
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, np.float32)

    uz = language == "uz"
    model_name = str(UZ_MODEL_DIR) if uz and UZ_MODEL_DIR.exists() else WHISPER_MODEL
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        audio,
        language=language,
        # образец текста подталкивает модель писать узбекской латиницей с апострофами
        initial_prompt=UZ_PROMPT if uz else None,
        word_timestamps=True,
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
    )
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            t = w.word.strip()
            if uz:
                t = normalize(t)
            if not t:
                continue
            s, e = float(w.start), min(float(w.end), float(w.start) + MAX_WORD_SEC)
            # «-da», «-chi» и т.п. — приклеиваем к предыдущему слову
            if t.startswith("-") and words:
                words[-1].text += t
                words[-1].end = e
                continue
            # склейки вида «kechalarSevaman» — режем по заглавной букве
            parts = re.split(r"(?<=[a-zа-яʻʼ,.!?])(?=[A-ZА-Я])", t)
            total = sum(len(p) for p in parts) or 1
            for p in parts:
                d = (e - s) * len(p) / total
                words.append(Word(p, s, s + d))
                s += d
    if uz:
        for w, fixed in zip(words, restore_apostrophes([w.text for w in words])):
            w.text = fixed
    return words, info.language


def split_lines(words: list[Word], max_chars: int = 44, gap: float = 0.7) -> list[Line]:
    """Режет поток слов на строчки: по паузам, знакам препинания, заглавной букве и длине."""
    lines: list[Line] = []
    cur: Line = []
    for w in words:
        if cur:
            cur_len = len(" ".join(x.text for x in cur))
            prev = cur[-1].text
            pause = w.start - cur[-1].end
            # одно протяжно спетое слово не отрываем от строки
            if ((pause > gap and (len(cur) >= 2 or pause > 2.5))
                    or cur_len + 1 + len(w.text) > max_chars
                    or re.search(r"[.!?…]$", prev)
                    or (w.text[:1].isupper() and len(cur) >= 2)
                    or (prev.endswith(",") and cur_len >= 16)):
                lines.append(cur)
                cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def align(text_lines: list[str], words: list[Word]) -> list[Line]:
    """Раскладывает слова твоего текста по таймингам, которые распознал Whisper."""
    tokens = [(li, tok) for li, line in enumerate(text_lines) for tok in line.split()]
    if not tokens:
        return []
    if not words:
        raise RuntimeError("в дорожке голоса не найдено ни одного слова")

    times: list[tuple[float, float] | None] = [None] * len(tokens)
    for i, j in _global_align([t for _, t in tokens], [w.text for w in words]):
        times[i] = (words[j].start, words[j].end)

    # слова без пары — раскладываем между соседями
    i = 0
    while i < len(tokens):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(tokens) and times[j] is None:
            j += 1
        prev_end = times[i - 1][1] if i > 0 else max(0.0, words[0].start - 0.5)
        next_start = times[j][0] if j < len(tokens) else words[-1].end + 0.4 * (j - i)
        need = 0.45 * (j - i)
        if next_start - prev_end > need * 1.5:
            # длинная пауза: прижимаем к той строчке, к которой слова относятся
            same_line_as_prev = i > 0 and tokens[i][0] == tokens[i - 1][0]
            if same_line_as_prev:
                next_start = prev_end + need
            else:
                prev_end = next_start - need
        _spread(tokens, times, i, j, prev_end, next_start)
        i = j

    # следим, чтобы время шло только вперёд
    last = 0.0
    for k, (s, e) in enumerate(times):
        s = max(s, last)
        e = min(max(e, s + 0.05), s + MAX_WORD_SEC)
        times[k] = (s, e)
        last = s

    lines: list[Line] = [[] for _ in text_lines]
    for (li, tok), (s, e) in zip(tokens, times):
        lines[li].append(Word(tok, s, e))

    # внутри строки не бывает пауз в полминуты: «оторвавшиеся» слова подтягиваем к остальным
    for line in lines:
        for k in range(len(line) - 2, -1, -1):
            nxt = line[k + 1]
            if nxt.start - line[k].end > 4.0:
                d = min(line[k].end - line[k].start, 0.6)
                line[k].start, line[k].end = nxt.start - d, nxt.start
    return [l for l in lines if l]


def _norm_words(s: str) -> str:
    s = re.sub(r"[^\w]|[ʻʼ]", "", s.lower())
    return s.replace("h", "x")  # модель путает h и x


def _global_align(a: list[str], b: list[str], gap: float = -0.3, min_sim: float = 0.4):
    """Выравнивание «по порядку» (Нидлман–Вунш): каждый повтор припева встаёт на своё место.
    Возвращает пары (индекс слова текста, индекс распознанного слова)."""
    na, nb = [_norm_words(x) for x in a], [_norm_words(x) for x in b]
    n, m = len(na), len(nb)
    sim_cache: dict[tuple[str, str], float] = {}

    def sim(x, y):
        k = (x, y)
        if k not in sim_cache:
            sim_cache[k] = difflib.SequenceMatcher(None, x, y).ratio() if x and y else 0.0
        return sim_cache[k]

    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    move = [[0] * (m + 1) for _ in range(n + 1)]  # 0 — по диагонали, 1 — пропуск в тексте, 2 — пропуск в распознанном
    for i in range(1, n + 1):
        score[i][0], move[i][0] = i * gap, 1
    for j in range(1, m + 1):
        score[0][j], move[0][j] = j * gap, 2
    for i in range(1, n + 1):
        row, prev = score[i], score[i - 1]
        xi = na[i - 1]
        for j in range(1, m + 1):
            d = prev[j - 1] + 2 * sim(xi, nb[j - 1]) - 1
            u = prev[j] + gap
            l = row[j - 1] + gap
            if d >= u and d >= l:
                row[j], move[i][j] = d, 0
            elif u >= l:
                row[j], move[i][j] = u, 1
            else:
                row[j], move[i][j] = l, 2
    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        mv = move[i][j]
        if mv == 0:
            if sim(na[i - 1], nb[j - 1]) >= min_sim:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif mv == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _spread(tokens, times, i1, i2, t0, t1):
    lens = [len(tokens[k][1]) + 1 for k in range(i1, i2)]
    total = sum(lens) or 1
    t = t0
    for k, n in zip(range(i1, i2), lens):
        d = (t1 - t0) * n / total
        times[k] = (t, t + d)
        t += d


def read_lyrics_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8-sig", errors="ignore")
    # строки, начинающиеся с «#», — служебные (исполнитель и название), это не текст песни
    return [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("#")]


def lines_to_text(lines: list[Line]) -> str:
    return "\n".join(" ".join(w.text for w in l) for l in lines) + "\n"


# ============================================================================
# 3. ТОЧНАЯ ПРИВЯЗКА СЛОВ К ГОЛОСУ (MMS)
# ============================================================================

CHUNK_SEC = 20     # голос обрабатываем кусками, чтобы не съесть всю память


CONTEXT_SEC = 1.5  # «запас» по краям куска, чтобы на стыках не терялась точность




def _norm_fa(word: str) -> str:
    w = word.lower().replace("ʻ", "'").replace("ʼ", "'").replace("‘", "'").replace("’", "'")
    return re.sub(r"[^a-z']", "", w)


def is_latin(lines: list[Line]) -> bool:
    text = "".join(w.text for l in lines for w in l)
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.lower() in "abcdefghijklmnopqrstuvwxyz" for c in letters) / len(letters) > 0.8


def refine(lines: list[Line], vocals_wav: Path) -> list[Line]:
    import torch
    import torchaudio

    try:  # у Python с python.org на Mac нет сертификатов для скачивания по HTTPS
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        import ssl
        ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).eval()
    tokenizer, aligner = bundle.get_tokenizer(), bundle.get_aligner()
    sr = bundle.sample_rate

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(vocals_wav), "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    wav = torch.from_numpy(np.frombuffer(raw, np.float32).copy())
    total_sec = len(wav) / sr

    # emission (вероятности букв на каждые ~20 мс) — кусками с перекрытием
    chunk, ctx = int(CHUNK_SEC * sr), int(CONTEXT_SEC * sr)
    parts = []
    with torch.inference_mode():
        for s in range(0, len(wav), chunk):
            a, b = max(0, s - ctx), min(len(wav), s + chunk + ctx)
            em, _ = model(wav[a:b].unsqueeze(0))
            em = em[0]
            fps = em.shape[0] / ((b - a) / sr)
            lo = int(round((s - a) / sr * fps))
            hi = lo + int(round((min(s + chunk, len(wav)) - s) / sr * fps))
            parts.append(em[lo:hi])
    emission = torch.cat(parts)
    sec_per_frame = total_sec / emission.shape[0]

    flat = [(li, wi, _norm_fa(w.text)) for li, l in enumerate(lines) for wi, w in enumerate(l)]
    flat = [x for x in flat if x[2]]
    spans = aligner(emission, tokenizer([x[2] for x in flat]))

    out = [[Word(w.text, w.start, w.end) for w in l] for l in lines]
    for (li, wi, _), sp in zip(flat, spans):
        s = sp[0].start * sec_per_frame
        e = sp[-1].end * sec_per_frame
        conf = float(sum(t.score for t in sp) / len(sp))  # средняя вероятность букв слова
        out[li][wi] = Word(lines[li][wi].text, s, max(e, s + 0.05), conf)

    # точная привязка уточняет время, но не переносит слово далеко: если слово «уехало»
    # больше чем на 6 с от того места, где его услышало распознавание, оставляем прежнее время
    for li, line in enumerate(out):
        for wi, w in enumerate(line):
            old = lines[li][wi]
            if abs(w.start - old.start) > 6.0 or abs(w.end - old.end) > 6.0:
                line[wi] = Word(old.text, old.start, min(old.end, old.start + 1.5), 0.3)

    # слово не может «оторваться» от своей строки на проигрыш (шум толпы, эхо и т.п.):
    # если внутри строки пауза больше 2 с — подтягиваем слово к следующему
    for line in out:
        # слово, растянутое на проигрыш, — оставляем ему только конец (поётся перед следующим словом)
        for k, w in enumerate(line):
            if w.end - w.start > MAX_WORD_SEC:
                line[k] = Word(w.text, w.end - 0.8, w.end, min(w.conf, 0.3))
        for k in range(len(line) - 2, -1, -1):
            nxt = line[k + 1]
            if nxt.start - line[k].end > 2.0:
                d = min(line[k].end - line[k].start, 0.6)
                line[k] = Word(line[k].text, nxt.start - d, nxt.start, min(line[k].conf, 0.3))
    return out


CONF_OK = 0.5  # слово считаем уверенно привязанным, если модель уверена хотя бы на 50%


def report(lines: list[Line]) -> tuple[float, list[str]]:
    """Доля уверенно привязанных слов и список сомнительных мест (для проверки на слух)."""
    words = [w for l in lines for w in l]
    ok = sum(w.conf >= CONF_OK for w in words) / max(len(words), 1)
    doubts = [f"{int(w.start // 60)}:{w.start % 60:05.2f}  «{w.text}» — уверенность {w.conf * 100:.0f}%"
              for w in words if w.conf < CONF_OK]
    return ok, doubts


# ============================================================================
# 4. МАСТЕРИНГ МИНУСА
# ============================================================================

VOICE_EQ = "equalizer=f=900:t=o:w=1.3:g=3,equalizer=f=2500:t=o:w=1.5:g=4,equalizer=f=6000:t=o:w=1.0:g=2"


AIR = "highshelf=f=10000:g=1"


COMP = "acompressor=threshold=0.18:ratio=1.5:attack=20:release=250:knee=6"


LIMIT = "alimiter=limit=0.85:attack=5:release=50:level=false"


LOUDER_THAN_ORIGINAL = -1.0  # минус на 1 LU тише оригинала


def lufs(path: Path) -> float:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    vals = re.findall(r"^\s+I:\s+(-?[\d.]+) LUFS", out, re.M)
    return float(vals[-1])


def _ff(src: Path, dst: Path, af: str):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af", af, "-c:a", "pcm_f32le", str(dst)],
                   check=True)


def _voice_activity(vocals: np.ndarray, sr: int) -> np.ndarray:
    """0…1 — насколько громко в этот момент звучал голос (плавно, без щелчков)."""
    mono = vocals.mean(1) if vocals.ndim > 1 else vocals
    hop = sr // 100
    n = len(mono) // hop
    rms = np.sqrt(np.mean(mono[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    loud = np.percentile(db[db > -80], 90) if np.any(db > -80) else -20
    act = np.clip((db - (loud - 24)) / 12, 0, 1)
    # быстрая атака (30 мс), медленный спад (400 мс)
    out = np.empty_like(act)
    a_up, a_dn = np.exp(-1 / 3), np.exp(-1 / 40)
    y = 0.0
    for i, x in enumerate(act):
        c = a_up if x > y else a_dn
        y = c * y + (1 - c) * x
        out[i] = y
    return np.repeat(out, hop)


def master(inst_wav: Path, vocals_wav: Path, original: Path, out_wav: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        boosted = tmp / "boosted.wav"
        _ff(inst_wav, boosted, VOICE_EQ)

        inst, sr = sf.read(str(inst_wav), dtype="float32", always_2d=True)
        boo, _ = sf.read(str(boosted), dtype="float32", always_2d=True)
        voc, _ = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
        n = min(len(inst), len(boo))
        act = _voice_activity(voc, sr)
        act = np.pad(act, (0, max(0, n - len(act))))[:n, None]
        mixed = tmp / "dyn_eq.wav"
        sf.write(str(mixed), inst[:n] * (1 - act) + boo[:n] * act, sr, subtype="FLOAT")

        shaped = tmp / "shaped.wav"
        _ff(mixed, shaped, f"{AIR},{COMP}")

        target = lufs(original) + LOUDER_THAN_ORIGINAL
        gain = target - lufs(shaped)
        for _ in range(3):  # лимитер чуть съедает громкость — подстраиваемся
            _ff(shaped, out_wav, f"volume={gain:.2f}dB,{LIMIT}")
            got = lufs(out_wav)
            if abs(got - target) < 0.3:
                break
            gain += target - got
    return {"target": target, "result": got}


# ============================================================================
# 5. ОТРИСОВКА ВИДЕО
# ============================================================================

QUALITY_4K = os.environ.get("KARAOKE_QUALITY", "").lower() == "4k"


W, H, FPS = (3840, 2160, 60) if QUALITY_4K else (1920, 1080, 25)


K = W / 1920                  # все размеры оформления заданы для 1920×1080 и масштабируются


VIDEO_BITRATE = "45M"         # YouTube для 4K/60 советует 35–68 Мбит/с


def px(n: float) -> int:
    return max(1, int(round(n * K)))


PINK = (236, 50, 140)


WHITE = (255, 255, 255)


OUTLINE = (15, 15, 25)


FONTS = Path("/System/Library/Fonts/Supplemental")   # шрифты macOS; на Linux/Windows задайте KARAOKE_FONT


FONT_TEXT = os.environ.get("KARAOKE_FONT") or str(FONTS / "Arial Bold.ttf")


FONT_TITLE = os.environ.get("KARAOKE_FONT_TITLE") or os.environ.get("KARAOKE_FONT") or str(FONTS / "Arial Black.ttf")


BAND_Y0, BAND_Y1 = int(H * 0.66), int(H * 0.88)


SHOW_BAND = False     # тёмная полоса под текстом (True — показать)


SLOT_Y = [BAND_Y0 + int((BAND_Y1 - BAND_Y0) * 0.30), BAND_Y0 + int((BAND_Y1 - BAND_Y0) * 0.72)]


TEXT_SIZE = px(72)


FADE = 0.25           # плавное появление/исчезание строки, сек


LEAD = 3.0            # за сколько секунд до пения показывать строку


COUNTDOWN_GAP = 5.0   # отсчёт 3-2-1, если перед строкой пауза дольше этого


INTRO_MAX = 5.0


END_FADE = 1.5


KARAOKE_COLORS = [(240, 60, 150), (255, 140, 40), (255, 215, 40), (90, 210, 90),
                  (40, 190, 230), (90, 110, 255), (190, 80, 230)]


def _font(path, size):
    return ImageFont.truetype(path, size)


def _premult(img: Image.Image) -> np.ndarray:
    """RGBA с предумноженной альфой, хранится в uint8 (в 4K float съел бы гигабайты памяти)."""
    a = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    return (a * 255 + 0.5).astype(np.uint8)


def _blend(frame: np.ndarray, rgba: np.ndarray, x: int, y: int, opacity: float = 1.0):
    """Накладывает premultiplied RGBA на кадр uint8 (на месте)."""
    if opacity <= 0:
        return
    h, w = rgba.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    src = rgba[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32) / 255.0
    reg = frame[y0:y1, x0:x1].astype(np.float32) / 255.0
    a = src[..., 3:4] * opacity
    reg = reg * (1 - a) + src[..., :3] * opacity
    frame[y0:y1, x0:x1] = (reg * 255 + 0.5).astype(np.uint8)


def _cover(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    s = max(W / img.width, H / img.height)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    l, t = (img.width - W) // 2, (img.height - H) // 2
    return img.crop((l, t, l + W, t + H))


def _vignette() -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    return np.clip(1.05 - 0.35 * d ** 2, 0.55, 1.0)[..., None]


def _default_bg() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W * 0.6) / W) ** 2 + ((yy - H * 0.35) / H) ** 2)
    k = np.clip(1 - d * 1.4, 0, 1)[..., None]
    c0, c1 = np.array([12, 16, 28]), np.array([70, 90, 120])
    return Image.fromarray((c0 + (c1 - c0) * k).astype(np.uint8))


def _dress_bg(arr: np.ndarray, vign: np.ndarray) -> np.ndarray:
    """Затемнение + виньетка + полупрозрачная полоса под текст."""
    out = arr.astype(np.float32) * 0.72 * vign
    if SHOW_BAND:
        out[BAND_Y0:BAND_Y1] *= 0.42
        out[BAND_Y0:BAND_Y0 + 2] = out[BAND_Y0:BAND_Y0 + 2] * 0.5 + 40
    return np.clip(out, 0, 255).astype(np.uint8)


def _render_line(line: Line):
    """Две версии строки (белая и розовая) + координаты каждого слова."""
    tokens = [w.text.upper() for w in line]
    text = " ".join(tokens)
    size = TEXT_SIZE
    font = _font(FONT_TEXT, size)
    while font.getlength(text) > W - px(200) and size > px(30):
        size -= px(4)
        font = _font(FONT_TEXT, size)
    stroke = max(px(3), size // 18)
    pad = stroke + px(12)
    w = int(font.getlength(text)) + 2 * pad
    h = int(size * 1.45) + 2 * pad

    shadow = Image.new("RGBA", (w, h))
    ImageDraw.Draw(shadow).text((pad + px(4), pad + px(5)), text, font=font, fill=(0, 0, 0, 180),
                                stroke_width=stroke, stroke_fill=(0, 0, 0, 180))
    shadow = shadow.filter(ImageFilter.GaussianBlur(px(5)))

    versions = []
    for color in (WHITE, PINK):
        img = shadow.copy()
        ImageDraw.Draw(img).text((pad, pad), text, font=font, fill=color,
                                 stroke_width=stroke, stroke_fill=OUTLINE)
        versions.append(_premult(img))

    spans, pos = [], 0
    for tok in tokens:
        x0 = pad + font.getlength(text[:pos])
        spans.append((x0, x0 + font.getlength(tok)))
        pos += len(tok) + 1
    return versions[0], versions[1], spans


def _wipe_x(line: Line, spans, t: float) -> float:
    if t <= line[0].start:
        return 0
    x = 0
    for w, (x0, x1) in zip(line, spans):
        if t < w.start:
            break
        if t >= w.end:
            x = x1
        else:
            return x0 + (x1 - x0) * (t - w.start) / max(w.end - w.start, 0.01)
    return x if t < line[-1].end else spans[-1][1] + px(20)


INTRO_LOGO = Path(__file__).resolve().parent / "материалы видео" / "intro_logo.png"  # свой логотип вместо надписи KARAOKE (необязательно)


def _intro_logo_layer() -> Image.Image:
    """Логотип для заставки: обрезаем прозрачные края и ставим по центру, где была надпись KARAOKE."""
    lg = Image.open(INTRO_LOGO).convert("RGBA")
    bbox = lg.getbbox()
    if bbox:
        lg = lg.crop(bbox)
    s = min(px(1500) / lg.width, px(330) / lg.height)
    lg = lg.resize((round(lg.width * s), round(lg.height * s)), Image.LANCZOS)
    layer = Image.new("RGBA", (W, H))
    layer.alpha_composite(lg, ((W - lg.width) // 2, int(H * 0.42) - lg.height // 2 - px(20)))
    return layer


def _intro_image(artist: str, title: str) -> np.ndarray:
    img = Image.new("RGB", (W, H), (0, 0, 0))
    if INTRO_LOGO.exists():
        letters = _intro_logo_layer()
        glow = letters.filter(ImageFilter.GaussianBlur(px(28)))
        img = Image.alpha_composite(img.convert("RGBA"), glow)
        img = Image.alpha_composite(img, letters)
        return _intro_titles(img, artist, title)
    word = "KARAOKE"
    font = _font(FONT_TITLE, px(230))
    total = font.getlength(word) + px(14) * (len(word) - 1)
    x = (W - total) / 2
    y = H * 0.42 - px(150)

    letters = Image.new("RGBA", (W, H))
    for i, ch in enumerate(word):
        c = np.array(KARAOKE_COLORS[i % len(KARAOKE_COLORS)], dtype=np.float32)
        mask = Image.new("L", (W, H))
        ImageDraw.Draw(mask).text((x, y), ch, font=font, fill=255)
        ys = np.linspace(0, 1, H)[:, None]
        rel = np.clip((ys - y / H) / (px(260) / H), 0, 1)
        top = np.minimum(c * 1.3 + 30, 255)
        bot = c * 0.65
        grad = top + (bot - top) * rel[..., None]
        # «светодиодные» точки, как на табло
        yy, xx = np.mgrid[0:H, 0:W]
        dots = (((yy % px(12)) < px(9)) & ((xx % px(12)) < px(9))).astype(np.float32)[..., None]
        grad = grad * (0.6 + 0.4 * dots)
        layer = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8)).convert("RGBA")
        layer.putalpha(mask)
        letters = Image.alpha_composite(letters, layer)
        x += font.getlength(ch) + px(14)

    glow = letters.filter(ImageFilter.GaussianBlur(px(28)))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    img = Image.alpha_composite(img, glow)
    img = Image.alpha_composite(img, letters)

    return _intro_titles(img, artist, title)


def _intro_titles(img, artist: str, title: str) -> np.ndarray:
    d = ImageDraw.Draw(img)
    if artist:
        f = _font(FONT_TITLE, px(76))
        s = artist.upper().replace("ʻ", "‘").replace("ʼ", "’")  # в Arial Black нет узбекских ʻ ʼ
        while f.getlength(s) > W - px(200) and f.size > px(30):
            f = _font(FONT_TITLE, f.size - px(4))
        d.text(((W - f.getlength(s)) / 2, H * 0.62), s, font=f, fill=(225, 225, 230))
    if title:
        f = _font(FONT_TEXT, px(54))
        s = f"-  {title.upper()}  -"
        while f.getlength(s) > W - px(200) and f.size > px(24):
            f = _font(FONT_TEXT, f.size - px(4))
        d.text(((W - f.getlength(s)) / 2, H * 0.62 + (px(110) if artist else 0)), s, font=f, fill=PINK)
    return np.asarray(img.convert("RGB"))


LOGO_SIZE = px(170)      # диаметр круглого логотипа


LOGO_POS = (px(45), px(40))  # левый верхний угол


LOGO_TURN_SEC = 8.0      # один оборот за столько секунд


def _spinning_logo(path: Path) -> list[np.ndarray]:
    """Круглый логотип: обрезаем по кругу, добавляем тень и заранее готовим кадры вращения."""
    big = LOGO_SIZE * 3
    img = Image.open(path).convert("RGBA")
    side = min(img.size)
    img = img.crop(((img.width - side) // 2, (img.height - side) // 2,
                    (img.width + side) // 2, (img.height + side) // 2)).resize((big, big), Image.LANCZOS)
    mask = Image.new("L", (big, big))
    ImageDraw.Draw(mask).ellipse((px(2), px(2), big - px(3), big - px(3)), fill=255)
    img.putalpha(mask)
    pad = px(24)
    n = int(LOGO_TURN_SEC * FPS)
    frames = []
    for k in range(n):
        rot = img.rotate(-360 * k / n, resample=Image.BICUBIC).resize((LOGO_SIZE, LOGO_SIZE), Image.LANCZOS)
        canvas = Image.new("RGBA", (LOGO_SIZE + 2 * pad, LOGO_SIZE + 2 * pad))
        sh = Image.new("RGBA", canvas.size)
        ImageDraw.Draw(sh).ellipse((pad + px(4), pad + px(6), pad + LOGO_SIZE + px(4), pad + LOGO_SIZE + px(6)),
                                   fill=(0, 0, 0, 150))
        canvas = Image.alpha_composite(canvas, sh.filter(ImageFilter.GaussianBlur(px(8))))
        canvas.alpha_composite(rot, (pad, pad))
        frames.append(_premult(canvas))
    return frames


def _schedule(lines: list[Line], intro_end: float):
    """Когда каждая строка появляется/исчезает и где нужен отсчёт."""
    n = len(lines)
    show, hide, countdown = [0.0] * n, [0.0] * n, []
    for i, l in enumerate(lines):
        start = l[0].start
        prev_end = lines[i - 1][-1].end if i > 0 else intro_end
        if i >= 2 and start - lines[i - 2][-1].end < 6:
            show[i] = lines[i - 2][-1].end + 0.15
        else:
            show[i] = start - LEAD
        if i == 1 and start - lines[0][0].start < 8:
            show[i] = show[0]
        if i >= 1 and start - prev_end > COUNTDOWN_GAP and show[i] > show[i - 1]:
            show[i] = start - LEAD
        if i == 0 or start - prev_end > COUNTDOWN_GAP:
            countdown.append(start)
        show[i] = max(show[i], intro_end, 0)
    for i, l in enumerate(lines):
        nxt = show[i + 2] if i + 2 < n else 1e9
        hide[i] = min(l[-1].end + 1.2, nxt)
        if i + 1 < n and lines[i + 1][0].start - l[-1].end > COUNTDOWN_GAP:
            hide[i] = min(hide[i], l[-1].end + 1.2)
    return show, hide, countdown


def render(out_mp4: Path, audio: Path, duration: float, lines: list[Line],
           artist: str, title: str, bg_image: Path | None = None,
           bg_video: Path | None = None, logo: Path | None = None, progress=print):
    vign = _vignette()

    reader = None
    static_bg = None
    if bg_video:
        reader = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(bg_video), "-an",
             "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS}",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE)
    else:
        if bg_image:
            src_img = Image.open(bg_image)
            if src_img.mode in ("RGBA", "LA", "P"):
                # прозрачная картинка (логотип) — кладём на тёмный фон
                base = _default_bg().convert("RGBA")
                over = src_img.convert("RGBA")
                s_ = min(W / over.width, H / over.height)
                over = over.resize((round(over.width * s_), round(over.height * s_)), Image.LANCZOS)
                # чуть выше центра, чтобы не заходить на полосу с текстом
                base.alpha_composite(over, ((W - over.width) // 2, (H - over.height) // 2 - int(H * 0.13)))
                img = base.convert("RGB")
            else:
                img = _cover(src_img)
        else:
            img = _default_bg()
        static_bg = _dress_bg(np.asarray(img), vign)

    logo_frames = None
    if logo and logo.exists():
        logo_frames = _spinning_logo(logo)

    first = lines[0][0].start if lines else duration
    intro_end = max(2.0, min(INTRO_MAX, first - 1.0))
    intro = _intro_image(artist, title)

    rendered = [_render_line(l) for l in lines]
    show, hide, countdowns = _schedule(lines, intro_end)
    digit_font = _font(FONT_TITLE, px(130))
    digits = {}
    for d in "321":
        im = Image.new("RGBA", (px(200), px(200)))
        ImageDraw.Draw(im).text((px(100), px(100)), d, font=digit_font, fill=PINK, anchor="mm",
                                stroke_width=px(5), stroke_fill=OUTLINE)
        digits[d] = _premult(im)

    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", str(audio),
         *(  # 4K/60 кодируем на видеокарте Mac (VideoToolbox) — на процессоре было бы очень долго
             ["-c:v", "h264_videotoolbox", "-b:v", VIDEO_BITRATE, "-maxrate", "60M", "-bufsize", "90M",
              "-profile:v", "high"] if QUALITY_4K else
             ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]),
         "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "320k", "-shortest", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE)

    total = int(duration * FPS)
    last_vid = None
    step = max(total // 20, 1)
    try:
        for f in range(total):
            t = f / FPS
            if reader:
                buf = reader.stdout.read(W * H * 3)
                if len(buf) == W * H * 3:
                    last_vid = _dress_bg(np.frombuffer(buf, np.uint8).reshape(H, W, 3), vign)
                frame = last_vid.copy() if last_vid is not None else np.zeros((H, W, 3), np.uint8)
            else:
                frame = static_bg.copy()

            if t >= intro_end - 0.8:
                for i, (white, pink, spans) in enumerate(rendered):
                    if not (show[i] <= t < hide[i]):
                        continue
                    op = min(1.0, (t - show[i]) / FADE, (hide[i] - t) / FADE)
                    x = (W - white.shape[1]) // 2
                    y = SLOT_Y[i % 2] - white.shape[0] // 2
                    wx = int(_wipe_x(lines[i], spans, t))
                    wx = max(0, min(wx, white.shape[1]))
                    if wx:
                        _blend(frame, pink[:, :wx], x, y, op)
                    if wx < white.shape[1]:
                        _blend(frame, white[:, wx:], x + wx, y, op)
                for c in countdowns:
                    if c - 3 <= t < c:
                        k = min(3, max(1, math.ceil(c - t)))  # 3, 2, 1
                        phase = (c - t) % 1
                        _blend(frame, digits[str(k)], W // 2 - px(100), BAND_Y0 - px(210), min(1, phase * 3))
                if logo_frames is not None:
                    lf = logo_frames[f % len(logo_frames)]
                    _blend(frame, lf, LOGO_POS[0], LOGO_POS[1], 1.0)

            if t < intro_end:
                k_in = min(1.0, t / 0.8)
                k_out = min(1.0, max(0.0, (intro_end - t) / 0.8))
                it = intro.astype(np.float32) * k_in
                frame = (it * k_out + frame.astype(np.float32) * (1 - k_out)).astype(np.uint8)

            if t > duration - END_FADE:
                frame = (frame.astype(np.float32) * max(0.0, (duration - t) / END_FADE)).astype(np.uint8)

            enc.stdin.write(frame.tobytes())
            if f % step == 0:
                progress(f"   видео: {100 * f // total}%")
    finally:
        enc.stdin.close()
        enc.wait()
        if reader:
            reader.kill()
    if enc.returncode != 0:
        raise RuntimeError("ffmpeg не смог собрать видео")


# ============================================================================
# 6. ГЛАВНАЯ ПРОГРАММА
# ============================================================================



MEDIA = ROOT / "материалы видео"   # логотипы и фон
INPUT = ROOT / "input"


OUTPUT = ROOT / "output"


# Результаты раскладываются по папкам, по порядку
CLIPS = OUTPUT / "1 клипы"
MINUS = OUTPUT / "2 минусы"
VOICE = OUTPUT / "3 голос"
COMPARE = OUTPUT / "4 сравнения"
TEXTS = OUTPUT / "5 тексты"
DONE = OUTPUT / "6 исходники"   # обработанные песни и оригиналы


CACHE = ROOT / ".cache"   # уже разделённые дорожки, чтобы повторный запуск был быстрым


LOGO = MEDIA / "logo.png"              # круглый логотип — крутится в левом верхнем углу


BACKGROUND = MEDIA / "background.png"  # общий фон для всех клипов (если у песни нет своего фото)


AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".wma", ".opus", ".aiff", ".m4r"}


VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


IMAGE_EXT = [".jpg", ".jpeg", ".png", ".webp"]


MODEL = "htdemucs"     # лучшая по качеству/скорости модель Demucs




# язык песен: "uz" — узбекский (латиницей), "ru", "en"… или "auto" — определит сам
LANGUAGE = os.environ.get("KARAOKE_LANG", "uz").lower()
if LANGUAGE == "auto":
    LANGUAGE = None


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def to_mp3(src: Path, dst: Path):
    run(["ffmpeg", "-y", "-i", str(src), "-codec:a", "libmp3lame", "-b:a", "320k", str(dst)])


SEPARATOR = ROOT / "sepvenv" / "bin" / "audio-separator"


SEPARATOR_PRESET = "instrumental_full"  # связка Roformer-моделей, максимально сохраняет инструменты


SEPARATOR_MODELS = ROOT / "models" / "separator"


def separate(src: Path) -> tuple[Path, Path]:
    """Делит трек на вокал и всё остальное. Возвращает (минус.wav, вокал.wav)."""
    method = SEPARATOR_PRESET if SEPARATOR.exists() else f"demucs-{MODEL}"
    cache = CACHE / src.stem
    inst, voc, tag = cache / "no_vocals.wav", cache / "vocals.wav", cache / "method.txt"
    if inst.exists() and voc.exists() and tag.exists() and tag.read_text().strip() == method:
        print("   голос уже отделён раньше — беру готовое")
        return inst, voc

    print(f"   отделяю голос от музыки ({method}, ~10–15 мин)…")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wav_in = tmp / "input.wav"
        run(["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le", str(wav_in)])

        if SEPARATOR.exists():
            subprocess.run([str(SEPARATOR), str(wav_in), "--ensemble_preset", SEPARATOR_PRESET,
                            "--model_file_dir", str(SEPARATOR_MODELS), "--output_dir", str(tmp),
                            "--output_format", "WAV"], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            out_inst = next(tmp.glob("*(Instrumental)*preset*.wav"))
            out_voc = next(tmp.glob("*(Vocals)*preset*.wav"))
        else:
            from demucs import separate as dsep
            # Видеокарта Mac (MPS) не поддерживает операции этой модели, поэтому считаем на процессоре
            dsep.main(["--two-stems", "vocals", "-n", MODEL, "-d", "cpu", "--float32",
                       "-o", str(tmp), str(wav_in)])
            out_inst = tmp / MODEL / "input" / "no_vocals.wav"
            out_voc = tmp / MODEL / "input" / "vocals.wav"

        cache.mkdir(parents=True, exist_ok=True)
        match_level(wav_in, out_inst, out_voc, inst, voc)
        tag.write_text(method)
    return inst, voc


def match_level(mix_wav: Path, inst_in: Path, voc_in: Path, inst_out: Path, voc_out: Path):
    """Разделители меняют громкость. Возвращаем её как в оригинале:
    подбираем множитель так, чтобы минус + голос совпали с исходной песней."""

    mix, sr = sf.read(str(mix_wav), dtype="float32", always_2d=True)
    i, _ = sf.read(str(inst_in), dtype="float32", always_2d=True)
    v, _ = sf.read(str(voc_in), dtype="float32", always_2d=True)
    n = min(len(mix), len(i), len(v))
    both = i[:n] + v[:n]
    g = float(np.sum(mix[:n] * both) / max(float(np.sum(both * both)), 1e-12))
    sf.write(str(inst_out), i * g, sr, subtype="FLOAT")
    sf.write(str(voc_out), v * g, sr, subtype="FLOAT")


def artist_title(stem: str) -> tuple[str, str]:
    s = re.sub(r"[\(\[][^\)\]]*(official|video|audio|lyric|клип|karaoke|караоке|hd|4k)[^\)\]]*[\)\]]",
               "", stem, flags=re.I)
    s = re.sub(r"\s+", " ", s.replace("_", " ")).strip(" -")
    if " - " in s:
        a, t = s.split(" - ", 1)
        return a.strip(), t.strip()
    return "", s


def song_name(src: Path) -> tuple[str, str]:
    """Исполнитель и название: из первой строки «# Исполнитель - Название» в .txt, иначе из имени файла."""
    txt = find_side_file(src, [".txt"])
    if txt:
        for line in txt.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            if line.strip():
                if line.strip().startswith("#"):
                    return artist_title(line.strip().lstrip("#").strip())
                break
    return artist_title(src.stem)


def find_side_file(src: Path, exts) -> Path | None:
    # текст ищем ещё и в «5 тексты» (туда он переезжает после обработки), фото/оригинал — в «6 исходники»
    for folder in dict.fromkeys([src.parent, INPUT, TEXTS, DONE]):
        for ext in exts:
            for cand in (folder / (src.stem + ext), folder / (src.stem + ext.upper())):
                if cand.exists():
                    return cand
    return None


def embedded_cover(src: Path, dst: Path) -> Path | None:
    try:
        run(["ffmpeg", "-y", "-i", str(src), "-an", "-frames:v", "1", str(dst)])
        return dst if dst.exists() and dst.stat().st_size > 0 else None
    except subprocess.CalledProcessError:
        return None


def audio_duration(wav: Path) -> float:
    return sf.info(str(wav)).duration


def get_lyrics(src: Path, vocals: Path, vocals_mp3: Path):

    cache = CACHE / src.stem / f"words_{LANGUAGE or 'auto'}.json"
    if cache.exists():
        print("   текст уже распознан раньше — беру готовое")
        data = json.loads(cache.read_text(encoding="utf-8"))
        words = [Word(*w) for w in data["words"]]
        lang = data["lang"]
    else:
        print("   распознаю текст по голосу (первый раз скачается модель ~1.6 ГБ)…")
        words, lang = transcribe(vocals, LANGUAGE)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"lang": lang, "words": [[w.text, w.start, w.end] for w in words]},
                                    ensure_ascii=False), encoding="utf-8")
    words = drop_silent_words(words, vocals)
    txt = find_side_file(src, [".txt"])
    if txt:
        print(f"   беру твой текст из {txt.name}")
        text_lines = read_lyrics_file(txt)
    else:
        lines = split_lines(words)
        text_lines = None

    if text_lines:
        if LANGUAGE == "uz":
            text_lines = [normalize(l) for l in text_lines]
        lines = align(text_lines, words)

    lines = refine_timing(src, lines, vocals)

    if not txt:
        out_txt = TEXTS / f"{src.stem} (распознано).txt"
        out_txt.write_text(lines_to_text(lines), encoding="utf-8")
        print(f"   ✅ {out_txt.name}  (язык: {lang}, строк: {len(lines)})")
    return lines, txt


def drop_silent_words(words, vocals: Path, quiet_db: float = 40.0):
    """Убирает «слова», которые распознавание придумало в тишине (проигрыш, концовка)."""
    v, sr = sf.read(str(vocals), dtype="float32", always_2d=True)
    v = v.mean(1)
    loud = 20 * np.log10(np.percentile(np.abs(v), 99.5) + 1e-9)
    kept = []
    for w in words:
        a, b = int(w.start * sr), max(int(w.end * sr), int(w.start * sr) + sr // 20)
        seg = v[a:b]
        if len(seg) and 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) > loud - quiet_db:
            kept.append(w)
    if len(kept) < len(words):
        print(f"   убрал {len(words) - len(kept)} «слов», услышанных в тишине")
    return kept


def refine_timing(src: Path, lines, vocals: Path):
    """Точная привязка каждого слова к голосу (модель MMS) + отчёт об уверенности."""
    if not lines or not is_latin(lines):
        return lines
    print("   точно привязываю слова к голосу…")
    try:
        lines = refine(lines, vocals)
    except Exception as e:
        print(f"   ⚠️ точная привязка не удалась ({str(e)[:120]}) — оставляю примерную")
        return lines
    ok, doubts = report(lines)
    check = TEXTS / f"{src.stem} (проверить на слух).txt"
    print(f"   совпадение с голосом: уверенно {ok * 100:.0f}% слов")
    if doubts:
        check.write_text("Места, где программа не до конца уверена, что слово совпало с голосом.\n"
                         "Послушай их в клипе. Если что-то не так — поправь текст в .txt и запусти ещё раз.\n\n"
                         + "\n".join(doubts) + "\n", encoding="utf-8")
        print(f"   📝 сомнительных мест: {len(doubts)} — список в «{check.name}»")
    elif check.exists():
        check.unlink()
    return lines


ORIGINAL_TAG = " (оригинал)"   # «Песня (оригинал).mp4» рядом с готовым минусом «Песня.mp3»


def find_original(src: Path) -> Path | None:
    for folder in dict.fromkeys([src.parent, INPUT, DONE]):
        for p in folder.glob(f"{glob_escape(src.stem)}{ORIGINAL_TAG}.*"):
            if p.suffix.lower() in AUDIO_EXT | VIDEO_EXT:
                return p
    return None


def glob_escape(s: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", s)


def to_wav(src: Path, dst: Path):
    run(["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le", str(dst)])


def find_offset(ref_wav: Path, other_wav: Path) -> tuple[float, float]:
    """Насколько other сдвинут относительно ref (сек, >0 — other начинается позже) и качество совпадения 0…1."""
    sr2 = 4000
    def load(p):
        x, sr = sf.read(str(p), dtype="float32", always_2d=True)
        x = x.mean(1)[:: sr // sr2]
        return (x - x.mean()) / (x.std() + 1e-9)
    a, b = load(ref_wav), load(other_wav)
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    k = int(np.argmax(c))
    lag = k if k < n // 2 else k - n
    quality = float(c[k] / np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return lag / sr2, quality


def shift_audio(src_wav: Path, dst_wav: Path, offset: float, length_like: Path):
    """Сдвигает дорожку на offset секунд (>0 — позже) и подгоняет длину под length_like."""
    x, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
    n = sf.info(str(length_like)).frames
    k = int(round(offset * sr))
    out = np.zeros((n, x.shape[1]), np.float32)
    if k >= 0:
        m = min(n - k, len(x))
        if m > 0:
            out[k:k + m] = x[:m]
    else:
        m = min(n, len(x) + k)
        if m > 0:
            out[:m] = x[-k:-k + m]
    sf.write(str(dst_wav), out, sr, subtype="FLOAT")


def make_comparison(kar_mp4: Path, original: Path, offset: float, out: Path):
    """Двойное видео: слева караоке, справа оригинал; минус — в левом ухе, певец — в правом."""
    has_video = original.suffix.lower() in VIDEO_EXT
    # оригинал сдвигаем так, чтобы он шёл синхронно с караоке:
    # позже — задержкой в фильтрах (сдвиг при открытии файла ffmpeg тут игнорирует), раньше — обрезкой начала
    o_in = ["-ss", f"{-offset:.3f}", "-i", str(original)] if offset < 0 else ["-i", str(original)]
    d = max(offset, 0.0)
    vdelay = f"tpad=start_duration={d:.3f}:start_mode=add:color=black," if d > 0 else ""
    adelay = f"adelay={int(d * 1000)}:all=1," if d > 0 else ""
    right = (f"[1:v]{vdelay}scale=960:540:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2,setsar=1[r]"
             if has_video else
             f"[1:a]{adelay}showwaves=s=960x540:mode=cline:colors=0xec328c,format=yuv420p[r]")
    fc = ("[0:v]scale=960:540,setsar=1[l];" + right + ";[l][r]hstack=inputs=2[v];"
          f"[0:a]pan=mono|c0=0.5*c0+0.5*c1[al];[1:a]{adelay}pan=mono|c0=0.5*c0+0.5*c1[ar];"
          "[al][ar]join=inputs=2:channel_layout=stereo:map=0.0-FL|1.0-FR[a]")
    run(["ffmpeg", "-y", "-i", str(kar_mp4), *o_in, "-filter_complex", fc, "-map", "[v]", "-map", "[a]",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-c:a", "aac", "-b:a", "256k",
         "-t", f"{audio_duration_any(kar_mp4):.2f}", str(out)])


def audio_duration_any(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def process(src: Path) -> list[Path]:
    """Делает всё для одного файла. Возвращает доп. файлы (фото, текст, оригинал), которые тоже обработаны."""

    name = src.stem
    print(f"\n🎤 {src.name}")
    original = find_original(src)
    ready_minus = original is not None
    offset = 0.0

    if ready_minus:
        # РЕЖИМ «ГОТОВЫЙ МИНУС»: src — уже минус, голос берём из оригинала
        print(f"   готовый минус + оригинал «{original.name}»")
        cache = CACHE / name
        cache.mkdir(parents=True, exist_ok=True)
        instrumental = cache / "ready_minus.wav"
        to_wav(src, instrumental)
        orig_inst, orig_voc = separate(original)
        offset, q = find_offset(orig_inst, instrumental)
        print(f"   сдвиг оригинала относительно минуса: {offset:+.2f} с (совпадение {q * 100:.0f}%)")
        if q < 0.3:
            print("   ⚠️ минус и оригинал плохо совпадают (другая версия?) — тайминги текста могут ехать")
        shutil.copy(src, MINUS / f"{name} (минус){src.suffix.lower()}")  # твой минус — тоже в «2 минусы», без изменений
        vocals = cache / "vocals_on_minus.wav"
        shift_audio(orig_voc, vocals, offset, instrumental)
        video_audio = instrumental
    else:
        instrumental, vocals = separate(src)
        # минус только с мастерингом: ярче в куплетах, плотнее, громкость почти как в оригинале
        kar_wav = MINUS / f"{name} (минус).wav"
        try:
            master(instrumental, vocals, src, kar_wav)
        except Exception as e:
            print(f"   ⚠️ мастеринг не удался ({str(e)[:120]}) — сохраняю минус без мастеринга")
            shutil.copy(instrumental, kar_wav)
        to_mp3(kar_wav, MINUS / f"{name} (минус).mp3")
        video_audio = kar_wav
        print(f"   ✅ {kar_wav.name} + .mp3 (с мастерингом)")

    voc_mp3 = VOICE / f"{name} (голос).mp3"
    to_mp3(vocals, voc_mp3)
    print(f"   ✅ {voc_mp3.name}")

    lines, txt = get_lyrics(src, vocals, voc_mp3)

    is_video = src.suffix.lower() in VIDEO_EXT
    photo = find_side_file(src, IMAGE_EXT)
    with tempfile.TemporaryDirectory() as tmp:
        bg_image = photo or (BACKGROUND if BACKGROUND.exists() else None)
        if not bg_image and not is_video:
            bg_image = embedded_cover(src, Path(tmp) / "cover.png")
        artist, title = song_name(src)
        if LANGUAGE == "uz":
            artist, title = normalize(artist), normalize(title)
        kar_mp4 = CLIPS / f"{name} (караоке).mp4"
        print("   рисую караоке-клип…")
        render(kar_mp4, video_audio, audio_duration(instrumental), lines,
                     artist, title,
                     bg_image=bg_image,
                     bg_video=src if (is_video and not bg_image) else None,
                     logo=LOGO)
        print(f"   ✅ {kar_mp4.name}")

    # двойное видео для сравнения: слева караоке, справа оригинал (в наушниках: минус слева, певец справа)
    cmp_mp4 = COMPARE / f"{name} (сравнение).mp4"
    try:
        make_comparison(kar_mp4, original or src, offset, cmp_mp4)
        print(f"   ✅ {cmp_mp4.name}")
    except Exception as e:
        print(f"   ⚠️ видео сравнения не получилось ({str(e)[:120]})")
    return [p for p in (photo, txt, original) if p]


def main():
    if shutil.which("ffmpeg") is None:
        sys.exit("Не найден ffmpeg. Установи: brew install ffmpeg")

    for d in (INPUT, MEDIA, CLIPS, MINUS, VOICE, COMPARE, TEXTS, DONE):
        d.mkdir(parents=True, exist_ok=True)

    from_input_folder = len(sys.argv) == 1
    if from_input_folder:
        files = sorted(p for p in INPUT.iterdir()
                       if p.is_file() and p.suffix.lower() in AUDIO_EXT | VIDEO_EXT
                       and not p.stem.endswith(ORIGINAL_TAG))  # оригиналы — не отдельные песни
    else:
        files = [Path(a).expanduser() for a in sys.argv[1:]]

    if not files:
        print(f"В папке {INPUT} нет песен.\n"
              f"Положи туда mp3 / wav / m4a / mp4 и запусти ещё раз.")
        return

    print(f"Файлов: {len(files)}. Песня 3–4 минуты делается примерно 4–6 минут.")
    ok = 0
    for f in files:
        if not f.is_file():
            print(f"\n❌ Файл не найден: {f}\n   Проверь путь (проще всего перетащить файл в окно терминала мышкой).")
            continue
        try:
            extras = process(f)
            ok += 1
            if from_input_folder:
                # текст — в «5 тексты», песня/оригинал/фото — в «6 исходники»
                for p in [f, *extras]:
                    if p.parent == INPUT:
                        dest = TEXTS if p.suffix.lower() == ".txt" else DONE
                        shutil.move(str(p), dest / p.name)
        except subprocess.CalledProcessError as e:
            print(f"   ❌ ffmpeg не смог обработать файл:\n{e.stderr.decode(errors='ignore')[-500:]}")
        except Exception as e:
            print(f"   ❌ Ошибка: {e}")

    print(f"\nГотово: {ok} из {len(files)}. Результаты в папке output.")


if __name__ == "__main__":
    main()
