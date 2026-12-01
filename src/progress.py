"""Прогресс скачивания OSM в консоли.

osmnx качает молча, а Overpass может думать минутами. Внутри `with osm_progress("Дороги"):`
каждый HTTP-запрос osmnx показывает: этап, номер запроса из скольких, ожидание очереди Overpass,
ожидание ответа сервера, скачанные МБ, скорость и прошедшее время.

Процента нет: Overpass не сообщает размер ответа заранее (chunked), поэтому видно только,
сколько уже пришло и как быстро.
В терминале — живая строка (tqdm), в файле/логе — строка раз в 10 секунд.
"""
from __future__ import annotations

import contextlib
import sys
import threading
import time

import requests

_state = {"label": "", "part": 0, "parts": None, "retry": 0, "last_status": None}
_RETRY_CODES = {429, 502, 504}


def _fmt_bytes(n: float) -> str:
    return f"{n / 1e6:.1f} МБ" if n >= 1e5 else f"{n / 1e3:.0f} КБ"


def _fmt_time(s: float) -> str:
    s = int(s)
    return f"{s // 60}:{s % 60:02d}"


class _Line:
    """Одна строка прогресса: живая в терминале, периодическая в логе."""

    def __init__(self, desc: str):
        self.desc = desc
        self.t0 = time.time()
        self.bytes = 0
        self.t_first = None            # момент первого байта: до него сервер «думает»
        self.phase = "сервер готовит ответ"
        self.tty = sys.stderr.isatty()
        self._stop = threading.Event()
        self._last_print = 0.0
        self._thr = threading.Thread(target=self._tick, daemon=True)
        self._thr.start()

    def text(self) -> str:
        now = time.time()
        el = now - self.t0
        if self.t_first is None:
            return f"  ↓ {self.desc}: {self.phase} · сервер думает {_fmt_time(el)}"
        think = self.t_first - self.t0
        tr = max(now - self.t_first, 1e-3)
        return (f"  ↓ {self.desc}: {self.phase} · {_fmt_bytes(self.bytes)}, передача {_fmt_bytes(self.bytes / tr)}/с"
                f" · сервер думал {_fmt_time(think)}, всего {_fmt_time(el)}")

    def _emit(self, final: bool = False):
        if self.tty:
            sys.stderr.write("\r\033[K" + self.text() + ("\n" if final else ""))
            sys.stderr.flush()
        elif final or time.time() - self._last_print >= 10:
            sys.stderr.write(self.text() + "\n")
            sys.stderr.flush()
            self._last_print = time.time()

    def _tick(self):
        while not self._stop.wait(0.5):
            self._emit()

    def close(self, phase: str):
        self.phase = phase
        self._stop.set()
        self._thr.join()
        self._emit(final=True)


def _osm() -> dict:
    from .graph import _OSM_SETTINGS

    return _OSM_SETTINGS


def _rotate_server() -> str:
    """Следующий сервер Overpass из config.yaml (по кругу). Возвращает его хост."""
    from osmnx import settings

    urls = _osm().get("overpass_urls") or [settings.overpass_url]
    cur = settings.overpass_url
    i = urls.index(cur) if cur in urls else -1
    settings.overpass_url = urls[(i + 1) % len(urls)]
    return settings.overpass_url.split("/")[2]


def _desc(kind: str) -> str:
    part = ""
    if _state["parts"]:
        part = f" (запрос {_state['part']}/{_state['parts']})"
    elif _state["part"] > 1:
        part = f" (запрос {_state['part']})"
    if _state["retry"]:
        part += f", повтор {_state['retry']}"
    return f"{_state['label']} · {kind}{part}"


def _streaming(orig, kind):
    """Обёртка над requests.get/post: тот же ответ, но тело читается кусками с прогрессом."""

    def wrapper(url, *args, **kwargs):
        if url.rstrip("/").endswith("/status"):          # служебный запрос очереди Overpass
            return orig(url, *args, **kwargs)
        if _state["last_status"] in _RETRY_CODES:
            _state["retry"] += 1
        else:
            _state["part"] += 1
            _state["retry"] = 0
        host = url.split("/")[2]
        line = _Line(_desc(kind) + f" · {host}")
        kwargs["stream"] = True
        if kind == "Overpass":
            kwargs["timeout"] = (20, float(_osm().get("request_timeout_s", 180)))
        try:
            resp = orig(url, *args, **kwargs)
            line.phase = "качаем"
            chunks = []
            for chunk in resp.iter_content(chunk_size=64 * 1024):
                if line.t_first is None:
                    line.t_first = time.time()
                chunks.append(chunk)
                line.bytes += len(chunk)
            resp._content = b"".join(chunks)
            resp._content_consumed = True
        except requests.RequestException as e:
            if kind != "Overpass":
                line.close("ошибка сети")
                raise
            # таймаут/обрыв: превращаем в 504, чтобы osmnx пошёл на повтор (уже на другом сервере)
            resp = requests.Response()
            resp.status_code, resp.reason, resp._content, resp.url = 504, type(e).__name__, b"", url
        _state["last_status"] = resp.status_code
        if resp.ok:
            line.close("готово")
        elif resp.status_code in _RETRY_CODES and kind == "Overpass":
            nxt = _rotate_server()
            why = f"HTTP {resp.status_code}" + (f" {resp.reason}" if resp.reason else "")
            line.close(f"сервер не справился ({why}) → через {_osm().get('retry_pause_s', 5)} с пробую {nxt}")
        else:
            line.close(f"ошибка HTTP {resp.status_code}")
        return resp

    return wrapper


@contextlib.contextmanager
def osm_progress(label: str):
    """Показывает прогресс всех запросов osmnx внутри блока."""
    from osmnx import _nominatim, _overpass

    _state.update(label=label, part=0, parts=None, retry=0, last_status=None)
    saved = {
        "ov_post": _overpass.requests.post,
        "nom_get": _nominatim.requests.get,
        "pause": _overpass._get_overpass_pause,
        "split": _overpass._make_overpass_polygon_coord_strs,
    }

    def pause(*a, **k):
        p = saved["pause"](*a, **k)
        if p:
            sys.stderr.write(f"  … {label}: очередь Overpass занята, ждём {p:.0f} с\n")
            sys.stderr.flush()
        return p

    def split(*a, **k):
        res = saved["split"](*a, **k)
        _state["parts"] = len(res)
        return res

    # подменяем только внутри модулей osmnx, глобальный requests не трогаем
    ov_mod = _ModuleProxy(requests, post=_streaming(saved["ov_post"], "Overpass"))
    nom_mod = _ModuleProxy(requests, get=_streaming(saved["nom_get"], "Nominatim"))
    _overpass.requests, _nominatim.requests = ov_mod, nom_mod
    _overpass._get_overpass_pause = pause
    _overpass._make_overpass_polygon_coord_strs = split
    # osmnx после 429/502/504 спит 55 с; мы уже сменили сервер, поэтому ждём меньше
    short = float(_osm().get("retry_pause_s", 5))
    _overpass.time = _ModuleProxy(time, sleep=lambda sec: time.sleep(min(sec, short) if sec >= 50 else sec))
    t0 = time.time()
    try:
        yield
    finally:
        _overpass.requests, _nominatim.requests = requests, requests
        _overpass.time = time
        _overpass._get_overpass_pause = saved["pause"]
        _overpass._make_overpass_polygon_coord_strs = saved["split"]
        if _state["part"] == 0:
            sys.stderr.write(f"  ✓ {label}: из кэша data/cache\n")
        else:
            sys.stderr.write(f"  ✓ {label}: {_state['part']} запрос(ов) за {_fmt_time(time.time() - t0)}\n")
        sys.stderr.flush()


class _ModuleProxy:
    """Модуль (requests, time), у которого подменены отдельные функции."""

    def __init__(self, module, **override):
        self._m = module
        self.__dict__.update(override)

    def __getattr__(self, name):
        return getattr(self._m, name)


def download_file(url: str, dest, label: str, chunk: int = 1 << 20):
    """Скачивание файла с настоящим прогрессом: МБ из МБ, %, скорость, сколько осталось.
    Пишет во временный .part и переименовывает только после полной загрузки."""
    from pathlib import Path

    dest = Path(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    tty = sys.stderr.isatty()
    last = 0.0
    with requests.get(url, stream=True, timeout=(20, 120)) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        with open(part, "wb") as f:
            for block in r.iter_content(chunk_size=chunk):
                f.write(block)
                got += len(block)
                now = time.time()
                if tty or now - last >= 5 or (total and got >= total):
                    last = now
                    el = max(now - t0, 1e-3)
                    speed = got / el
                    if total:
                        eta = (total - got) / speed if speed > 0 else 0
                        msg = (f"  ↓ {label}: {got / 1e6:.1f} из {total / 1e6:.1f} МБ ({100 * got / total:.0f} %) · "
                               f"{speed / 1e6:.1f} МБ/с · осталось {_fmt_time(eta)}")
                    else:
                        msg = f"  ↓ {label}: {got / 1e6:.1f} МБ · {speed / 1e6:.1f} МБ/с · {_fmt_time(el)}"
                    sys.stderr.write(("\r\033[K" + msg) if tty else msg + "\n")
                    sys.stderr.flush()
    if tty:
        sys.stderr.write("\n")
    if total and got != total:
        part.unlink(missing_ok=True)
        raise IOError(f"{label}: скачано {got} из {total} байт — обрыв, запустите ещё раз")
    part.replace(dest)
    sys.stderr.write(f"  ✓ {label}: {got / 1e6:.1f} МБ за {_fmt_time(time.time() - t0)}\n")
    sys.stderr.flush()
    return dest
