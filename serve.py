"""Servidor de Pizarra: archivos estáticos de web/ (con Range para el vídeo) + API de partidos.

API
  GET    /api/matches              lista de partidos
  GET    /api/matches/<id>         ficha
  PUT    /api/matches/<id>         editar ficha (JSON: title, competition, matchday, date, venue, teams, our, players, roster, context)
  POST   /api/matches?title=...    subir vídeo (cuerpo = bytes del archivo) -> se encola el análisis
  DELETE /api/matches/<id>         borrar un partido subido (no los de demostración)
  POST   /api/matches/<id>/cancel  cancelar el trabajo en cola o en marcha
  GET|PUT /api/cuaderno            cuaderno del entrenador y revisión de pases (analytics/biblioteca.py)

Uso: .venv/bin/python serve.py [puerto]
"""
from __future__ import annotations

import codecs
import contextlib
import fcntl
import io
import json
import math
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analytics import avance, biblioteca, dataset, diagnostico, paquete, partes, posesion, tiempos  # noqa: E402

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DATA = WEB / "data"
UPLOADS = ROOT / "uploads"
MATCHES = DATA / "matches.json"
PY = sys.executable
from analytics.profile import normalize as profile_normalize  # noqa: E402

EDITABLE = {"title", "competition", "matchday", "date", "venue", "teams", "our", "players", "players_ref", "roster", "context", "profile", "credit", "feedback", "fix_no", "fix_no_ref", "calibration", "role_names", "result", "track_roles", "track_roles_ref", "teams_checked", "players_lost"}

MIN_FREE_B = 1_000_000_000                                 # disco que tiene que quedar libre tras subir un partido

jobs: "queue.Queue[tuple[str, str]]" = queue.Queue()


# ---------------- almacenamiento ----------------
def load() -> list[dict]:
    return biblioteca.leer()


def update(mid: str, **fields) -> dict | None:
    with biblioteca.editar() as matches:
        m = next((x for x in matches if x["id"] == mid), None)
        if m is not None:
            m.update(fields)
    return m


# ---------------- cola de análisis ----------------
STAGES = {"transcode": (0.0, 0.08), "teams": (0.08, 0.15), "analysis": (0.15, 0.62), "post": (0.62, 0.97),
          "export": (0.97, 1.0),
          "calibrate": (0.0, 0.9), "recompute": (0.9, 1.0), "numbers": (0.0, 0.95), "metrics": (0.0, 1.0)}
# copia pública (tools/publish_public.py escribe edition.json): sin importar alineaciones de ESPN (sin licencia de uso)
try:
    PUBLIC_EDITION = json.loads((ROOT / "edition.json").read_text()).get("edition") == "public"
except (OSError, ValueError):
    PUBLIC_EDITION = False
# lector de dorsales (Qwen3-VL en MLX): su entorno aparte en desarrollo; dentro de la app, el mismo Python
NUMBERS_PY = ROOT / ".venv-vlm" / "bin" / "python"
if not NUMBERS_PY.exists():
    import importlib.util as _ilu
    if _ilu.find_spec("mlx_vlm") is not None:
        NUMBERS_PY = Path(sys.executable)
NUMBERS_BUDGET_MIN = 45                                      # tope de tiempo de una lectura de dorsales


# Informe en PDF generado en el servidor con un navegador sin ventana (el botón no depende del diálogo de impresión,
# que no aparece en todos los navegadores, p. ej. el integrado en la app)
CHROMES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium",
           "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
           "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"]
PDF_LOCK = threading.Lock()


# ---------------- cancelar y no perder el análisis anterior ----------------
class Cancelled(RuntimeError):
    """El usuario ha cancelado el trabajo."""


ENCOLAR = threading.Lock()                                 # comprobar estado + encolar, sin carreras entre peticiones
RUN: dict = dict(mid=None, cancel=False, proc=None, stage=None)   # el trabajo en marcha (solo hay uno cada vez)
TRABAJO = ROOT / "output" / ".trabajo.json"                # proceso en marcha, por si Pizarra se cierra de golpe
PREVIO = ROOT / "output" / ".previo"                        # copia del análisis anterior mientras se hace el nuevo


def _salida(p: subprocess.Popen, log=None):
    """Lo que va escribiendo el proceso, en cuanto lo escribe. `read(512)` espera a tener 512 letras: el aviso de una fase larga y
    callada se quedaba sin leer y la app parecía parada en la anterior."""
    dec = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), True)
    while datos := p.stdout.buffer.read1(4096):
        texto = dec.decode(datos)
        if log:
            log.write(texto); log.flush()
        if texto:
            yield texto


def _popen(cmd: list, **kw) -> subprocess.Popen:
    """Proceso del trabajo en marcha: cancel_job() lo puede parar. Solo para el hilo de la cola."""
    if RUN["cancel"]:
        raise Cancelled
    RUN["proc"] = p = subprocess.Popen(cmd, **kw)
    try:
        TRABAJO.write_text(json.dumps(dict(pid=p.pid, nacido=_nacido(p.pid))))
    except OSError:                                        # p. ej. disco lleno: sin registro no se deja un huérfano
        _matar(p)
        raise
    if RUN["cancel"]:                                      # cancelado justo al arrancar
        _matar(p)
    return p


def _run(cmd: list, **kw) -> subprocess.CompletedProcess:
    p = _popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    out, err = p.communicate()
    if RUN["cancel"]:
        raise Cancelled
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def _arbol(raiz: int) -> list[int]:
    """Un proceso y todos los que ha lanzado."""
    hijos: dict[int, list[int]] = {}
    for ln in subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout.splitlines():
        pid, pp = map(int, ln.split())
        hijos.setdefault(pp, []).append(pid)
    out, cola = [], [raiz]
    while cola:
        out.append(cola.pop()); cola += hijos.get(out[-1], [])
    return out


def _parar(pids: list[int], vivo) -> None:
    """Primero con aviso y a los 2 s sin él."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        fin = time.time() + 2
        while vivo() and time.time() < fin:
            time.sleep(0.05)


def _matar(p: subprocess.Popen) -> None:
    """Para el proceso y todos los que haya lanzado (ffmpeg, export_web.py…)."""
    if p.poll() is None:                                   # si ya terminó, su número puede ser ahora de otro programa
        _parar(_arbol(p.pid), lambda: p.poll() is None)


def _nacido(pid: int) -> str:
    """Cuándo arrancó el proceso: con el número no basta, macOS los reutiliza. «» si no existe."""
    return subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def parar_huerfano() -> None:
    """Si Pizarra se cerró de golpe, su análisis pudo seguir solo: escribiría encima del que empieza ahora."""
    try:
        d = json.loads(TRABAJO.read_text())
        if d["nacido"] and _nacido(d["pid"]) == d["nacido"]:
            _parar(_arbol(d["pid"]), lambda: _nacido(d["pid"]) == d["nacido"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    TRABAJO.unlink(missing_ok=True)


def unica() -> object | None:
    """Una sola Pizarra por carpeta: dos harían a la vez el mismo análisis. Devuelve el cerrojo, o None si ya hay otra."""
    f = (ROOT / "output" / ".servidor.lock").open("a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def cancel_job(mid: str) -> bool:
    """Quita el partido de la cola o para su trabajo. False si no tenía ninguno."""
    for _ in range(20):                                    # el hilo puede estar sacándolo de la cola ahora mismo
        with jobs.mutex:
            mine = [j for j in jobs.queue if j[1] == mid]
            for j in mine:
                jobs.queue.remove(j); jobs.unfinished_tasks -= 1
        if mine and RUN["mid"] != mid:                     # si además está en marcha, se para lo que está en marcha
            _cancelado(mid, mine[0][0])
            return True
        if RUN["mid"] == mid:
            RUN["cancel"] = True
            if RUN["proc"] is not None:
                _matar(RUN["proc"])
            return True
        m = next((x for x in load() if x["id"] == mid), None)
        if m is None or m.get("status") not in ("queued", "processing"):
            return False
        time.sleep(0.1)
    return False


def avance_de(mid: str) -> Path:
    """Por dónde iba la detección (analytics/avance.py). Fuera de output/<id>: eso se restaura al reanudar."""
    return ROOT / "output" / ".avance" / mid


def _clonar(src: Path, dst: Path) -> None:
    """Copia al momento y sin gastar disco en APFS (cp -c); en otros discos, copia normal."""
    if src.exists() and subprocess.run(["cp", "-Rcp", str(src), str(dst)], capture_output=True).returncode:
        shutil.copytree(src, dst) if src.is_dir() else shutil.copy2(src, dst)


FICHA_ANALISIS = ("players", "players_ref", "track_roles", "track_roles_ref", "fix_no", "fix_no_ref", "feedback",
                  "possession", "possession_share", "teams_doubtful", "teams_checked", "calib_quality", "seconds")


def guardar_previo(mid: str) -> None:
    """Antes de rehacer un partido ya analizado. Si quedó una copia de un intento cortado, vale esa, no lo que hay."""
    if (PREVIO / mid).exists():
        restaurar_previo(mid)
    if not (DATA / f"{mid}.json").exists():
        return
    tmp = PREVIO / f"{mid}.tmp"
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    _clonar(ROOT / "output" / mid, tmp / "output")
    for ext in ("json", "jpg"):
        _clonar(DATA / f"{mid}.{ext}", tmp / f"data.{ext}")
    tmp.rename(PREVIO / mid)
    guardar_ficha(mid)


def guardar_ficha(mid: str) -> None:
    """Las correcciones del entrenador tal como están ahora (se repite justo antes de exportar)."""
    if (PREVIO / mid).exists():
        m = next((x for x in load() if x["id"] == mid), {})
        f = PREVIO / mid / "ficha.json"                    # escribir aparte y cambiar: nunca medio JSON
        tmp = f.with_name(f"ficha.{secrets.token_hex(3)}.tmp")
        tmp.write_text(json.dumps({k: m[k] for k in FICHA_ANALISIS if k in m}, ensure_ascii=False))
        tmp.replace(f)


def restaurar_previo(mid: str) -> bool:
    """Vuelve al análisis anterior, si lo había. Lo que el entrenador cambió mientras tanto se respeta, salvo que la
    exportación ya hubiera pasado sus correcciones a las etiquetas nuevas."""
    d = PREVIO / mid
    if not d.exists():
        return False
    exportado = (DATA / f"{mid}.json").exists() and \
        (DATA / f"{mid}.json").stat().st_mtime_ns != (d / "data.json").stat().st_mtime_ns
    if (d / "output").exists():
        shutil.rmtree(ROOT / "output" / mid, ignore_errors=True)
        (d / "output").rename(ROOT / "output" / mid)
    for ext in ("json", "jpg"):
        if (d / f"data.{ext}").exists():
            (d / f"data.{ext}").replace(DATA / f"{mid}.{ext}")
    (DATA / f"{mid}.json.gz").unlink(missing_ok=True)
    if (exportado or (RUN["mid"] == mid and RUN["stage"] == "export")) and (d / "ficha.json").exists():
        try:
            update(mid, **json.loads((d / "ficha.json").read_text()))
        except ValueError:                                 # copia rota: se recupera el análisis sin la ficha
            print(f"restaurar {mid}: ficha.json ilegible", flush=True)
    shutil.rmtree(d, ignore_errors=True)
    return True


def _cancelado(mid: str, kind: str) -> None:
    if kind == "numbers":
        update(mid, status="ready", stage=None, step=None, progress=1.0, numbers_error="Lectura de dorsales cancelada; "
               "lo leído se guarda y se puede seguir")
    elif kind == "recalibrate":
        _calibracion_fallida(mid, "Calibración cancelada")
    else:
        shutil.rmtree(avance_de(mid), ignore_errors=True)
        _analisis_fallido(mid, "Análisis cancelado", cancelled=True)


def _calibracion_fallida(mid: str, msg: str) -> None:
    """Con un análisis anterior, sigue valiendo. Sin él (el campo no se reconoció nunca), el partido sigue pendiente de
    calibrar: no puede pasar por «listo» sin datos."""
    restaurar_previo(mid)
    if (DATA / f"{mid}.json").exists():
        update(mid, status="ready", stage=None, step=None, progress=1.0, calib_error=f"{msg.rstrip('.')}. Sigue la calibración anterior.")
    else:
        update(mid, status="error", stage=None, step=None, needs_calibration=True, calib_error=msg,
               error=f"{msg.rstrip('.')}. Marca los puntos del campo y vuelve a aplicarla.")


def _analisis_fallido(mid: str, msg: str, **extra) -> None:
    """Un análisis nuevo que no termina nunca se lleva por delante el que ya había."""
    if restaurar_previo(mid) or (RUN["mid"] != mid and (DATA / f"{mid}.json").exists()):     # o ni había empezado
        update(mid, status="ready", stage=None, step=None, progress=1.0, error=None, needs_calibration=False,
               analysis_error=f"{msg.rstrip('.')}. Se conserva el análisis anterior.")
    else:
        update(mid, **{"status": "error", "error": msg, "stage": None, "step": None, "cancelled": False, "needs_calibration": False, **extra})


def report_pdf(mid: str, team: str, port: int, lang: str = "es", breve: bool = False) -> Path:
    """PDF del informe (informe.html) de un partido y equipo; se reutiliza si los datos no han cambiado."""
    chrome = next((c for c in CHROMES if Path(c).exists()), None) or shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise FileNotFoundError("No hay Chrome, Chromium, Edge ni Brave instalado para generar el PDF")
    out = ROOT / "output" / mid / f"informe_{team}_{lang}{'_breve' if breve else ''}.pdf"   # breve: solo la hoja del primer entrenador
    out.parent.mkdir(parents=True, exist_ok=True)
    deps = [DATA / f"{mid}.json", DATA / "matches.json", DATA / "cuaderno.json", WEB / "assets" / "coach.js", WEB / "informe.html", WEB / "assets" / "informe.js",
            WEB / "assets" / "tour.js", WEB / "assets" / "common.js", WEB / "assets" / "i18n.js", WEB / "assets" / "i18n-en.js",
            WEB / "assets" / "i18n-en-extra.js", WEB / "assets" / "informe.css"]
    newest = max((d.stat().st_mtime for d in deps if d.exists()), default=0)
    if out.exists() and out.stat().st_mtime > newest:
        return out
    url = f"http://127.0.0.1:{port}/informe.html?id={mid}&team={team}&lang={lang}{'&breve=1' if breve else ''}"
    with PDF_LOCK:
        tmp = out.with_suffix(".tmp.pdf")
        tmp.unlink(missing_ok=True)
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                        f"--user-data-dir={Path(tempfile.gettempdir()) / 'pizarra-pdf'}", "--run-all-compositor-stages-before-draw",
                        "--virtual-time-budget=60000", "--no-pdf-header-footer", f"--print-to-pdf={tmp}", url],
                       capture_output=True, timeout=240)
        if not tmp.exists() or tmp.stat().st_size < 10_000:
            raise RuntimeError("El navegador no generó el PDF")
        tmp.replace(out)
    return out


NEWS_JOB: dict = {"running": False, "last": None, "progress": None, "error": None}
try:
    from analytics import news as _news
    NEWS_JOB["last"] = _news.last_run()
except Exception:  # noqa: BLE001
    pass


def run_news_update() -> None:
    """Lectura de noticias en segundo plano (tarda unos minutos con IA local)."""
    from analytics import news
    NEWS_JOB.update(running=True, error=None, progress="Leyendo noticias…")
    try:
        NEWS_JOB["last"] = news.update(log=lambda m: NEWS_JOB.__setitem__("progress", m.strip()))
    except Exception as e:  # noqa: BLE001
        NEWS_JOB["error"] = f"{type(e).__name__}: {e}"
    finally:
        NEWS_JOB.update(running=False, progress=None)


def pd_timedelta_1():
    import pandas as pd
    return pd.Timedelta(days=1)


ANOTADOR = DATA / "anotador"


def anotador_estado() -> dict:
    """Tickets del anotador humano (tools/anotador_tickets.py) y las respuestas guardadas."""
    tk = ANOTADOR / "tickets.json"
    if not tk.exists():
        return dict(tickets=[], respuestas={}, puntos=[], minutos={})
    d = json.loads(tk.read_text())
    resp = {}
    for f in (ANOTADOR / "respuestas").glob("*.json"):
        try:
            resp.update(json.loads(f.read_text()))
        except ValueError:
            pass
    d["respuestas"] = resp
    return d


ANOTADOR_LOCK = threading.Lock()


def anotador_guardar(body: dict) -> dict:
    """Guarda una respuesta: {id, respuesta}. Un archivo por partido y tipo (respuestas/<partido>__<tipo>.json)."""
    tid = str(body["id"]); mid, tipo = tid.split(":")[:2]
    if not re.match(r"^[\w-]+$", mid) or tipo not in ("pases", "calibracion", "equipos", "balon"):
        raise ValueError("ticket no válido")
    d = ANOTADOR / "respuestas"; d.mkdir(parents=True, exist_ok=True)
    f = d / f"{mid}__{tipo}.json"
    with ANOTADOR_LOCK:                                    # dos guardados a la vez no se pisan
        cur = json.loads(f.read_text()) if f.exists() else {}
        r = body.get("respuesta")
        if r is None:
            cur.pop(tid, None)
        else:
            cur[tid] = dict(r, guardado=datetime.now().isoformat(timespec="seconds"))
        tmp = f.with_name(f"{f.name}.{secrets.token_hex(3)}.tmp")
        tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=1)); tmp.replace(f)
    return dict(ok=True, id=tid)


def video_of(mid: str) -> Path:
    up = UPLOADS / f"{mid}.mp4"
    return up if up.exists() else ROOT / "sports" / "examples" / "soccer" / "data" / f"{mid}.mp4"


def puntos_marcados(m: dict) -> int:
    return sum(len(a.get("points", [])) for a in (m.get("calibration") or {}).get("anchors", []))


MOV_DIR = DATA / "movimiento"                                # informes del análisis del movimiento (experimental)
MOV_JOB: dict = {"running": False, "id": None, "name": None, "error": None, "log": None}
MOV_MAX_S = 20.0
MOV_LOCK = threading.Lock()                                   # un solo análisis del movimiento a la vez


def run_movement(mid: str, start: float, end: float, track: int | None, box: list | None = None) -> None:
    """Análisis del movimiento (experimental) de un tramo corto: analytics/movimiento/analizar.py en otro proceso."""
    name = f"{int(start * 10):06d}_{int(end * 10):06d}" + (f"_t{track}" if track is not None else "") \
        + (f"_c{'_'.join(str(int(v)) for v in box)}" if box and track is None else "")
    MOV_JOB.update(name=name)
    cmd = [PY, "-m", "analytics.movimiento.analizar", "--inicio", str(start), "--fin", str(end),
           "--nombre", name, "--salidas", str(MOV_DIR / mid), "--volver", f"../../../../movimiento.html?id={mid}"]
    out = ROOT / "output" / mid
    if track is not None:                                     # el servidor ya comprobó que hay detections.csv
        cmd += ["--partido", str(out), "--track", str(track), "--video", str(video_of(mid))]
    else:
        cmd.insert(3, str(video_of(mid)))
        if box:
            cmd += ["--caja", *[str(round(v, 1)) for v in box]]
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
        if r.returncode:
            msg = (r.stderr or r.stdout).strip().splitlines()
            MOV_JOB.update(error=(msg[-1] if msg else "El análisis falló")[:300], log=(r.stderr or "")[-2000:])
    except Exception as e:  # noqa: BLE001
        MOV_JOB["error"] = str(e)[:300]
    finally:
        MOV_JOB["running"] = False


def movement_reports(mid: str) -> list:
    base = MOV_DIR / Path(mid).name
    if not base.exists():
        return []
    rows = []
    for d in sorted(base.iterdir()):
        if (d / "informe.html").exists():
            try:                                             # puede estar a medio escribir si se rehace ahora
                m = json.loads((d / "metricas.json").read_text()) if (d / "metricas.json").exists() else {}
            except ValueError:
                m = {}
            rows.append(dict(name=d.name, url=f"data/movimiento/{base.name}/{d.name}/informe.html",
                             tramo=m.get("tramo"), avisos=len(m.get("avisos") or [])))
    return rows


def opciones_pase_de(mid: str) -> dict:
    """Opciones de pase del partido, recalculadas solo si cambian los eventos o las posiciones."""
    from analytics import opciones_pase
    from analytics.profile import from_meta
    out = ROOT / "output" / mid
    fuentes = [out / n for n in ("events.csv", "tracks.csv", "ball.csv", "meta.json")]
    if not all(f.exists() for f in fuentes):
        raise FileNotFoundError(mid)
    # sello: fecha y tamaño de cada fuente y del propio motor (si cambia el algoritmo, se recalcula)
    sello = "|".join(f"{f.stat().st_mtime_ns}:{f.stat().st_size}" for f in fuentes + [ROOT / "analytics" / "opciones_pase.py"])
    cache = out / "opciones_pase.json"
    if cache.exists():
        try:
            d = json.loads(cache.read_text())
            if d.get("sello") == sello:
                return d
        except ValueError:
            pass
    import pandas as pd
    meta = json.loads((out / "meta.json").read_text())
    filas = opciones_pase.analizar(pd.read_csv(out / "events.csv"), pd.read_csv(out / "tracks.csv"),
                                   pd.read_csv(out / "ball.csv"), meta["fps"], from_meta(meta))
    pitch = from_meta(meta)
    d = dict(sello=sello, pases=filas, jugadores=opciones_pase.resumen(filas), campo=[pitch.length, pitch.width])
    cache.write_text(json.dumps(d, ensure_ascii=False))
    return d


def models_status_item(key: str) -> bool:
    return any(i["id"] == key and i["ok"] for i in models_status()["items"])


def run_recalibration(mid: str) -> None:
    """Calibración manual: flujo óptico de la cámara + anclas marcadas por el usuario."""
    video = video_of(mid)
    log = (ROOT / "output" / f"{mid}.calib.log").open("w")
    m = next((x for x in load() if x["id"] == mid), {}) or {}
    cal = m.get("calibration") or {}
    # Sin elección guardada: varias anclas = cámara que se mueve (calibraciones antiguas); una = fija
    default = "moving" if len(cal.get("anchors", [])) > 1 else "fixed"
    mode = ["--fixed"] if cal.get("camera", default) == "fixed" else ["--reuse-camera"]
    p = _popen([PY, "recalibrate.py", mid, "--video", str(video), "--manual", *mode],
               cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    buf, last = "", 0.0
    for chunk in _salida(p, log):
        buf = (buf + chunk)[-2000:]
        if time.time() - last > 1:
            last = time.time()
            m = re.findall(r"cámara:\s*(\d+)%", buf)
            if m:
                set_progress(mid, "calibrate", int(m[-1]) / 100)
            elif "Calibración:" in buf:
                set_progress(mid, "recompute", 0.5)
    log.close()
    if p.wait() != 0:
        raise RuntimeError(f"La calibración falló; ver output/{mid}.calib.log")


def send_report(rep: dict) -> dict:
    """Informe anónimo (calidad o evaluación de modelos): al servidor del proyecto si está configurado (edition.json
    «report_endpoint»); si no, correo listo para enviar a la dirección de contacto configurada (edition.json «contact»
    o PIZARRA_CONTACT); sin ninguna de las dos, archivo en Descargas."""
    try:
        cfg = json.loads((ROOT / "edition.json").read_text())
    except (OSError, ValueError):
        cfg = {}
    endpoint, contact = cfg.get("report_endpoint"), cfg.get("contact") or os.environ.get("PIZARRA_CONTACT")
    if endpoint:
        import urllib.request
        try:
            req = urllib.request.Request(endpoint, data=json.dumps(rep).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "User-Agent": "Pizarra"})
            urllib.request.urlopen(req, timeout=20).read()
            return dict(sent=True, report_id=rep.get("report_id"))
        except Exception:  # noqa: BLE001
            pass                                          # sin conexión: correo o archivo
    text = json.dumps(rep, ensure_ascii=False, separators=(",", ":"), default=str)
    if contact:
        from urllib.parse import quote
        body = ("Informe anónimo de Pizarra (solo números, sin vídeo ni nombres). Pulsa Enviar.\n"
                "Anonymous Pizarra report (numbers only, no video or names). Press Send.\n\n" + text)
        subj = quote("Pizarra · informe anónimo " + str(rep.get("report_id")))
        return dict(sent=False, mailto=f"mailto:{contact}?subject={subj}&body={quote(body)}")
    dest = Path.home() / "Downloads" / f"pizarra-informe-{rep.get('report_id')}.json"
    dest.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    subprocess.run(["open", "-R", str(dest)])
    return dict(sent=False, file=dest.name)


def models_status() -> dict:
    """¿Están los modelos? (MODELOS.md explica cómo descargarlos a mano en la carpeta models/)."""
    M, C, D = ROOT / "models", ROOT / "models_coreml", ROOT / "sports" / "examples" / "soccer" / "data"
    have = lambda *ps: any(p.exists() for p in ps)  # noqa: E731
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    items = [
        dict(id="detector", required=True, ok=have(M / "player_1024.mlpackage", C / "player_1024.mlpackage",
                                                  M / "football-player-detection.pt", D / "football-player-detection.pt")),
        dict(id="campo", required=True, ok=have(M / "pitch_640.mlpackage", C / "pitch_640.mlpackage",
                                               M / "football-pitch-detection.pt", D / "football-pitch-detection.pt")),
        dict(id="equipos", required=True, ok=have(M / "siglip-base-patch16-224", hub / "models--google--siglip-base-patch16-224"),
             note="si falta, se descarga sola en el primer análisis (hace falta internet)"),
        dict(id="movimiento", required=False, ok=have(M / "movimiento" / "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.onnx")),
        dict(id="dorsales", required=False, ok=have(M / "Qwen3-VL-4B-Instruct-4bit", M / "Qwen2.5-VL-7B-Instruct-4bit",
                                                   hub / "models--mlx-community--Qwen3-VL-4B-Instruct-4bit",
                                                   hub / "models--mlx-community--Qwen2.5-VL-7B-Instruct-4bit")),
    ]
    return dict(ok=all(i["ok"] for i in items if i["required"] and i["id"] != "equipos"), items=items)


def ensure_models(mid: str) -> None:
    """Si el entrenador sube un vídeo sin haber pulsado «Descargar modelos», se descargan aquí (una sola vez) en
    lugar de fallar el análisis."""
    if models_status()["ok"]:
        return
    from analytics import models_dl
    if not models_dl.JOB.get("running"):
        models_dl.start("analisis", os.environ.get("PIZARRA_MODELS_URL"))
        time.sleep(1)
    while models_dl.JOB.get("running"):
        j = models_dl.JOB
        set_progress(mid, "transcode", 1.0, step=f"Descargando los modelos de análisis, una sola vez "
                                                f"({j.get('done', 0) / 1e9:.1f} de {max(j.get('total', 0), 1) / 1e9:.1f} GB)")
        time.sleep(2)
    if not models_status()["ok"]:
        raise RuntimeError(models_dl.JOB.get("error") or "Faltan los modelos de análisis: pulsa «Descargar modelos»")


AUTO_NUMBERS = os.environ.get("PIZARRA_AUTO_NUMBERS", "1") != "0"
DESEMPATE_MIN = float(os.environ.get("PIZARRA_DESEMPATE_MIN", "10"))   # tope del segundo lector de dorsales
CLUSTER_HOSTS = os.environ.get("PIZARRA_CLUSTER", "").strip()     # p. ej. "r1,r2,mini1,mini2"   # leer dorsales al terminar cada análisis


def run_numbers(mid: str) -> str:
    """Lee los dorsales con el modelo de visión local (tools/read_numbers.py), con tope de tiempo, y rehace la
    exportación para que los nombres salgan encima de los jugadores. Devuelve el resumen de la lectura."""
    video = video_of(mid)
    log = (ROOT / "output" / f"{mid}.numbers.log").open("w")
    # con Macs de ayuda (PIZARRA_CLUSTER="r1,r2,…", ~/pizarra/vlmw preparado) se reparte el vídeo; si no, aquí
    if CLUSTER_HOSTS:
        set_progress(mid, "numbers", 0.05, step="Leyendo dorsales en los Mac de ayuda")
        r = _run([PY, "tools/dorsales_cluster.py", mid, "--hosts", CLUSTER_HOSTS, "--budget-min",
                  str(NUMBERS_BUDGET_MIN)], cwd=ROOT)
        log.write(r.stdout + r.stderr); log.flush()
        if r.returncode == 0:
            hecho = re.findall(r"hecho: ([^\n]+)", r.stdout) + _desempate(mid, log)
            log.close()
            return _after_numbers(mid, video, hecho)
    p = _popen([str(NUMBERS_PY), "-W", "ignore", "tools/read_numbers.py", mid, "--budget-min",
                str(NUMBERS_BUDGET_MIN)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
               text=True, bufsize=1)
    buf, last, t0 = "", 0.0, time.time()
    for chunk in p.stdout:                                   # por líneas: las de progreso son cortas
        log.write(chunk); log.flush()
        buf = (buf + chunk)[-3000:]
        if time.time() - last > 2:
            last = time.time()
            m = re.findall(r"(\d+)/(\d+) · ", buf)
            frac = int(m[-1][0]) / max(1, int(m[-1][1])) if m else 0.0
            # el tope de tiempo manda si llega antes que el final
            frac = max(frac, min(1.0, (time.time() - t0) / (NUMBERS_BUDGET_MIN * 60)))
            set_progress(mid, "numbers", frac, step="Leyendo dorsales")
    if p.wait() != 0:
        log.close()
        raise RuntimeError(f"La lectura de dorsales falló; ver output/{mid}.numbers.log")
    hecho = re.findall(r"hecho: ([^\n]+)", buf) + _desempate(mid, log)
    log.close()
    return _after_numbers(mid, video, hecho)


def _desempate(mid: str, log) -> list:
    """Segundo lector (tools/desempate_molmo.py): con Molmo3 en Ollama de este ordenador, desempata las ventanas que
    el lector propio dejó sin número por lecturas contradictorias. Sin Ollama o sin el modelo no hace nada. Un fallo
    aquí no tumba la lectura: se queda lo ya leído."""
    try:
        from tools.desempate_molmo import disponible
    except ImportError:                                          # edición pública: no lo lleva
        return []
    if not disponible():
        return []
    set_progress(mid, "numbers", 0.97, step="Desempatando dorsales dudosos")
    try:
        r = _run([PY, "tools/desempate_molmo.py", mid, "--budget-min", str(DESEMPATE_MIN)], cwd=ROOT)                        # la herramienta tiene su propio tope
    except Exception as e:                                       # noqa: BLE001
        log.write(f"desempate: {e}\n"); return []
    log.write(r.stdout + r.stderr); log.flush()
    return re.findall(r"hecho: ([^\n]+)", r.stdout) if r.returncode == 0 else []


_PISTA_T: dict = {}


def run_pista_luego(mid: str, espera: float = 60) -> None:
    """Tras corregir equipos: rehacer la pista con las correcciones, una vez pasado un rato sin más cambios."""
    t = _PISTA_T.pop(mid, None)
    if t:
        t.cancel()
    t = _PISTA_T[mid] = threading.Timer(espera, run_pista, args=(mid,))
    t.daemon = True
    t.start()


def run_pista(mid: str) -> None:
    """Propuestas para «Revisar equipos» (tools/pista_equipos.sh), en segundo plano y sin parar nada si falla.
    Se rehace después de cada exportación porque las etiquetas de los tramos cambian (unir_dorsal)."""
    def go():
        try:
            subprocess.run(["sh", "tools/pista_equipos.sh", mid], cwd=ROOT, capture_output=True, text=True, timeout=1800)
        except Exception:  # noqa: BLE001
            pass
    threading.Thread(target=go, daemon=True).start()


def _after_numbers(mid: str, video, done: list) -> str:
    """Tras leer dorsales: unir los tramos del mismo dorsal y camiseta (tools/unir_dorsal.py, que recalcula y
    exporta); si no une nada o falla, solo se reexporta para poner los nombres."""
    meta_p = ROOT / "output" / mid / "meta.json"
    vpath = (json.loads(meta_p.read_text()).get("video_path") if meta_p.exists() else None) or str(video)
    r = _run([PY, "tools/unir_dorsal.py", mid, "--video", vpath], cwd=ROOT)
    if r.returncode != 0 or "'uniones': 0" in r.stdout:
        _run([PY, "export_web.py", mid, "--video", vpath], cwd=ROOT)
    run_pista(mid)
    return " · ".join(x.strip() for x in done)          # lectura y, si lo hubo, desempate


def set_progress(mid: str, stage: str, frac: float, step: str | None = None) -> None:
    if RUN["cancel"]:
        raise Cancelled
    RUN["stage"] = stage
    a, b = STAGES[stage]
    # la barra nunca retrocede: volver a aplicar los puntos del campo al final del análisis empezaba otra vez en 0 %
    RUN["progress"] = p = max(RUN.get("progress") or 0.0, round(a + (b - a) * max(0, min(1, frac)), 3))
    cr = RUN.get("reloj")
    eta = cr.paso(step if stage == "post" else stage, frac) if cr else None
    update(mid, status="processing", stage=stage, step=step, progress=p, eta=None if eta is None else round(eta))


# pasos tras la detección (analyze.py imprime "PASO: …"): tramo de la parte "post" que ocupa cada uno, medido en un
# partido entero (la búsqueda del balón con zoom es lo más largo); la barra no retrocede aunque un paso no se ejecute
POST_STEPS = [("Buscando el balón con zoom", 0.0, 0.62, r"balón con zoom:\s*(\d+)%"),
              ("Siguiendo el movimiento de la cámara", 0.62, 0.70, r"movimiento de cámara:\s*(\d+)%"),
              ("Separando los equipos", 0.70, 0.74, r"equipos:\s*(\d+)%"),
              ("Uniendo los tramos de cada jugador", 0.74, 0.78, None),
              ("Calibrando el campo automáticamente", 0.78, 0.84, None),
              ("Calculando posiciones y métricas", 0.84, 0.93, None),
              ("Detectando momentos tácticos", 0.93, 0.95, None),
              ("Leyendo el marcador", 0.95, 0.97, None),
              ("Buscando las alineaciones", 0.97, 0.98, None),
              ("Puestos, dibujo y estilo de juego", 0.98, 1.0, None)]


def post_progress(buf: str, cur: str | None) -> tuple[str | None, float | None]:
    """Paso actual y fracción de la parte "post" según lo último que ha escrito analyze.py."""
    steps = re.findall(r"PASO: ([^\n\r]+)", buf)
    cur = steps[-1].strip() if steps else cur
    for name, a, b, pat in POST_STEPS:
        if cur == name:
            m = re.findall(pat, buf) if pat else []
            return cur, a + (b - a) * (int(m[-1]) / 100 if m else 0)
    return cur, None


def ffprobe_duration(path: Path) -> float:
    """Duración del vídeo (analytics/media.probe: «ffmpeg -i», sin ffprobe)."""
    from analytics.media import probe
    return float(probe(path).get("duration") or 0.0)


def browser_ready(src: Path) -> bool:
    """¿El vídeo ya es H.264 yuv420p, de 1920 px de ancho como mucho y 30 fps como mucho? (lo habitual en
    cámaras profesionales). Entonces basta con reempaquetarlo: segundos en vez de recodificar 90 minutos."""
    from analytics.media import probe
    st = probe(src)
    return (st.get("codec") == "h264" and st.get("pix_fmt") == "yuv420p" and st.get("width", 9999) <= 1920
            and 0 < st.get("fps", 0) <= 30.5)


def unir(mid: str, srcs: list[Path], dst: Path) -> list[int]:
    """Varios archivos en un solo vídeo. Devuelve el fotograma donde empieza cada uno.
    Si todos son iguales por dentro no se recodifica; si no, todos toman el tamaño y los fotogramas del primero."""
    import cv2
    from analytics.media import probe
    info, dur = [probe(p) for p in srcs], [ffprobe_duration(p) or 1 for p in srcs]
    forma = [tuple(i.get(k) for k in ("codec", "pix_fmt", "width", "height", "fps")) for i in info]
    igual = len(set(forma)) == 1 and all(browser_ready(p) for p in srcs)
    if not (info[0].get("width") and info[0].get("height")):
        raise RuntimeError("No se pudo convertir el vídeo (¿formato no soportado?)")
    w = min(1920, info[0]["width"]) // 2 * 2; h = round(info[0]["height"] * w / info[0]["width"]) // 2 * 2
    fps = min(30.0, info[0].get("fps") or 25.0)
    a_medida = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps:g}"
    trozos = [dst.with_name(f"{mid}.trozo{n}.mp4") for n in range(len(srcs))]
    lista = dst.with_name(f"{mid}.trozos.txt")

    def contar(p: Path) -> int:
        c = cv2.VideoCapture(str(p)); n = int(c.get(cv2.CAP_PROP_FRAME_COUNT)); c.release()
        return n
    try:
        for modo in ([True, False] if igual else [False]):
            for n, (src, t) in enumerate(zip(srcs, trozos)):
                transcode(mid, src, t, None if modo else a_medida, (sum(dur[:n]) / sum(dur), dur[n] / sum(dur)))
            lista.write_text("".join(f"file '{t.name}'\n" for t in trozos))
            r = _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lista.name, "-c", "copy", "-movflags", "+faststart", dst.name],
                     cwd=dst.parent)
            cuenta = [contar(t) for t in trozos]
            # a veces dos archivos «iguales» no se dejan pegar: si faltan fotogramas, se recodifican
            if r.returncode == 0 and all(cuenta) and abs(contar(dst) - sum(cuenta)) <= len(srcs):
                return [sum(cuenta[:n]) for n in range(len(srcs))]
        raise RuntimeError("No se pudieron unir los vídeos del partido")
    finally:
        for p in (*trozos, lista):
            p.unlink(missing_ok=True)


def transcode(mid: str, src: Path, dst: Path, filtro: str | None = None, tramo: tuple[float, float] = (0.0, 1.0)) -> None:
    """H.264, máx. 1920 px de ancho, máx. 30 fps, sin audio: lo que reproduce cualquier navegador.
    Si ya cumple, solo se reempaqueta (sin pérdida de calidad y en segundos). `tramo`: qué parte de la barra ocupa."""
    dur = ffprobe_duration(src) or 1
    if filtro is None and browser_ready(src):
        cmd = ["ffmpeg", "-y", "-i", str(src), "-an", "-c:v", "copy", "-movflags", "+faststart",
               "-progress", "pipe:1", "-nostats", str(dst)]
    else:
        cmd = ["ffmpeg", "-y", "-i", str(src), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
               "-pix_fmt", "yuv420p", "-vf", filtro or "scale='min(1920,iw)':-2,fps='min(30,source_fps)'",
               "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(dst)]
    p = _popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in p.stdout:
        if line.startswith("out_time_us="):
            try:
                set_progress(mid, "transcode", tramo[0] + tramo[1] * min(1.0, int(line.split("=")[1]) / 1e6 / dur))
            except ValueError:
                pass
    if p.wait() != 0:
        raise RuntimeError("No se pudo convertir el vídeo (¿formato no soportado?)")


def run_analysis(mid: str, video: Path) -> None:
    log = (ROOT / "output" / f"{mid}.log").open("w")
    # la primera vez se comprueba antes si el vídeo sirve, salvo que ya se haya pedido analizarlo de todas formas
    m = next((x for x in load() if x["id"] == mid), {})
    primera = not (PREVIO / mid).exists() and not m.get("framing_ok")
    p = _popen([PY, "analyze.py", str(video), "--avance", str(avance_de(mid))] + (["--comprobar-encuadre"] if primera else []), cwd=ROOT, stdout=subprocess.PIPE,
               stderr=subprocess.STDOUT, text=True, bufsize=1)
    buf = ""
    last = 0.0
    cur_step, post_best = None, 0.0
    for chunk in _salida(p, log):
        buf = (buf + chunk)[-2000:]
        now = time.time()
        if now - last < 1 and "PASO:" not in chunk:            # un cambio de fase no se salta nunca
            continue
        last = now
        cur_step, frac = post_progress(buf, cur_step)
        m = re.findall(r"procesando:\s*(\d+)%", buf)
        if cur_step and frac is not None:
            post_best = max(post_best, frac)
            set_progress(mid, "post", post_best, step=cur_step)
        elif m:
            set_progress(mid, "analysis", int(m[-1]) / 100)
        elif "muestras para equipos" in buf:
            set_progress(mid, "teams", 0.5)
    log.close()
    code = p.wait()
    if code == 3:                                        # analyze.py: el campo no se reconoce
        msg = re.findall(r"CALIBRATION_NEEDED: (.+)", buf)
        raise CalibrationNeededError(msg[-1] if msg else "Hay que calibrar el campo a mano.")
    if code == 4:                                        # analyze.py: plano demasiado cercano
        n = re.findall(r"FRAMING_CLOSE: (\d+)", buf)
        raise FramingError(f"Este vídeo está grabado demasiado cerca del juego: solo se ven unos {n[-1] if n else 0} jugadores a la vez y las cifras "
                           "saldrían mal. Graba desde un punto alto (grada o trípode de 4–6 m) con medio campo a la vista.")
    if code != 0:
        raise RuntimeError(f"El análisis falló; ver output/{mid}.log")


class CalibrationNeededError(RuntimeError):
    pass


class FramingError(RuntimeError):
    pass


def try_official(mid: str, export: bool = False) -> dict:
    """Importa alineaciones y sucesos oficiales (analytics/official.py). Pone el resultado si no hay marcador en el
    vídeo y no se puso a mano. Devuelve un resumen o {error}. Con export=True rehace la exportación web."""
    from analytics.official import import_for_match
    m = next((x for x in load() if x["id"] == mid), None)
    if not m:
        return {"error": "Partido no encontrado"}
    try:
        res = import_for_match(m, ROOT / "output" / mid)
    except Exception as e:  # noqa: BLE001
        update(mid, official_error=str(e)[:200])
        return {"error": str(e)[:200]}
    fields = dict(official=dict(source="ESPN", event=res["event"], league=res["league"], formations=res["formations"],
                                imported=datetime.now().isoformat(timespec="seconds")), official_error=None)
    meta_p = ROOT / "output" / mid / "meta.json"
    has_board = meta_p.exists() and bool((json.loads(meta_p.read_text()).get("scoreboard") or {}).get("score"))
    if not has_board and not m.get("result_manual"):
        fields["result"] = res["result"]
    update(mid, **fields)
    if export:
        video = UPLOADS / f"{mid}.mp4"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        subprocess.run([PY, "export_web.py", mid, "--video", meta.get("video_path") or str(video)], cwd=ROOT,
                       capture_output=True, text=True)
    return res


def avisar(mid: str) -> None:
    """Notificación del Mac al terminar: un partido entero tarda horas y nadie se queda mirando."""
    if os.environ.get("PIZARRA_SIN_AVISOS") or sys.platform != "darwin":
        return
    m = next((x for x in load() if x["id"] == mid), None)
    if not m or m.get("cancelled"):
        return
    try:
        en = not subprocess.run(["defaults", "read", "-g", "AppleLanguages"], capture_output=True, text=True, timeout=5).stdout.split('"')[1].startswith("es")
    except (IndexError, OSError, subprocess.SubprocessError):
        en = False
    if m.get("needs_calibration"):
        txt = "Mark the pitch by hand to finish" if en else "Hay que marcar el campo a mano para terminar"
    elif m.get("too_close"):
        txt = "The video is filmed too close to the play" if en else "El vídeo está grabado demasiado cerca del juego"
    elif m.get("status") == "error" or m.get("analysis_error"):
        txt = "The analysis failed" if en else "El análisis falló"
    else:
        txt = "The analysis is ready" if en else "El análisis está listo"
    nombre = m.get("title") or " – ".join(str(((m.get("teams") or {}).get(k) or {}).get("name") or k) for k in ("A", "B"))
    # el nombre va como argumento, nunca dentro del guion: lo ha escrito una persona
    subprocess.run(["osascript", "-e", "on run a", "-e", "display notification (item 1 of a) with title \"Pizarra\" subtitle (item 2 of a)",
                    "-e", "end run", "--", txt, nombre], capture_output=True, timeout=10)


@contextlib.contextmanager
def despierto():
    """El Mac no entra en reposo mientras se analiza: un partido entero tarda horas y, dormido, no avanza. La pantalla sí se puede
    apagar. Con la tapa cerrada se duerme igual. No cambia ningún ajuste: `caffeinate` acaba con el trabajo o con el servidor."""
    p = None
    if sys.platform == "darwin":
        try:
            p = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:                                   # sin esto se analiza igual
            print(f"reposo: {e}", flush=True)
    try:
        yield p
    finally:
        if p:
            p.terminate()
            p.wait()


def worker() -> None:
    while True:
        kind, mid = jobs.get()
        RUN.update(mid=mid, cancel=False, proc=None, stage=None, progress=0.0, reloj=None)
        try:
            with despierto():
                {"numbers": _job_numbers, "recalibrate": _job_recalibrate, "metrics": _job_metrics}.get(kind, _job_analyze)(mid)
        except Exception as e:  # noqa: BLE001
            try:
                if RUN["cancel"]:                          # también si el proceso parado ha dado otro error
                    _cancelado(mid, kind)
                elif kind == "numbers":
                    update(mid, status="ready", stage=None, step=None, progress=1.0, numbers_error=str(e)[:200])
                elif kind == "recalibrate":
                    _calibracion_fallida(mid, str(e)[:300])
                else:
                    _analisis_fallido(mid, str(e), needs_calibration=isinstance(e, CalibrationNeededError),
                                      too_close=isinstance(e, FramingError))
            except Exception:  # noqa: BLE001              # p. ej. disco lleno: la cola tiene que seguir viva
                import traceback
                traceback.print_exc()
                try:                                       # que el partido no se quede «en marcha» para siempre
                    update(mid, status="error", stage=None, step=None, error=str(e)[:300])
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
        finally:
            for ext in ("jpg", "json"):                    # vista en directo: solo existe mientras se analiza
                try:
                    (DATA / f"{mid}_live.{ext}").unlink(missing_ok=True)
                except OSError as e:                       # nunca debe matar el hilo de la cola
                    print(f"limpieza {mid}: {e}", flush=True)
            if kind == "analyze" and not RUN["cancel"]:
                try:
                    avisar(mid)
                except Exception as e:  # noqa: BLE001     # sin aviso, pero la cola sigue
                    print(f"aviso: {e}", flush=True)
            RUN.update(mid=None, cancel=False, proc=None)
            try:
                TRABAJO.unlink(missing_ok=True)
            except OSError as e:
                print(f"limpieza: {e}", flush=True)
            jobs.task_done()


def _job_numbers(mid: str) -> None:
    res = run_numbers(mid)
    update(mid, status="ready", stage=None, step=None, progress=1.0, numbers_read=res,
           numbers_at=datetime.now().isoformat(timespec="seconds"), numbers_error=None)


def _job_recalibrate(mid: str) -> None:
    guardar_previo(mid)
    set_progress(mid, "calibrate", 0)
    run_recalibration(mid)
    shutil.rmtree(PREVIO / mid, ignore_errors=True)
    update(mid, status="ready", stage=None, progress=1.0, recalibrated=datetime.now().isoformat(timespec="seconds"),
           calib_error=None, needs_calibration=False)


def _job_metrics(mid: str) -> None:
    """Rehace las cifras con lo ya detectado: minutos, no horas. Para partidos hechos con una versión que contaba mal."""
    guardar_previo(mid)
    set_progress(mid, "metrics", 0.1, step="Actualizando las cifras")
    video = video_of(mid)
    r = _run([PY, "analyze.py", str(video), "--reuse", "--equipos", "--no-auto-anchor"], cwd=ROOT)
    if r.returncode == 0:
        guardar_ficha(mid)
        set_progress(mid, "metrics", 0.8, step="Actualizando las cifras")
        r = _run([PY, "export_web.py", mid, "--video", str(video)], cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"No se han podido actualizar las cifras ({(r.stderr or '').strip()[-150:]})")
    shutil.rmtree(PREVIO / mid, ignore_errors=True)
    update(mid, status="ready", stage=None, step=None, progress=1.0, analysis_error=None)
    recontar_posesion(mid)


def _preparar_video(mid: str, srcs: list[Path], video: Path) -> None:
    """Une y convierte los originales al vídeo que ve el navegador y se analiza."""
    set_progress(mid, "transcode", 0)
    nuevo = UPLOADS / f"{mid}.nuevo.mp4"                   # si se corta a mitad, el vídeo que ya se veía sigue entero
    try:
        if len(srcs) > 1:
            inicio = unir(mid, srcs, nuevo)
            from analytics.media import probe
            fps = float(probe(nuevo).get("fps") or 25)
            ps = next((x for x in load() if x["id"] == mid), {}).get("parts") or [{} for _ in srcs]
            update(mid, parts=[dict(p, frame=f, start_s=round(f / fps, 2)) for p, f in zip(ps, inicio)])
        else:
            transcode(mid, srcs[0], nuevo)
        nuevo.replace(video)
    finally:
        nuevo.unlink(missing_ok=True)
    enlace = DATA / f"{mid}.mp4"                           # ya aquí: si el campo no se reconoce, hace falta para calibrar
    if not enlace.exists():
        enlace.unlink(missing_ok=True)
        enlace.symlink_to(video.resolve())
    # retransmisiones que encogen la imagen (anuncios, alineaciones): se recorta y amplía la ventana de juego
    _run([PY, "tools/unsqueeze.py", str(video)], cwd=ROOT)


def _job_analyze(mid: str) -> None:
    guardar_previo(mid)
    srcs = partes.originales(UPLOADS, mid)
    video = UPLOADS / f"{mid}.mp4"
    try:
        RUN["reloj"] = tiempos.Cronometro(ROOT / "output" / ".tiempos.json", sum(ffprobe_duration(p) for p in srcs))
    except Exception:  # noqa: BLE001                      # no es un vídeo: lo dirá la conversión
        RUN["reloj"] = None
    if avance.video_preparado(avance_de(mid), video):      # se cortó a mitad: el vídeo ya está convertido
        if RUN["reloj"]:
            RUN["reloj"].reanudado = True
    else:
        _preparar_video(mid, srcs, video)
    ensure_models(mid)
    set_progress(mid, "teams", 0)
    m = next((x for x in load() if x["id"] == mid), {})
    marcado = puntos_marcados(m) >= 4                      # el campo que marcó el entrenador: el vídeo es el mismo y sigue valiendo
    try:
        run_analysis(mid, video)
    except CalibrationNeededError:
        if not marcado:
            raise
        m["recalibrated"] = m.get("recalibrated") or True
    guardar_ficha(mid)
    update(mid, teams_checked=False)                       # los jugadores son otros: lo comprobado antes ya no vale
    if marcado and m.get("recalibrated"):
        set_progress(mid, "calibrate", 0)
        run_recalibration(mid)
    set_progress(mid, "export", 0)
    # alineaciones y sucesos oficiales (nombres encima de los jugadores, goles), si la ficha tiene fecha y equipos
    if not PUBLIC_EDITION:
        try_official(mid)
    r = _run([PY, "export_web.py", mid, "--video", str(video)], cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError("No se pudieron exportar los datos para la web")
    # la copia del anterior se quita ANTES de dar por listo el nuevo: si quedara, el siguiente intento la daría por buena
    shutil.rmtree(PREVIO / mid, ignore_errors=True)
    shutil.rmtree(avance_de(mid), ignore_errors=True)
    if RUN.get("reloj"):
        RUN["reloj"].fin()
    update(mid, status="ready", stage=None, progress=1.0, eta=None, processed=datetime.now().isoformat(timespec="seconds"),
           analysis_error=None, cancelled=False)
    run_pista(mid)
    # dorsales automáticos al terminar, si el lector está instalado (Qwen3-VL-4B: cabe en el tiempo de análisis)
    if AUTO_NUMBERS and NUMBERS_PY.exists() and next((i["ok"] for i in models_status()["items"]
                                                       if i["id"] == "dorsales"), False):
        update(mid, status="processing", stage="numbers", step="Leyendo dorsales", progress=0.0,
               numbers_error=None, numbers_auto=True)
        jobs.put(("numbers", mid))


# ---------------- resúmenes automáticos (tools/resumen_auto.py) ----------------
RESUMEN_JOBS: dict[str, dict] = {}                    # clave "<id>|<jugador>" -> estado del trabajo
LABEL_RE = re.compile(r"^[AB]\d{1,3}$")


def resumen_file(mid: str, jugador: str | None) -> Path:
    return ROOT / "output" / mid / ("resumen" + (f"_{jugador}" if jugador else "") + ".mp4")


def resumen_url(mid: str, jugador: str | None) -> str:
    f = resumen_file(mid, jugador)
    return f"/resumen/{mid}/{f.name}?v={int(f.stat().st_mtime)}"


def run_resumen(mid: str, jugador: str | None, args: list[str]) -> None:
    key = f"{mid}|{jugador or ''}"
    job = RESUMEN_JOBS[key]
    try:
        p = subprocess.Popen([PY, "tools/resumen_auto.py", mid, *args], cwd=ROOT, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            line = line.rstrip()
            if not line:
                continue
            job["log"] = (job["log"] + [line])[-60:]
            m_ = re.match(r"\s*(\d+)/(\d+) ", line)
            if m_:
                job["progress"] = int(m_.group(1)) / max(1, int(m_.group(2)))
        p.wait()
        if p.returncode == 0 and resumen_file(mid, jugador).exists():
            job.update(state="listo", progress=1.0)
        else:
            job.update(state="error", error=(job["log"][-1] if job["log"] else "falló el montaje"))
    except Exception as e:  # noqa: BLE001
        job.update(state="error", error=str(e))


def resumen_status(mid: str, jugador: str | None) -> dict:
    job = RESUMEN_JOBS.get(f"{mid}|{jugador or ''}")
    f = resumen_file(mid, jugador)
    st = dict(job or {}, jugador=jugador)
    if not job or job.get("state") != "generando":
        if f.exists():
            st.update(state="listo", url=resumen_url(mid, jugador))
        elif not job:
            st["state"] = "ninguno"
    return st


_DORS_CACHE: dict = {}


def _dorsal_global(track: dict) -> str | None:
    name = track.get("pname")
    if not name or track.get("pname_src") != "dorsal":
        return None
    cursor, supported = 0, False
    for start, end, number, sure in track.get("pseg") or []:
        if start != cursor or end < start or number != name:
            return None
        cursor, supported = end + 1, supported or bool(sure)
    return name if supported and cursor == track.get("n", len(track.get("x", []))) else None


def _dorsales(mid: str) -> dict[str, str]:
    """{etiqueta: «#7»} con el dorsal leído de cada jugador (pname de la exportación web), si lo hay."""
    f = WEB / "data" / f"{mid}.json"
    if not f.exists():
        return {}
    key = (mid, f.stat().st_mtime)
    if key not in _DORS_CACHE:
        out: dict = {}
        try:
            for t in json.loads(f.read_text()).get("tracks", []):
                number = _dorsal_global(t)
                if number and t.get("label"):
                    out.setdefault(t["label"], number)
        except (ValueError, OSError):
            pass
        _DORS_CACHE.clear(); _DORS_CACHE[key] = out
    return _DORS_CACHE[key]


def resumen_players(mid: str, m: dict) -> list[dict]:
    """Jugadores para el resumen individual: los que tienen nombre confirmado primero."""
    import csv
    names = m.get("players") or {}
    out, seen = [], set()
    f = ROOT / "output" / mid / "players.csv"
    secs: dict[str, float] = {}
    if f.exists():
        for r in csv.DictReader(f.open()):
            if r.get("role") == "player" and LABEL_RE.match(r.get("label") or ""):
                secs[r["label"]] = secs.get(r["label"], 0) + float(r.get("seconds_tracked") or 0)
    dors = _dorsales(mid)
    for lab in sorted(secs, key=lambda l: (l not in names, -secs[l])):
        if lab in seen:
            continue
        seen.add(lab)
        out.append(dict(label=lab, name=names.get(lab), confirmed=lab in names, seconds=round(secs[lab]),
                        dorsal=dors.get(lab)))
    # fuera los trozos cortos sin confirmar (identidades partidas): menos de 60 s, salvo que queden muy pocos
    largos = [p for p in out if p["confirmed"] or p["seconds"] >= 60]
    if len(largos) < 22:
        largos = out[:max(22, len(largos))]
    return largos[:40]


# ---------------- HTTP ----------------
class BadRequest(ValueError):
    """Petición mal escrita: se contesta 400 con este texto."""


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, fmt, *args):
        # args[0] no siempre es texto (send_error pasa un HTTPStatus): fallaba y cortaba la conexión en vez de dar 404
        if "/api/" in (str(args[0]) if args else ""):
            super().log_message(fmt, *args)

    # --- seguridad: solo peticiones dirigidas a este Mac (contra «DNS rebinding») y, las que cambian algo, solo
    # desde la propia Pizarra (contra páginas de otras webs que intenten borrar o leer partidos)
    LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}

    def parse_request(self):
        if not super().parse_request():
            return False
        host = (self.headers.get("Host") or "").strip().lower()
        name = host.rsplit(":", 1)[0] if host.count(":") == 1 or host.startswith("[") else host
        if name not in self.LOCAL_HOSTS:
            self.send_error(403, "Host no permitido")
            return False
        if self.command not in ("GET", "HEAD", "OPTIONS"):
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin != "null":
                o = urlparse(origin)
                if o.scheme not in ("http", "https") or (o.hostname or "") not in self.LOCAL_HOSTS:
                    self.send_error(403, "Origen no permitido")
                    return False
        return True

    # --- utilidades
    def _body(self) -> dict:
        """Cuerpo JSON de la petición: siempre un objeto. Si no lo es, BadRequest (la respuesta es un 400 con texto)."""
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:                                # JSONDecodeError, UnicodeDecodeError, longitud no numérica
            raise BadRequest("JSON no válido") from None
        if not isinstance(d, dict):
            raise BadRequest("Se esperaba un objeto JSON")
        return d

    def send_response(self, code, message=None):
        self._answered = True
        super().send_response(code, message)

    def _guard(self, fn) -> None:
        """Ninguna petición se queda sin respuesta: lo mal escrito es un 400 y lo inesperado un 500 con su registro."""
        self._answered = False
        try:
            fn()
        except (BrokenPipeError, ConnectionResetError):   # el navegador cerró la conexión
            self.close_connection = True
        except BadRequest as e:
            self._err(400, str(e))
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.close_connection = True
            if not self._answered:
                self._err(500, "Error interno de Pizarra; el detalle está en el registro del servidor")

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def do_PUT(self):
        self._guard(self._put)

    def do_DELETE(self):
        self._guard(self._delete)

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _a_disco(self, dst: Path, length: int) -> bool:
        """El cuerpo de la petición a un archivo. Disco lleno o conexión cortada: no deja el trozo."""
        falta = length
        try:
            with dst.open("wb") as f:
                while falta > 0:
                    chunk = self.rfile.read(min(1 << 20, falta))
                    if not chunk:
                        break
                    f.write(chunk)
                    falta -= len(chunk)
        except OSError:
            dst.unlink(missing_ok=True)
            raise
        if falta > 0:
            dst.unlink(missing_ok=True)
        return falta == 0

    def _err(self, code, msg):
        body = msg.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _route(self):
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        return u, parts

    # --- API
    def _get(self):
        u, parts = self._route()
        if parts == ["api", "anotador"] and not PUBLIC_EDITION:
            return self._json(anotador_estado())
        if PUBLIC_EDITION and parts[:2] in (["api", "forecast"], ["api", "news"]):
            return self._err(404, "No disponible en esta edición")
        if len(parts) == 5 and parts[:2] == ["api", "matches"] and parts[3] == "export" and parts[4] in ("metrica", "sportscode"):
            # exportaciones estándar (tools/exportar.py): tracking Metrica para kloppy; cortes XML de Sportscode
            mid = parts[2]
            if not (ROOT / "output" / mid / "tracks.csv").exists():
                return self._err(404, "Partido no encontrado")
            from tools import exportar
            if parts[4] == "metrica":
                body, ctype, name = exportar.metrica(mid), "application/zip", f"pizarra_{mid}_tracking_metrica.zip"
            else:
                body, ctype, name = exportar.sportscode(mid), "application/xml", f"pizarra_{mid}_cortes_sportscode.xml"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.end_headers()
            self.wfile.write(body)
            return
        if parts == ["api", "escaneo"]:
            # etiquetado de recepciones (experimental, web/etiquetar.html): partidos con clips exportados
            base = DATA / "escaneo"
            return self._json(sorted(p.name for p in base.iterdir() if (p / "recepciones.json").exists()) if base.exists() else [])
        if len(parts) == 4 and parts[:2] == ["api", "escaneo"] and parts[3] == "labels":
            f = DATA / "escaneo" / Path(parts[2]).name / "labels.json"
            return self._json(json.loads(f.read_text()) if f.exists() else {})
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "guia":
            # calibración guiada: imagen sin jugadores (cámara fija) y capa de líneas detectadas
            from analytics import guia_calib
            m = next((x for x in load() if x["id"] == parts[2]), None)
            if m is None:
                return self._err(404, "Partido no encontrado")
            q = parse_qs(u.query)
            try:
                if "lineas" in q:      # ?lineas=fondo | ?lineas=<frame>
                    v = q["lineas"][0]
                    url = guia_calib.lineas(parts[2], None if v == "fondo" else int(v),
                                            (m.get("profile") or {}).get("line_color", "white"))
                    return self._json(dict(lineas=url))
                if "mejores" in q:
                    return self._json(dict(mejores=guia_calib.mejores(parts[2], line_color=(m.get("profile") or {}).get("line_color", "white"))))
                return self._json(guia_calib.guia(parts[2]))
            except (FileNotFoundError, ValueError) as e:
                return self._err(404, str(e))
        if parts == ["api", "cuaderno"]:
            return self._json(biblioteca.leer(biblioteca.CUADERNO))
        if parts == ["api", "diagnostico"]:
            return self._json({"text": diagnostico.texto(ROOT, load(), (ROOT / "VERSION").read_text().strip(),
                                                         "pública" if PUBLIC_EDITION else "completa", models_status())})
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "medidas":
            # lo mínimo para calibrar un partido cuyo campo no se reconoció: todavía no tiene web/data/<id>.json
            f = ROOT / "output" / Path(parts[2]).name / "meta.json"
            if not f.exists():
                return self._err(404, "Este partido todavía no se ha analizado")
            from analytics.profile import from_meta, landmarks
            meta = json.loads(f.read_text())
            return self._json(dict(meta=dict({k: meta.get(k) for k in ("fps", "frames", "width", "height", "profile")},
                                             landmarks=landmarks(from_meta(meta)))))
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "opciones":
            # opciones de pase (analytics/opciones_pase.py): qué había al soltar el balón; se guarda junto al análisis
            try:
                return self._json(opciones_pase_de(Path(parts[2]).name))
            except FileNotFoundError:
                return self._err(404, "Este partido todavía no se ha analizado")
            except (ValueError, KeyError) as e:      # CSV vacío o a medio escribir mientras se regenera (EmptyDataError es ValueError)
                return self._err(409, f"Las opciones de pase no están listas: {e}")
        if len(parts) == 3 and parts[:2] == ["api", "movimiento"]:
            return self._json(dict(reports=movement_reports(parts[2]), job=MOV_JOB))
        if parts == ["api", "version"]:
            rd = lambda f: (ROOT / f).read_text().strip() if (ROOT / f).exists() else None  # noqa: E731
            return self._json(dict(version=rd("VERSION"), build=rd(".version"), avisos=biblioteca.AVISOS))
        if parts == ["api", "models"]:
            from analytics import models_dl
            return self._json(dict(models_status(), download=dict(models_dl.JOB)))
        if parts == ["api", "dataset"]:
            return self._json(dataset.load())
        if parts[:2] == ["api", "forecast"]:
            from analytics import forecast_service
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            kind = q.get("kind", "club")
            if kind not in ("club", "intl"):
                return self._err(400, "Tipo no válido")
            try:
                fc = forecast_service.get(kind)
            except FileNotFoundError:
                return self._err(503, "Faltan los datos de resultados para el pronóstico")
            if parts[2:] == ["teams"]:
                return self._json(dict(kind=kind, teams=[dict(key=k, name=n) for k, n in fc.teams],
                                       data_until=str((fc.today - pd_timedelta_1()).date()),
                                       reliability=forecast_service.BACKTEST[kind]))
            home, away = q.get("home"), q.get("away")
            if not home or not away or home == away:
                return self._err(400, "Elige dos equipos distintos")
            def num(v):
                try:
                    return max(-300.0, min(300.0, float(v)))
                except (TypeError, ValueError):
                    return 0.0
            return self._json(fc.predict(home, away, q.get("neutral") in ("1", "true"),
                                         num(q.get("adj_home")), num(q.get("adj_away"))))
        if parts[:2] == ["api", "news"]:
            from analytics import forecast_service, news
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if parts[2:] == ["status"]:
                return self._json(NEWS_JOB)
            facts = news.load_facts()
            if q.get("team"):
                fc = forecast_service.get(q.get("kind", "club"))
                # los resultados son de competiciones masculinas: las bajas del equipo femenino no cuentan aquí
                facts = [f for f in facts if f.get("category") != "femenino" and fc.matches_team(q["team"], f.get("team", ""))]
            facts.sort(key=lambda f: f.get("date") or "", reverse=True)
            return self._json(dict(facts=facts, status=NEWS_JOB))
        if parts[:2] == ["api", "matches"]:
            matches = load()
            if len(parts) == 2:
                return self._json(matches)
            m = next((x for x in matches if x["id"] == parts[2]), None)
            if not m:
                return self._err(404, "Partido no encontrado")
            if parts[3:] == ["resumen"]:
                jug = (parse_qs(u.query).get("jugador") or [""])[0] or None
                if jug and not LABEL_RE.match(jug):
                    return self._err(400, "Jugador no válido")
                return self._json(dict(resumen_status(m["id"], jug), players=resumen_players(m["id"], m)))
            if parts[3:] == ["paquete"]:                  # el partido entero, para otro Mac (analytics/paquete.py)
                if m.get("status") != "ready" or m.get("demo"):
                    return self._err(409, "Solo se puede exportar un partido ya analizado")
                with paquete.Paquete(m, (ROOT / "VERSION").read_text().strip()) as p:
                    from urllib.parse import quote as _q
                    nombre = re.sub(r"[^\w .-]+", " ", m.get("title") or "partido").strip()[:80] or "partido"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Disposition", f"attachment; filename=\"partido.pizarra\"; filename*=UTF-8''{_q(nombre)}.pizarra")
                    self.send_header("Content-Length", str(p.tamano))
                    self.end_headers()
                    try:
                        p.enviar(self.wfile)
                    except OSError:                        # descarga cancelada: el navegador ve que faltan bytes
                        self.close_connection = True
                return
            if parts[3:] == ["report.pdf"]:
                team = (parse_qs(u.query).get("team") or [m.get("our") or "A"])[0]
                team = team if team in ("A", "B") else "A"
                try:
                    lang = "en" if parse_qs(u.query).get("lang") == ["en"] else "es"
                    pdf = report_pdf(m["id"], team, self.server.server_address[1], lang, parse_qs(u.query).get("breve") == ["1"])
                except Exception as e:  # noqa: BLE001
                    return self._err(503, str(e))
                tn = lambda k: ((m.get("teams") or {}).get(k) or {}).get("name") or k
                name = f"{'Report' if lang == 'en' else 'Informe'} {tn('A')} - {tn('B')}.pdf"
                from urllib.parse import quote as _q
                body = pdf.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition", f"attachment; filename=\"informe.pdf\"; filename*=UTF-8''{_q(name)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if len(parts) > 3:                            # ruta desconocida bajo un partido: no la ficha del partido
                return self._err(404, "No encontrado")
            # ¿hay narración? así la página no la pide a ciegas (un 404 en la consola por cada partido sin ella)
            return self._json(dict(m, commentary=(DATA / f"{m['id']}_commentary_en.json").exists()))
        return super().do_GET()

    def _put(self):
        u, parts = self._route()
        if parts == ["api", "anotador"] and not PUBLIC_EDITION:
            try:
                body = self._body()
                return self._json(anotador_guardar(body))
            except (ValueError, KeyError) as e:
                return self._err(400, str(e))
        if parts == ["api", "cuaderno"]:
            body = self._body()
            try:
                biblioteca.guardar_cuaderno(body)
            except ValueError as e:
                return self._err(400, str(e))
            return self._json({"ok": True})
        if parts[:2] == ["api", "dataset"] and len(parts) == 3:
            try:
                body = self._body()
            except json.JSONDecodeError:
                return self._err(400, "JSON no válido")
            it = dataset.update(parts[2], body.get("status"), body.get("H"))
            return self._json(it) if it else self._err(404, "Muestra no encontrada")
        if parts[:2] == ["api", "news"] and len(parts) == 3:
            from analytics import news
            try:
                body = self._body()
                f = news.set_status(parts[2], body.get("status"), body.get("importance"))
            except (json.JSONDecodeError, ValueError) as e:
                return self._err(400, str(e))
            return self._json(f) if f else self._err(404, "Hecho no encontrado")
        if parts[:2] != ["api", "matches"] or len(parts) != 3:
            return self._err(404, "No encontrado")
        try:
            body = self._body()
        except json.JSONDecodeError:
            return self._err(400, "JSON no válido")
        fields = {k: v for k, v in body.items() if k in EDITABLE}
        if isinstance(fields.get("teams"), dict):
            # Un color cambiado a mano deja de ser automático (el análisis ya no lo sobrescribe)
            old = next((x for x in load() if x["id"] == parts[2]), {}) or {}
            for k, t in fields["teams"].items():
                prev = (old.get("teams") or {}).get(k, {})
                if isinstance(t, dict) and t.get("color") and t.get("color") != prev.get("color"):
                    t["auto_color"] = False
                if isinstance(t, dict) and t.get("name") and t.get("name") != prev.get("name"):
                    t["auto_name"] = False               # nombre puesto a mano: el marcador ya no lo cambia
        if "result" in fields:                           # resultado final puesto a mano (retransmisión sin marcador)
            r = fields["result"]
            ok = isinstance(r, dict) and all(isinstance(r.get(k), int) and 0 <= r[k] <= 40 for k in ("A", "B"))
            fields["result"] = {"A": r["A"], "B": r["B"]} if ok else None
            fields["result_manual"] = bool(ok)
        if "players_ref" in fields:                      # recuadro de cada nombre puesto a mano: [f, x1, y1, x2, y2]
            r = fields["players_ref"]
            fields["players_ref"] = {str(k)[:12]: [int(x) for x in v] for k, v in (r.items() if isinstance(r, dict) else [])
                                     if isinstance(v, list) and len(v) == 5 and all(isinstance(x, (int, float)) for x in v)}
        if "profile" in fields:                          # perfil del partido: medidas, formato y categoría
            fields["profile"] = profile_normalize(fields["profile"])
        if "context" in fields:                          # contexto del partido: validado y limpio (analytics/context.py)
            from analytics.context import normalize
            fields["context"] = normalize(fields["context"])
        if "players_lost" in fields:                     # la web solo puede dar por vistos los nombres apartados
            fields["players_lost"] = {}
        if "teams_checked" in fields:
            fields["teams_checked"] = fields["teams_checked"] is True
        m = update(parts[2], **fields)
        if m and "track_roles" in fields:
            run_pista_luego(parts[2])
        if m and fields.keys() & {"track_roles", "teams_checked"}:
            m = recontar_posesion(parts[2]) or m
        return self._json(m) if m else self._err(404, "Partido no encontrado")

    def _post(self):
        u, parts = self._route()
        if PUBLIC_EDITION and parts[:2] in (["api", "forecast"], ["api", "news"]):
            return self._err(404, "No disponible en esta edición")
        if parts[:2] == ["api", "matches"] and len(parts) == 4 and parts[3] == "official" and PUBLIC_EDITION:
            return self._err(404, "No disponible en esta edición")
        if parts[:2] == ["api", "matches"] and len(parts) == 4 and parts[3] == "official":
            res = try_official(parts[2], export=True)
            return self._err(422, res["error"]) if "error" in res else self._json(res)
        if parts == ["api", "ask"]:
            from analytics import ask
            try:
                body = self._body()
            except json.JSONDecodeError:
                return self._err(400, "JSON no válido")
            m = next((x for x in load() if x["id"] == body.get("id")), None)
            q = str(body.get("q") or "").strip()[:300]
            if not m or not q:
                return self._err(400, "Falta el partido o la pregunta")
            teams = {k: (m.get("teams") or {}).get(k, {}).get("name") or k for k in "AB"}
            return self._json(ask.translate(q, teams, m.get("our") or "A"))
        if parts == ["api", "movimiento"]:
            # análisis del movimiento (experimental): un tramo corto de un partido de la biblioteca
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                mid, start, end = str(body.get("id") or ""), float(body.get("start")), float(body.get("end"))
                track = int(body["track"]) if body.get("track") not in (None, "") else None
                box = [float(v) for v in body["box"]] if body.get("box") else None
                if not math.isfinite(start) or not math.isfinite(end):
                    raise ValueError
            except (json.JSONDecodeError, TypeError, ValueError, KeyError):
                return self._err(400, "Faltan el partido, el inicio o el final")
            if not any(x["id"] == mid for x in load()) or not video_of(mid).exists():
                return self._err(404, "Partido o vídeo no encontrado")
            if not (0 <= start < end) or end - start > MOV_MAX_S:
                return self._err(400, f"Elige un tramo de hasta {MOV_MAX_S:.0f} s")
            if box is not None and (len(box) != 4 or not all(math.isfinite(v) and v >= 0 for v in box)
                                    or box[2] <= box[0] or box[3] <= box[1]):
                return self._err(400, "El recuadro del jugador no es válido")
            if track is not None and not (ROOT / "output" / mid / "detections.csv").exists():
                return self._err(409, "Este partido no tiene las detecciones para seguir a ese jugador")
            if not models_status_item("movimiento"):
                return self._err(409, "Faltan los modelos del análisis del movimiento")
            with MOV_LOCK:
                if MOV_JOB.get("running"):
                    return self._err(409, "Ya hay un análisis del movimiento en marcha")
                MOV_JOB.update(running=True, id=mid, name=None, error=None, log=None)
            threading.Thread(target=run_movement, args=(mid, start, end, track, box), daemon=True).start()
            return self._json(MOV_JOB, 202)
        if parts == ["api", "news", "update"]:
            if NEWS_JOB.get("running"):
                return self._json(NEWS_JOB, 202)
            threading.Thread(target=run_news_update, daemon=True).start()
            return self._json(dict(NEWS_JOB, running=True), 202)
        if parts == ["api", "dataset", "propagate"]:
            clip = parse_qs(u.query).get("clip", [""])[0]
            return self._json({"updated": dataset.propagate(clip)})
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "resumen":
            mid = parts[2]
            if not (ROOT / "output" / mid / "meta.json").exists():
                return self._err(404, "Partido no encontrado")
            try:
                body = self._body()
            except json.JSONDecodeError:
                return self._err(400, "JSON no válido")
            jug = body.get("jugador") or None
            if jug and not LABEL_RE.match(str(jug)):
                return self._err(400, "Jugador no válido")
            try:
                dur = int(body.get("duracion") or 90)
            except (TypeError, ValueError):
                return self._err(400, "Duración no válida")
            if dur not in (60, 90, 120):
                return self._err(400, "Duración no válida")
            args = ["--duracion", str(dur)] + (["--jugador", jug] if jug else []) + (["--tactico"] if body.get("tactico") else [])
            if body.get("lista"):                        # solo enseñar las jugadas elegidas, sin montar
                r = subprocess.run([PY, "tools/resumen_auto.py", mid, *args, "--lista"], cwd=ROOT,
                                   capture_output=True, text=True, timeout=120)
                if r.returncode:
                    return self._err(422, (r.stderr or r.stdout).strip().splitlines()[-1][:300] if (r.stderr or r.stdout).strip() else "error")
                return self._json(dict(lines=r.stdout.strip().splitlines()))
            key = f"{mid}|{jug or ''}"
            if RESUMEN_JOBS.get(key, {}).get("state") == "generando":
                return self._err(409, "Ya se está generando este resumen")
            RESUMEN_JOBS[key] = dict(state="generando", progress=0.0, log=[], error=None, started=time.time())
            threading.Thread(target=run_resumen, args=(mid, jug, args), daemon=True).start()
            return self._json(resumen_status(mid, jug), 202)
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "cancel":
            m = next((x for x in load() if x["id"] == parts[2]), None)
            if m is None:
                return self._err(404, "Partido no encontrado")
            if not cancel_job(parts[2]):
                return self._err(409, "Este partido no se está procesando")
            return self._json({"cancelled": parts[2]}, 202)
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "reanalyze":
            # volver a analizar desde el vídeo original (p. ej. tras cambiar el campo o el formato del partido)
            mid = parts[2]
            m = next((x for x in load() if x["id"] == mid), None)
            if m is None or m.get("demo"):
                return self._err(404, "Partido no encontrado")
            if m.get("status") in ("queued", "processing"):
                return self._err(409, "El partido ya se está procesando")
            if not any(UPLOADS.glob(f"{mid}.orig*")):
                return self._err(409, "No está el vídeo original para volver a analizarlo")
            if m.get("status") != "error" or m.get("cancelled"):   # tras un fallo, seguir donde iba; si no, de cero
                shutil.rmtree(avance_de(mid), ignore_errors=True)
            # tras el aviso de plano cercano, volver a pedirlo es decir «analízalo de todas formas»
            m = update(mid, status="queued", stage=None, progress=0.0, error=None, needs_calibration=False,
                       analysis_error=None, cancelled=False, too_close=False,
                       framing_ok=bool(m.get("framing_ok") or m.get("too_close")))
            jobs.put(("analyze", mid))
            return self._json(m, 202)
        if parts[:3] == ["api", "models", "download"] and len(parts) == 4:
            # descarga de modelos con un clic desde las Releases de GitHub (analytics/models_dl.py)
            from analytics import models_dl
            group = parts[3]
            if group not in models_dl.manifest()["groups"]:
                return self._err(404, "Grupo de modelos desconocido")
            if not models_dl.start(group, os.environ.get("PIZARRA_MODELS_URL")):
                return self._err(409, "Ya hay una descarga en marcha")
            return self._json(dict(models_dl.JOB), 202)
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "report":
            # informe anónimo de calidad: al servidor del proyecto si está configurado (edition.json
            # «report_endpoint»); si no, correo listo para enviar a la dirección de contacto configurada
            # (edition.json «contact» o PIZARRA_CONTACT); sin ninguna de las dos, archivo en Descargas
            mid = parts[2]
            if not (ROOT / "output" / mid / "meta.json").exists():
                return self._err(404, "Partido no encontrado")
            from tools.bench_report import build as _bench
            rep = _bench(mid)
            rep["report_id"] = secrets.token_hex(6)
            return self._json(send_report(rep))
        if len(parts) == 4 and parts[:2] == ["api", "escaneo"] and parts[3] == "labels":
            d_ = DATA / "escaneo" / Path(parts[2]).name
            if not (d_ / "recepciones.json").exists():
                return self._err(404, "No hay recepciones exportadas para ese partido")
            lab = self._body()
            (d_ / "labels.json").write_text(json.dumps(lab, ensure_ascii=False))
            return self._json(dict(ok=True, n=len(lab)))
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "fixhint":
            # pista para las correcciones de 1 minuto: parecido de los dos recortes (analytics/fixhint.py)
            body = self._body()
            pairs = (body.get("pairs") or [])[:30]
            video = video_of(parts[2])
            if not video.exists():
                return self._err(404, "Vídeo no encontrado")
            try:
                from analytics import fixhint
                return self._json(dict(scores=fixhint.scores(video, pairs)))
            except Exception as e:  # noqa: BLE001
                return self._err(500, f"No se pudo calcular la pista: {e}"[:200])
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "gps":
            # comparar un jugador con su GPS (GPX/TCX del reloj o chaleco), en este Mac (tools/gps_compare.py)
            mid = parts[2]
            if not (ROOT / "output" / mid / "tracks.csv").exists():
                return self._err(404, "Partido no encontrado")
            body = self._body()
            import tempfile
            from tools import gps_compare
            suffix = ".tcx" if str(body.get("filename", "")).lower().endswith(".tcx") else ".gpx"
            with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as fh:
                fh.write(body.get("text") or "")
            try:
                res = gps_compare.compare(mid, str(body.get("player") or ""), Path(fh.name), body.get("start") or None)
            except SystemExit as e:
                return self._err(400, str(e))
            except Exception:  # noqa: BLE001
                return self._err(400, "No se pudo leer el archivo: tiene que ser el GPX o TCX de la sesión")
            finally:
                Path(fh.name).unlink(missing_ok=True)
            return self._json(dict(result=res, text=gps_compare.explain(res)))
        if parts == ["api", "federated"]:
            # evaluación federada (experimental): modelos probados con los puntos marcados a mano en este Mac
            r = subprocess.run([PY, "-W", "ignore", "tools/federated_eval.py"], cwd=ROOT, capture_output=True, text=True,
                               timeout=1800)
            try:
                rep = json.loads(r.stdout[r.stdout.index("{"):])
            except ValueError:
                return self._err(500, "No se pudo hacer la prueba")
            return self._json(rep)
        if parts == ["api", "report", "send"]:
            rep = self._body()
            if rep.get("kind") not in ("federated_eval", "gps_eval"):
                return self._err(400, "Informe no válido")
            return self._json(send_report(rep))
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "share":
            # «Compartir para mejorar Pizarra»: paquete anónimo en Descargas (tools/share_contribution.py)
            body = self._body()
            if body.get("accepted") is not True:
                return self._err(400, "Hay que aceptar el acuerdo de aportación de datos")
            mid = parts[2]
            if not (DATA / f"{mid}.json").exists():
                return self._err(404, "Partido no encontrado")
            r = subprocess.run([PY, "-W", "ignore", "tools/share_contribution.py", mid], cwd=ROOT, capture_output=True,
                               text=True, timeout=600)
            path = (r.stdout.strip().splitlines() or [""])[-1]
            if r.returncode != 0 or not path.endswith(".zip"):
                return self._err(500, "No se pudo preparar el paquete")
            subprocess.run(["open", "-R", path])                 # enseñarlo en el Finder
            return self._json(dict(ok=True, path=path, name=Path(path).name))
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "numbers":
            # leer los dorsales con el modelo de visión local: nombres encima de los jugadores sin alineación oficial
            mid = parts[2]
            m = next((x for x in load() if x["id"] == mid), None)
            if m is None:
                return self._err(404, "Partido no encontrado")
            if not NUMBERS_PY.exists():
                return self._err(501, "Falta el modelo de visión (.venv-vlm): ver SETUP.md")
            with ENCOLAR:                                  # comprobar, marcar y encolar de una vez (dos pestañas)
                m = next((x for x in load() if x["id"] == mid), None)
                if m.get("status") != "ready":
                    return self._err(409, "El partido todavía se está procesando")
                m = update(mid, status="processing", stage="numbers", step="Leyendo dorsales", progress=0.0,
                           numbers_error=None)
                jobs.put(("numbers", mid))
            return self._json(m, 202)
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "metrics":
            mid = parts[2]
            with ENCOLAR:
                m = next((x for x in load() if x["id"] == mid), None)
                if m is None:
                    return self._err(404, "Partido no encontrado")
                if m.get("status") != "ready":
                    return self._err(409, "El partido todavía se está procesando")
                if not (ROOT / "output" / mid / "detections.csv").exists():
                    return self._err(409, "Este partido no guarda las detecciones: hay que volver a analizarlo")
                m = update(mid, status="processing", stage="metrics", step="Actualizando las cifras", progress=0.0)
                jobs.put(("metrics", mid))
            return self._json(m, 202)
        if len(parts) == 4 and parts[:2] == ["api", "matches"] and parts[3] == "recalibrate":
            mid = parts[2]
            m = next((x for x in load() if x["id"] == mid), None)
            if m is None:
                return self._err(404, "Partido no encontrado")
            with ENCOLAR:                                  # comprobar, marcar y encolar de una vez (dos pestañas)
                m = next((x for x in load() if x["id"] == mid), None)
                if m.get("status") != "ready" and not (m.get("status") == "error" and m.get("needs_calibration")):
                    return self._err(409, "El partido todavía se está procesando")
                if puntos_marcados(m) < 4:
                    return self._err(400, "Hacen falta al menos 4 puntos marcados en total")
                m = update(mid, status="processing", stage="calibrate", progress=0.0, calib_error=None)
                jobs.put(("recalibrate", mid))
            return self._json(m, 202)
        if parts == ["api", "paquete"]:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0:
                return self._err(400, "Falta el archivo")
            if shutil.disk_usage(ROOT).free < 2 * length + MIN_FREE_B:
                self.close_connection = True
                return self._err(507, f"No hay espacio en el disco: hacen falta {(2 * length + MIN_FREE_B) / 1e9:.1f} GB")
            UPLOADS.mkdir(exist_ok=True)
            f = UPLOADS / f".{secrets.token_hex(6)}.pizarra"
            try:
                if not self._a_disco(f, length):
                    return self._err(400, "Subida incompleta")
                return self._json(paquete.importar(f), 201)
            except paquete.NoValido as e:
                return self._err(400, str(e))
            except FileExistsError as e:
                return self._err(409, str(e))
            finally:
                f.unlink(missing_ok=True)
        if parts != ["api", "matches"]:
            return self._err(404, "No encontrado")
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            return self._err(400, "Falta el vídeo")
        # un partido en varios archivos llega seguido en la misma subida: filename repetido y sizes=bytes,bytes…
        nombres = parse_qs(u.query).get("filename") or ["video.mp4"]
        name = nombres[0]
        exts = [Path(n).suffix.lower() or ".mp4" for n in nombres]
        if any(e not in {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"} for e in exts):
            return self._err(400, "Formato de vídeo no soportado")
        try:
            sizes = [int(x) for x in q["sizes"].split(",")] if "sizes" in q else [length]
            segunda = int(q.get("second") or 0)            # en qué archivo empieza la 2.ª parte (2, 3…); 0 = no se sabe
        except ValueError:
            return self._err(400, "Subida no válida")
        if len(sizes) != len(nombres) or len(sizes) > 12 or min(sizes) <= 0 or sum(sizes) != length or not (segunda == 0 or 2 <= segunda <= len(sizes)):
            return self._err(400, "Subida no válida")
        mid = datetime.now().strftime("p%Y%m%d_%H%M%S_") + secrets.token_hex(2)
        UPLOADS.mkdir(exist_ok=True)
        # el original, su copia para el navegador (hasta otro tanto) y los datos del análisis
        need, free = (2 if len(sizes) == 1 else 3) * length + MIN_FREE_B, shutil.disk_usage(UPLOADS).free
        if free < need:
            self.close_connection = True                  # no se lee el vídeo: la conexión no se puede reutilizar
            return self._err(507, f"No hay espacio en el disco: hacen falta {need / 1e9:.1f} GB y quedan {free / 1e9:.1f} GB")
        puestos: list[Path] = []
        try:
            for n, (e, tam) in enumerate(zip(exts, sizes), 1):
                puestos.append(UPLOADS / (f"{mid}.orig{e}" if n == 1 else f"{mid}.orig.{n}{e}"))
                if not self._a_disco(puestos[-1], tam):
                    raise EOFError
        except (EOFError, OSError) as e:
            for p in puestos:
                p.unlink(missing_ok=True)
            if isinstance(e, OSError):
                raise
            return self._err(400, "Subida incompleta")

        def team(k, default_color):
            return {"name": q.get(f"team{k}", "").strip() or ("Equipación clara" if k == "A" else "Equipación oscura"),
                    "color": q.get(f"color{k}", default_color)}
        m = dict(id=mid, demo=False, title=q.get("title", "").strip() or Path(name).stem,
                 competition=q.get("competition", "").strip(), matchday=int(q["matchday"]) if q.get("matchday", "").isdigit() else None,
                 date=q.get("date") or None, venue=q.get("venue", "").strip(),
                 credit=q.get("credit", "").strip(),
                 permission=datetime.now().isoformat(timespec="seconds") if q.get("permission") == "1" else None,   # dijo que tiene permiso para grabar
                 teams={"A": team("A", "#3b82f6"), "B": team("B", "#ef4444")},
                 our=q.get("our", "A") if q.get("our") in ("A", "B") else "A", players={},
                 profile=profile_normalize({k: q.get(k) for k in ("format", "age_group", "length", "width")
                                            if q.get(k) not in (None, "")}),
                 created=datetime.now().isoformat(timespec="seconds"), filename=name,
                 status="queued", stage=None, progress=0.0)
        if len(nombres) > 1:
            m["parts"] = [dict(name=x[:120], half=2 if segunda and n >= segunda else 1) for n, x in enumerate(nombres, 1)]
        try:
            with biblioteca.editar() as matches:
                matches.append(m)
        except Exception:                                  # sin partido en la biblioteca, el vídeo no se queda huérfano
            for p in puestos:
                p.unlink(missing_ok=True)
            raise
        jobs.put(("analyze", mid))
        return self._json(m, 201)

    def _delete(self):
        u, parts = self._route()
        if parts[:2] != ["api", "matches"] or len(parts) != 3:
            return self._err(404, "No encontrado")
        mid = parts[2]
        with biblioteca.editar() as matches:
            m = next((x for x in matches if x["id"] == mid), None)
            if m is None:
                return self._err(404, "Partido no encontrado")
            if m.get("demo"):
                return self._err(403, "Los clips de demostración no se pueden borrar")
            if m.get("status") in ("queued", "processing"):
                return self._err(409, "El partido se está procesando: cancela el análisis y bórralo después")
            matches.remove(m)
        # todo lo del partido: también la copia comprimida (.json.gz) y los registros de calibración y dorsales
        otros = {m2["id"] for m2 in matches}              # «<id>_demo» puede ser otro partido: no se toca
        suyo = lambda p: not any(p.name.startswith((f"{o}.", f"{o}_")) for o in otros if o.startswith(mid))  # noqa: E731
        for p in [*UPLOADS.glob(f"{mid}.*"), *DATA.glob(f"{mid}.*"), *DATA.glob(f"{mid}_*"),
                  *(ROOT / "output").glob(f"{mid}.*"), *(ANOTADOR / "respuestas").glob(f"{mid}__*.json")]:
            if suyo(p) and not p.is_dir():
                p.unlink(missing_ok=True)
        shutil.rmtree(DATA / "escaneo" / mid, ignore_errors=True)
        shutil.rmtree(ROOT / "output" / mid, ignore_errors=True)
        shutil.rmtree(PREVIO / mid, ignore_errors=True)
        shutil.rmtree(avance_de(mid), ignore_errors=True)
        dataset.remove_clip(mid)
        biblioteca.borrar_del_cuaderno(mid)
        return self._json({"deleted": mid})

    # --- estáticos con Range
    def translate_path(self, path):
        # /resumen/<id>/resumen[_A07].mp4 -> output/<id>/… (los resúmenes se montan fuera de web/)
        p = urlparse(path).path.split("/")
        if len(p) == 4 and p[1] == "resumen" and re.match(r"^[\w-]+$", p[2]) and re.match(r"^resumen(_[AB]\d{1,3})?\.mp4$", p[3]):
            return str(ROOT / "output" / p[2] / p[3])
        return super().translate_path(path)

    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        # datos de partidos comprimidos: un JSON de partido entero pesa decenas de MB y comprime 5-8 veces
        if (not rng and path.endswith(".json") and os.path.isfile(path) and os.path.getsize(path) > 256 * 1024
                and "gzip" in (self.headers.get("Accept-Encoding") or "")):
            gz = path + ".gz"
            if not os.path.isfile(gz) or os.path.getmtime(gz) < os.path.getmtime(path):
                import gzip
                tmp = gz + ".tmp"
                with open(path, "rb") as fi, gzip.open(tmp, "wb", compresslevel=6) as fo:
                    shutil.copyfileobj(fi, fo, 1 << 20)
                os.replace(tmp, gz)
            f = open(gz, "rb")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(os.path.getsize(gz)))
            self.end_headers()
            return f
        if not rng or not os.path.isfile(path):
            return super().send_head()
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        size = os.path.getsize(path)
        if not m or not (m.group(1) or m.group(2)):       # rango que no se entiende: el archivo entero (RFC 9110)
            return super().send_head()
        if m.group(1):
            start, end = int(m.group(1)), min(int(m.group(2) or size - 1), size - 1)
        else:                                             # «-500»: los últimos 500 bytes
            start, end = max(0, size - int(m.group(2))), size - 1
        if start >= size or end < start:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        f = open(path, "rb")
        f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self._remaining = end - start + 1
        return f

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        try:
            while remaining > 0:
                chunk = source.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                outputfile.write(chunk)
                remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        self._remaining = None

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def resume_pending() -> None:
    """Al arrancar, vuelve a encolar los partidos que quedaron a medias."""
    for m in load():
        if m.get("status") in ("queued", "processing"):
            if m.get("stage") in ("calibrate", "recompute"):
                _calibracion_fallida(m["id"], "Calibración interrumpida")
            elif m.get("stage") == "metrics":
                _analisis_fallido(m["id"], "Actualización de cifras interrumpida")
            elif m.get("stage") == "numbers":                # lo leído ya está guardado (caché): se puede seguir
                update(m["id"], status="ready", stage=None, step=None, progress=1.0,
                       numbers_error="Lectura de dorsales interrumpida; vuelve a lanzarla para seguir")
            elif any(UPLOADS.glob(f"{m['id']}.orig*")):
                update(m["id"], status="queued", progress=0.0, stage=None)
                jobs.put(("analyze", m["id"]))
            else:
                update(m["id"], status="error", error="Vídeo original no encontrado")


def recontar_posesion(mid: str) -> dict | None:
    """La posesión de la biblioteca, con las correcciones de equipos puestas: la misma que el análisis y el informe."""
    f, m = DATA / f"{mid}.json", next((x for x in load() if x["id"] == mid), None)
    if not m or not f.exists():
        return None
    try:
        return update(mid, **posesion.de_archivo(f, m))
    except (OSError, ValueError, KeyError) as e:
        print(f"posesión de {mid}: {e}", flush=True)
        return None


def poner_al_dia() -> None:
    """Partidos analizados con versiones anteriores: sin cobertura de la posesión, o con un reparto de unos segundos."""
    for m in load():
        if m.get("status") == "ready" and (
                "possession_share" not in m or m.get("possession") and m["possession_share"] < posesion.REPARTO_MIN):
            recontar_posesion(m["id"])


def copia_diaria() -> None:
    while True:
        try:
            biblioteca.copiar()
        except Exception as e:  # noqa: BLE001
            print(f"copia de seguridad: {e}", flush=True)
        time.sleep(6 * 3600)


class Servidor(ThreadingHTTPServer):
    # conexiones en espera: con las 5 de Python, una página que pide muchos archivos a la vez perdía alguno y salía rota
    request_queue_size = 128


if __name__ == "__main__":
    from analytics.media import ensure_on_path
    ensure_on_path()                                      # ffmpeg de la app si el Mac no tiene uno
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8795
    DATA.mkdir(parents=True, exist_ok=True); (ROOT / "output").mkdir(exist_ok=True)
    cerrojo = unica()
    if cerrojo is None:
        sys.exit("Pizarra ya está abierta con estos partidos. Cierra la otra antes de abrir esta.")
    try:
        srv = Servidor(("127.0.0.1", port), Handler)      # antes de tocar la cola: sin puerto no hay que empezar nada
    except OSError:
        sys.exit(f"El puerto {port} lo usa otro programa. Prueba con: serve.py {port + 1}")
    parar_huerfano()
    resume_pending()                                      # antes que la cola: restaura lo que quedó a medias
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=copia_diaria, daemon=True).start()
    threading.Thread(target=poner_al_dia, daemon=True).start()
    print(f"Pizarra en http://localhost:{port}")
    srv.serve_forever()
