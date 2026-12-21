"""Pizarra como aplicación de escritorio del Mac: ventana propia (WebKit del sistema, pywebview) con el servidor
local dentro. Todo se queda en el ordenador: vídeos, análisis e informes.

Al abrir: si el servidor de Pizarra ya está en marcha en el puerto, se usa; si no, se arranca y se cierra con la
ventana, salvo que haya un análisis a medias (sigue en segundo plano hasta terminar). Registro en
~/Library/Logs/Pizarra/servidor.log.

Uso: .venv/bin/python desktop/pizarra_app.py   (o abrir Pizarra.app, que hace lo mismo)
"""
from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = int(os.environ.get("PIZARRA_PORT", "8795"))
URL = f"http://127.0.0.1:{PORT}/"
LOG_DIR = Path.home() / "Library" / "Logs" / "Pizarra"


def running() -> bool:
    """¿Responde ya un servidor de Pizarra en el puerto?"""
    try:
        with urllib.request.urlopen(URL + "api/matches", timeout=1.5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def busy() -> bool:
    """¿Hay algún partido analizándose, en cola o leyendo dorsales?"""
    import json
    try:
        with urllib.request.urlopen(URL + "api/matches", timeout=2) as r:
            ms = json.loads(r.read())
        return any(m.get("status") in ("queued", "processing") for m in (ms if isinstance(ms, list) else []))
    except Exception:  # noqa: BLE001
        return False


def port_busy() -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def salir(texto: str) -> None:
    """No se puede abrir: se dice en una ventana. Al abrir la app con doble clic, un mensaje en la terminal no lo ve nadie."""
    if not os.environ.get("PIZARRA_SELFTEST"):
        subprocess.run(["osascript", "-e", "on run a", "-e", 'display alert "Pizarra no se ha podido abrir" message (item 1 of a) as critical',
                        "-e", "end run", "--", texto], capture_output=True)
    sys.exit(texto)


def start_server() -> subprocess.Popen:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = (LOG_DIR / "servidor.log").open("a")
    log.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n"); log.flush()
    return subprocess.Popen([sys.executable, "-W", "ignore", str(ROOT / "serve.py"), str(PORT)], cwd=ROOT,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def brand() -> None:
    """Que el Dock y la barra de menús digan «Pizarra» con su icono (el proceso es el Python del proyecto)."""
    try:
        from AppKit import NSApplication, NSImage
        from Foundation import NSBundle
        info = NSBundle.mainBundle().localizedInfoDictionary() or NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = "Pizarra"
        icon = NSImage.alloc().initWithContentsOfFile_(str(ROOT / "assets" / "logo512.png"))
        if icon is not None:
            NSApplication.sharedApplication().setApplicationIconImage_(icon)
    except Exception:  # noqa: BLE001
        pass


def _poll(window, expr: str, timeout: float = 20.0):
    """Evalúa una expresión JS (síncrona) hasta que devuelva algo verdadero o se acabe el tiempo."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            v = window.evaluate_js(expr)
        except Exception:  # noqa: BLE001
            v = None
        if v:
            return v
        time.sleep(0.4)
    return None


def selftest(window, mid: str, out: Path) -> None:
    """Recorre la app dentro de su ventana y guarda el resultado (PIZARRA_SELFTEST=archivo.json)."""
    import json
    res = {}
    try:
        window.load_url(URL)
        res["biblioteca"] = {"partidos": _poll(window, "document.querySelectorAll('.card.match').length"),
                             "subir": _poll(window, "!!document.getElementById('file')", 3)}
        window.load_url(f"{URL}partido.html?id={mid}")
        res["partido"] = {"tracks": _poll(window, "(typeof state !== 'undefined' && state.data) ? state.data.tracks.length : 0", 40)}
        window.evaluate_js("(() => { const v = document.querySelector('video'); v.muted = true; v.currentTime = 30; })()")
        res["partido"]["video_listo"] = _poll(window, "document.querySelector('video').readyState >= 2", 15)
        res["partido"]["dibujo"] = _poll(window, "(state.data.boxes[state.frame] || []).length", 5)
        window.load_url(f"{URL}informe.html?id={mid}")
        res["informe"] = {"boton_pdf": _poll(window, "!!document.getElementById('pdfBtn')", 20),
                          "api_app": _poll(window, "!!(window.pywebview && window.pywebview.api && window.pywebview.api.save_pdf)", 10)}
        res["informe"]["texto"] = _poll(window, "document.body.innerText.length > 2000 ? document.body.innerText.length : 0", 20)
        # botón real del informe → Api.save_pdf → Descargas
        before = set((Path.home() / "Downloads").glob("Informe *.pdf"))
        window.evaluate_js("document.getElementById('pdfBtn').click()")
        t0 = time.time(); new = set()
        while time.time() - t0 < 120 and not new:
            time.sleep(1); new = set((Path.home() / "Downloads").glob("Informe *.pdf")) - before
        res["pdf_boton"] = {"archivo": [x.name for x in new], "bytes": [x.stat().st_size for x in new]}
        for x in new:
            x.unlink()
        # enlace de fuera: no debe navegar dentro de la app
        window.evaluate_js("(() => { const a = document.createElement('a'); a.href = 'https://example.com/'; a.id = 'zzExt'; "
                           "document.body.appendChild(a); a.click(); })()")
        time.sleep(1.5)
        res["enlace_externo"] = {"sigue_en_la_app": _poll(window, "location.host === '127.0.0.1:%d'" % PORT, 3),
                                 "abierto_fuera": Api.opened[-1:] }
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    window.destroy()


class Api:
    """Funciones del Mac que la web llama desde la app (window.pywebview.api)."""
    opened: list = []                                          # enlaces de fuera abiertos (para la prueba)
    quiet = bool(os.environ.get("PIZARRA_SELFTEST"))           # en la prueba, sin abrir Finder ni navegador

    def save_pdf(self, mid: str, team: str, filename: str, reveal: bool = True, lang: str = "es", breve: bool = False) -> dict:
        """Genera el informe en PDF con el servidor y lo guarda en Descargas (en la ventana de la app, la descarga
        de un blob desde la página no hace nada)."""
        import re
        safe = re.sub(r'[\\/:*?"<>|]+', " ", filename).strip() or "Informe.pdf"
        dest = Path.home() / "Downloads" / safe
        try:
            with urllib.request.urlopen(f"{URL}api/matches/{urllib.parse.quote(mid)}/report.pdf?team={team}&lang={lang}{'&breve=1' if breve else ''}",
                                        timeout=180) as r:
                dest.write_bytes(r.read())
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)[:200]}
        if reveal and not self.quiet:
            subprocess.run(["open", "-R", str(dest)])           # enseñarlo en el Finder
        return {"ok": True, "path": str(dest), "bytes": dest.stat().st_size}

    def save_file(self, url_path: str, filename: str) -> dict:
        """Guarda en Descargas cualquier archivo del servidor (clips, datos)."""
        dest = Path.home() / "Downloads" / Path(filename).name
        tmp = dest.with_name(f".{dest.name}.descarga")
        try:                                                  # un partido exportado son varios GB: por trozos, y con su nombre solo si llega entero
            with urllib.request.urlopen(URL + url_path.lstrip("/"), timeout=600) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                falta = int(r.headers.get("Content-Length") or 0) - f.tell()
            if falta > 0:
                raise OSError("la descarga se ha cortado")
            tmp.replace(dest)
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            return {"ok": False, "error": str(e)[:200]}
        subprocess.run(["open", "-R", str(dest)])
        return {"ok": True, "path": str(dest)}

    def save_text(self, filename: str, text: str) -> dict:
        """Guarda en Descargas un archivo generado en la página (exportaciones CSV/JSON): en la ventana de la app, la
        descarga de un blob no hace nada."""
        dest = Path.home() / "Downloads" / Path(filename).name
        try:
            dest.write_text(text, encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)[:200]}
        if not self.quiet:
            subprocess.run(["open", "-R", str(dest)])
        return {"ok": True, "path": str(dest)}

    def open_external(self, url: str) -> None:
        """Enlaces de fuera (créditos, ayuda) en el navegador del sistema, no dentro de la app."""
        if url.startswith("mailto:"):                              # informe anónimo: abrir Mail con el correo listo
            Api.opened.append("mailto")
            if not self.quiet:
                subprocess.run(["open", url])
            return
        if url.startswith(("http://", "https://")) and not url.startswith(URL):
            Api.opened.append(url)
            if not self.quiet:
                subprocess.run(["open", url])


def main() -> None:
    import webview
    brand()

    proc = None
    if not running():
        if port_busy():
            salir(f"Otro programa está usando lo que Pizarra necesita (puerto {PORT}). Reinicia el Mac y vuelve a abrirla.")
        proc = start_server()
        for _ in range(100):                                  # hasta 20 s (primer arranque: imports pesados)
            if running():
                break
            if proc.poll() is not None:
                try:
                    fin = (LOG_DIR / "servidor.log").read_text().strip().splitlines()[-1][:300]
                except (OSError, IndexError):
                    fin = ""
                salir(f"{fin}\n\nEl detalle está en {LOG_DIR / 'servidor.log'}".strip())
            time.sleep(0.2)
    window = webview.create_window("Pizarra", URL, width=1440, height=900, min_size=(1000, 680),
                                   text_select=True, js_api=Api())

    def on_closed():
        if proc is None or proc.poll() is not None:
            return
        if busy():                                            # un análisis a medias: que termine en segundo plano
            return
        os.killpg(proc.pid, signal.SIGTERM)
    window.events.closed += on_closed
    # descargas (informe PDF, clips) a ~/Downloads
    webview.settings["ALLOW_DOWNLOADS"] = True
    test_out = os.environ.get("PIZARRA_SELFTEST")
    args = (selftest, (window, os.environ.get("PIZARRA_SELFTEST_ID", "p20261121_144113_c438"), Path(test_out))) \
        if test_out else (None, ())
    webview.start(args[0], args[1] if test_out else None, private_mode=False,
                  storage_path=str(Path.home() / "Library" / "Application Support" / "Pizarra"))


if __name__ == "__main__":
    main()
