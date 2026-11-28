"""Calidad de "Pregúntale al partido": pregunta -> filtro, frente a filtros correctos definidos a mano.
Equipos de prueba: A = Inglaterra (nuestro equipo), B = Japón.
Uso: .venv/bin/python tests/eval_ask.py [ollama|claves|inkling]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics import ask, news  # noqa: E402

CASES = [  # pregunta, fuente, tipos, equipo (None = cualquiera vale si no se dice), extras esperados
    ("dame todos los ataques recibidos en transición", "fases", ["transicion_ofensiva"], "B", {}),
    ("dame el tiempo en ataque estático", "fases", ["ataque_estatico"], None, {"metrica": "tiempo_total"}),
    ("¿cuántas transiciones nuestras acabaron en el área?", "fases", ["transicion_ofensiva"], "A", {"metrica": "conteo", "resultados": ["area"]}),
    ("pérdidas de Japón en la segunda parte", "eventos", ["turnover"], "B", {"desde_min": 45}),
    ("momentos en los que no presionamos tras perder el balón", "momentos", ["sin_presion"], "A", {}),
    ("huecos entre centrales del rival", "momentos", ["hueco_centrales"], "B", {}),
    ("llegadas al área de Inglaterra en la primera parte", "fases", ["llegada_area"], "A", {"hasta_min": 45}),
    ("contraataques de Japón", "fases", ["transicion_ofensiva"], "B", {}),
    ("¿cuánto tiempo estuvo Japón en ataque estático?", "fases", ["ataque_estatico"], "B", {"metrica": "tiempo_total"}),
    ("transiciones que nos hicieron y llegaron al área", "fases", ["transicion_ofensiva"], "B", {"resultados": ["area"]}),
]


def ok(f, fuente, tipos, equipo, extra):
    if f["fuente"] != fuente or set(f["tipos"]) != set(tipos):
        return False
    if equipo is not None and f["equipo"] != equipo:
        return False
    for k, v in extra.items():
        if k == "desde_min" and not (f.get(k) is not None and 40 <= f[k] <= 50):
            return False
        if k == "hasta_min" and not (f.get(k) is not None and 40 <= f[k] <= 50):
            return False
        if k not in ("desde_min", "hasta_min") and f.get(k) != v:
            return False
    return True


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    teams = {"A": "Inglaterra", "B": "Japón"}
    hits, t0 = 0, time.time()
    for q, *exp in CASES:
        if mode == "claves":
            f, tr = ask.keyword_filter(q, "A"), "claves"
        else:
            llm = news.Inkling() if mode == "inkling" else news.Ollama()
            r = ask.translate(q, teams, "A", llm=llm); f, tr = r["filtro"], r["traductor"]
        good = ok(f, *exp); hits += good
        print(f"{'✓' if good else '✗'} [{tr}] {q}\n     -> {f['fuente']} {f['tipos']} equipo={f['equipo']} res={f['resultados']} "
              f"min={f['desde_min']}-{f['hasta_min']} métrica={f['metrica']} · {f['explicacion'][:70]}")
    print(f"\n{mode}: {hits}/{len(CASES)} correctas · {time.time() - t0:.0f} s")

# Preguntas NUEVAS, redactadas después de ajustar las reglas (no se ajusta nada a partir de ellas)
HOLDOUT = [
    ("¿cuándo nos pillaron a la contra?", "fases", ["transicion_ofensiva"], "B", {}),
    ("situaciones en las que el equipo estuvo muy separado entre líneas", "momentos", ["bloque_largo"], None, {}),
    ("jugadas en las que el rival nos superó en número cerca del balón", "momentos", ["inferioridad_balon"], "A", {}),
    ("veces que Japón robó y salió rápido", "fases", ["transicion_ofensiva"], "B", {}),
    ("posesiones largas de Inglaterra en campo contrario", "fases", ["ataque_estatico"], "A", {}),
    ("¿en qué momentos tardamos en volver a defender?", "momentos", ["repliegue_lento"], "A", {}),
    ("enséñame las ocasiones de Japón", "fases", ["llegada_area"], "B", {}),
    ("¿cuántos balones perdimos?", "eventos", ["turnover"], "A", {"metrica": "conteo"}),
]
if __name__ == "__main__" and "holdout" in sys.argv:
    hits = 0
    for q, *exp in HOLDOUT:
        r = ask.translate(q, {"A": "Inglaterra", "B": "Japón"}, "A", llm=news.Ollama()); f = r["filtro"]
        good = ok(f, *exp); hits += good
        print(f"{'✓' if good else '✗'} [{r['traductor']}] {q} -> {f['fuente']} {f['tipos']} equipo={f['equipo']} métrica={f['metrica']}")
    print(f"preguntas nuevas: {hits}/{len(HOLDOUT)}")

# Tercera tanda: redactada DESPUÉS de todos los ajustes; se evalúa una vez y no se ajusta nada con ella
HOLDOUT2 = [
    ("¿cuántas veces llegó Japón a nuestra área?", "fases", ["llegada_area"], "B", {"metrica": "conteo"}),
    ("muéstrame los contraataques que encajamos en la segunda parte", "fases", ["transicion_ofensiva"], "B", {"desde_min": 46}),
    ("¿cuánto tiempo tuvimos el balón en campo rival con ellos replegados?", "fases", ["ataque_estatico"], "A", {"metrica": "tiempo_total"}),
    ("pases de Inglaterra en la primera parte", "eventos", ["pass"], "A", {"hasta_min": 45}),
    ("¿dónde dejamos espacio entre los centrales?", "momentos", ["hueco_centrales"], "A", {}),
    ("robos de Japón que acabaron en el área", "fases", ["transicion_ofensiva"], "B", {"resultados": ["area"]}),
    ("¿cuándo presionó bien Japón tras perder?", "momentos", ["presion_inmediata"], "B", {}),
    ("veces que atacamos sin amplitud", "momentos", ["ataque_estrecho"], "A", {}),
    ("¿cuánto tiempo estuvo Inglaterra en ataque organizado?", "fases", ["ataque_estatico"], "A", {"metrica": "tiempo_total"}),
    ("¿en qué jugadas quedamos en inferioridad junto al balón?", "momentos", ["inferioridad_balon"], "A", {}),
]
if __name__ == "__main__" and "holdout2" in sys.argv:
    hits = 0
    for q, *exp in HOLDOUT2:
        r = ask.translate(q, {"A": "Inglaterra", "B": "Japón"}, "A", llm=news.Ollama()); f = r["filtro"]
        good = ok(f, *exp); hits += good
        print(f"{'✓' if good else '✗'} [{r['traductor']}] {q} -> {f['fuente']} {f['tipos']} equipo={f['equipo']} res={f['resultados']} min={f['desde_min']}-{f['hasta_min']} métrica={f['metrica']}")
    print(f"tercera tanda (sin ajustar): {hits}/{len(HOLDOUT2)}")
