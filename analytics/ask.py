"""Pregúntale al partido: traduce una pregunta en lenguaje natural a un FILTRO sobre los datos medidos.

La IA local solo traduce (pregunta -> JSON); la respuesta la calcula la web aplicando el filtro a las fases,
momentos y eventos del partido. Así nunca se inventa un dato. Si la IA no está disponible o devuelve algo no
válido, se usa un traductor por palabras clave.

Filtro:
  {"fuente": "fases"|"momentos"|"eventos", "tipos": [...], "equipo": "A"|"B"|null,
   "resultados": [...]|null, "desde_min": n|null, "hasta_min": n|null,
   "orden": "tiempo"|"duracion"|"gravedad", "limite": n|null, "metrica": "lista"|"conteo"|"tiempo_total",
   "explicacion": "frase corta en español de lo que se ha entendido"}
"""
from __future__ import annotations

import json
import re
import unicodedata

from . import news

FUENTES = {
    "fases": {"transicion_ofensiva": "transiciones ofensivas (contraataques tras recuperar)",
              "ataque_estatico": "ataques estáticos (posesión larga contra un rival replegado)",
              "llegada_area": "llegadas al área"},
    "momentos": {"bloque_largo": "equipo partido", "linea_desalineada": "línea defensiva desalineada",
                 "hueco_centrales": "hueco entre centrales", "inferioridad_balon": "inferioridad junto al balón", "salida_sin_apoyos": "salida sin apoyos",
                 "ataque_estrecho": "ataque estrecho", "sin_presion": "pérdida sin presión",
                 "presion_inmediata": "presión tras pérdida", "repliegue_lento": "repliegue lento"},
    "eventos": {"pass": "pases", "turnover": "pérdidas de balón"},
}
RESULTADOS = {"area": "llegó al área", "ultimo_tercio": "llegó al último tercio", "perdida": "perdió el balón",
              "sin_llegada": "no llegó"}

PROMPT = """Traduce la pregunta de un entrenador de fútbol a un filtro JSON sobre los datos de un partido.
No respondas la pregunta: solo devuelve el filtro.

Equipos: A = {A}{ourA}, B = {B}{ourB}. "Nosotros", "mi equipo", "nuestro" = {our_key}. "El rival" = {rival_key}.
IMPORTANTE: un ataque o transición "recibido", "en contra" o "que nos hacen" lo REALIZA el otro equipo:
"ataques recibidos en transición" de {our_name} = fuente "fases", tipos ["transicion_ofensiva"], equipo "{rival_key}".

Fuentes y tipos válidos:
- "fases": {fases}
- "momentos": {momentos}
- "eventos": {eventos}
Resultados válidos (solo fases): {resultados}
metrica: "lista" (ver las jugadas), "conteo" (cuántas), "tiempo_total" (cuánto tiempo, p. ej. "tiempo en ataque estático").
orden: "tiempo", "duracion" o "gravedad". Minutos del partido: desde_min / hasta_min (null si no se dicen).

Responde SOLO con JSON con las claves: fuente, tipos, equipo, resultados, desde_min, hasta_min, orden, limite,
metrica, explicacion (frase corta en español de lo que has entendido).

Pregunta: {q}"""


def _plain(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def validate(f: dict) -> dict | None:
    if not isinstance(f, dict) or f.get("fuente") not in FUENTES:
        return None
    tipos = [t for t in (f.get("tipos") or []) if t in FUENTES[f["fuente"]]]
    if not tipos:
        tipos = list(FUENTES[f["fuente"]])
    res = [r for r in (f.get("resultados") or []) if r in RESULTADOS] or None
    num = lambda v: float(v) if isinstance(v, (int, float)) else None  # noqa: E731
    return dict(fuente=f["fuente"], tipos=tipos, equipo=f.get("equipo") if f.get("equipo") in ("A", "B") else None,
                resultados=res if f["fuente"] == "fases" else None, desde_min=num(f.get("desde_min")),
                hasta_min=num(f.get("hasta_min")),
                orden=f.get("orden") if f.get("orden") in ("tiempo", "duracion", "gravedad") else "tiempo",
                limite=int(f["limite"]) if isinstance(f.get("limite"), (int, float)) and f["limite"] > 0 else None,
                metrica=f.get("metrica") if f.get("metrica") in ("lista", "conteo", "tiempo_total") else "lista",
                explicacion=str(f.get("explicacion") or "")[:200])


def keyword_filter(q: str, our: str) -> dict:
    """Traductor de respaldo por palabras clave (sin IA)."""
    p = _plain(q)
    rival = "B" if our == "A" else "A"
    received = bool(re.search(r"recib|en contra|nos (hac|meten|llegan)|sufr|concedid", p))
    team = rival if received else (our if re.search(r"nuestr|mi equipo|nosotros|hacemos|hicimos", p) else None)
    f = dict(fuente="fases", tipos=[], equipo=team, metrica="lista", orden="tiempo")
    if re.search(r"transic|contraata|contra rapid|tras recuper", p):
        f["tipos"] = ["transicion_ofensiva"]
    elif re.search(r"estatic|posicional|elaborad", p):
        f["tipos"] = ["ataque_estatico"]
    elif re.search(r"llegad|area|ocasion", p):
        f["tipos"] = ["llegada_area"]
    elif re.search(r"perdid", p) and "presion" not in p:
        f.update(fuente="eventos", tipos=["turnover"])
    elif re.search(r"pase", p):
        f.update(fuente="eventos", tipos=["pass"])
    elif "presion" in p:
        f.update(fuente="momentos", tipos=["sin_presion", "presion_inmediata"])
    elif re.search(r"centrales", p):
        f.update(fuente="momentos", tipos=["hueco_centrales"])
    elif re.search(r"linea|desalin", p):
        f.update(fuente="momentos", tipos=["linea_desalineada"])
    elif re.search(r"repliegu", p):
        f.update(fuente="momentos", tipos=["repliegue_lento"])
    if re.search(r"tiempo|cuanto tiempo|minutos en", p):
        f["metrica"] = "tiempo_total"
    elif re.search(r"cuant[oa]s|numero", p):
        f["metrica"] = "conteo"
    if re.search(r"(llegar|llegaron|acab|termin).*area|al area", p) and f["fuente"] == "fases" and f["tipos"] != ["llegada_area"]:
        f["resultados"] = ["area"]
    m = re.search(r"(primera|1a) parte", p); m2 = re.search(r"(segunda|2a) parte", p)
    if m:
        f["hasta_min"] = 48
    if m2:
        f["desde_min"] = 46
    f["explicacion"] = "Interpretado por palabras clave"
    return validate(f) or dict(fuente="fases", tipos=list(FUENTES["fases"]), equipo=None, resultados=None,
                               desde_min=None, hasta_min=None, orden="tiempo", limite=None, metrica="lista",
                               explicacion="No he entendido la pregunta: muestro todas las fases")


def _rules(q: str, teams: dict, our: str) -> dict:
    """Lo que no admite errores se decide con reglas (la IA confundía "recibidos" con "hechos")."""
    p = _plain(q)
    rival = "B" if our == "A" else "A"
    r = {}
    names = {k: _plain(v) for k, v in teams.items()}
    received = re.search(r"recib|en contra|nos (hic|hac|meti|mete|llega|lleg|pill|cog|sorprend|hicieron)|sufri|concedi|"
                         r"que nos|nos atac|encaj", p)
    # "nosotros": pronombres o cualquier verbo en primera persona del plural (-amos, -emos, -imos)
    ours_err = re.search(r"\bnos\b|nuestr|mi equipo|nosotros|\b\w{3,}(amos|emos|imos)\b", p)
    named = next((k for k, n in names.items() if n and n in p), None)
    r["_received"] = bool(received)
    r["_ours"] = bool(ours_err)
    r["_named"] = named
    r["_rival_word"] = bool(re.search(r"\brival\b|del contrario|del otro equipo", p))
    if re.search(r"cuanto tiempo|el tiempo|tiempo en|minutos en|tiempo total", p):
        r["metrica"] = "tiempo_total"
    elif re.search(r"cuant[oa]s|numero de|cuantas veces", p):
        r["metrica"] = "conteo"
    else:
        r["metrica"] = "lista"
    if re.search(r"(llegar|llegaron|llega|acab|termin|terminaron|acabaron).{0,25}area|al area", p):
        r["resultados"] = ["area"]
    elif re.search(r"(acab|termin).{0,25}(perdid|perdiend)", p):
        r["resultados"] = ["perdida"]
    else:
        r["resultados"] = None
    r["desde_min"] = 46 if re.search(r"(segunda|2a|2ª) parte|segundo tiempo", p) else None
    r["hasta_min"] = 48 if re.search(r"(primera|1a|1ª) parte|primer tiempo", p) else None
    # tipos con vocabulario futbolístico habitual (sinónimos incluidos)
    for pat, fuente, tipos in (
            (r"(no|sin) presion|no presionamos|no apret|sin apretar", "momentos", ["sin_presion"]),
            (r"presion\w* bien|presion tras perdida|presion inmediata|apret\w* tras perder|presion\w* tras perder",
             "momentos", ["presion_inmediata"]),
            (r"transic|contraata|contragolpe|a la contra|tras recuper|\brobos?\b|robamos|robo y|robo.{0,15}rapid|"
             r"salid\w* rapid|sal\w* rapid|al contragolpe|nos pill\w* a la contra", "fases", ["transicion_ofensiva"]),
            (r"estatic|posicional|elaborad|posesion(es)? larga|posesiones largas|ataque organizado|"
             r"tener el balon en campo (contrario|rival)", "fases", ["ataque_estatico"]),
            (r"llegad|entradas? al area|ocasion|disparo|\btiros?\b|remate|peligro", "fases", ["llegada_area"]),
            (r"(no|sin) presion|presion(amos)? tras perder|no presionamos|no apret|sin apretar", "momentos", ["sin_presion"]),
            (r"presion tras perdida|presionamos bien|presion inmediata|apretamos tras perder", "momentos", ["presion_inmediata"]),
            (r"centrales", "momentos", ["hueco_centrales"]),
            (r"linea (defensiva )?desalin|desalinead|linea rota|defensa escalonad", "momentos", ["linea_desalineada"]),
            (r"repliegue|volver a defender|tard\w* en volver|replegar|bajar a defender", "momentos", ["repliegue_lento"]),
            (r"partido en dos|equipo partido|bloque largo|separad\w*.{0,20}lineas|entre lineas|estirad|muy largos?",
             "momentos", ["bloque_largo"]),
            (r"inferioridad|superioridad|en numero|mas rivales|nos superaron|superad\w* en numero", "momentos", ["inferioridad_balon"]),
            (r"salida|sin apoyos|apoyos|presionad\w* en (la )?salida|salir jugando", "momentos", ["salida_sin_apoyos"]),
            (r"ataque estrecho|atacar (muy )?estrechos?|sin amplitud|poca amplitud", "momentos", ["ataque_estrecho"]),
            (r"perdidas?( de balon)?\b|balones perdidos|perdimos (el |los )?balon|perdemos (el )?balon|"
             r"balones perdimos|perdio (el )?balon", "eventos", ["turnover"]),
            (r"\bpases?\b", "eventos", ["pass"])):
        if re.search(pat, p):
            r["fuente"], r["tipos"] = fuente, tipos
            break
    return r


def translate(q: str, teams: dict, our: str = "A", llm=None) -> dict:
    """teams = {"A": "Inglaterra", "B": "Japón"}; devuelve el filtro validado y qué traductor se usó."""
    rival = "B" if our == "A" else "A"
    prompt = (PROMPT.replace("{A}", teams.get("A", "Equipo A")).replace("{B}", teams.get("B", "Equipo B"))
              .replace("{ourA}", " (nuestro equipo)" if our == "A" else "").replace("{ourB}", " (nuestro equipo)" if our == "B" else "")
              .replace("{our_key}", our).replace("{rival_key}", rival).replace("{our_name}", teams.get(our, our))
              .replace("{fases}", ", ".join(f'"{k}" ({v})' for k, v in FUENTES["fases"].items()))
              .replace("{momentos}", ", ".join(f'"{k}" ({v})' for k, v in FUENTES["momentos"].items()))
              .replace("{eventos}", ", ".join(f'"{k}" ({v})' for k, v in FUENTES["eventos"].items()))
              .replace("{resultados}", ", ".join(f'"{k}" ({v})' for k, v in RESULTADOS.items()))
              .replace("{q}", q))
    rules = _rules(q, teams, our)
    f, used = None, "palabras clave"
    if "tipos" not in rules:                       # solo se pregunta a la IA el tipo de jugada si no está claro
        try:
            llm = llm or news.pick_llm(log=lambda *_: None)
            f = validate(llm.json(prompt))
            used = getattr(llm, "model", "ia") + " + reglas"
        except Exception:  # noqa: BLE001
            f = None
    if f is None:
        f = keyword_filter(q, our)
    if "tipos" in rules:
        f["fuente"], f["tipos"] = rules["fuente"], rules["tipos"]
    rival = "B" if our == "A" else "A"
    if rules["_named"]:
        f["equipo"] = rules["_named"]
    elif f["fuente"] == "fases" and rules["_received"]:
        f["equipo"] = rival                      # ataque/transición que nos hacen = lo realiza el rival
    elif f["fuente"] in ("momentos", "eventos") and rules["_ours"]:
        f["equipo"] = our                        # fallo nuestro aunque se nombre al rival ("el rival nos superó")
    elif rules["_ours"]:
        f["equipo"] = our
    elif rules["_rival_word"]:
        f["equipo"] = rival
    for k in ("metrica", "desde_min", "hasta_min"):
        if k in rules and (rules[k] is not None or k in ("desde_min", "hasta_min")):
            f[k] = rules[k]
    f["resultados"] = rules["resultados"] if f["fuente"] == "fases" else None
    f = validate(f)
    tn = {None: "los dos equipos", "A": teams.get("A", "A"), "B": teams.get("B", "B")}
    what = ", ".join(FUENTES[f["fuente"]][t] for t in f["tipos"])
    extra = []
    if f["resultados"]:
        extra.append("que " + " o ".join(RESULTADOS[r] for r in f["resultados"]))
    if f["desde_min"]:
        extra.append(f"desde el minuto {int(f['desde_min'])}")
    if f["hasta_min"]:
        extra.append(f"hasta el minuto {int(f['hasta_min'])}")
    verbo = {"tiempo_total": "Tiempo total en", "conteo": "Número de", "lista": "Lista de"}[f["metrica"]]
    f["explicacion"] = f"{verbo} {what} de {tn[f['equipo']]}" + (" " + ", ".join(extra) if extra else "") + "."
    return dict(filtro=f, traductor=used)
