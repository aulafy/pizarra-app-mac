# Suavizado con la incertidumbre de cada píxel (22-12-2026)

**Problema.** En c438 (cámara a 3,6 m de alto) el punto de apoyo tiembla unos 0,3 m hacia el fondo y 0,03 m de lado. El suavizado
anterior (Savitzky-Golay de 1 s, igual en las dos direcciones) lo sumaba como carrera.

**Banco** (`medir.py`): recorridos reales de SkillCorner (datos abiertos) vistos con la cámara de c438, 1 de cada 2 fotogramas,
con temblor blanco, lento y recuadros cortados. `ACEL` se eligió con la mitad de los jugadores; esto es la otra mitad:

| temblor lento | distancia antes | ahora | error de velocidad antes | ahora |
|---|---|---|---|---|
| 1 px | +19 % | +2 % | 2,7 km/h | 0,9 |
| 2 px | +26 % | +4 % | 3,5 | 1,3 |
| 3 px | +36 % | +7 % | 4,5 | 1,7 |
| 4 px | +48 % | +10 % | 5,6 | 2,2 |

**Posesión y pases** (`posesion.py`, 10 min, referencia = mismo cálculo sin temblor): equipo 95 → 96 %, jugador 93 → 95 %, sucesos
encontrados 74 → 76 % con 2 px. No empeora nada.

**Partido real** (`partido.py`, c438): metros por minuto a 30-50 m de la cámara, 180 → 131; a menos de 20 m, 114 → 108.

**Límites.** El temblor es simulado y el partido es uno solo; falta compararlo con GPS. Queda algo de exceso con la distancia.
