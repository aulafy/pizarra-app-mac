# De qué equipo es cada jugador · Which team is each player on

Módulo: `analytics/equipos.py`. Medida: `research/equipos/medir.py`. Etiquetas: `verdad.py` (letras, sin imágenes).

**El problema.** Pizarra votaba un equipo por seguimiento. En vídeo amateur, 89 de 379 seguimientos etiquetados mezclaban a
los dos equipos (el seguidor salta de un jugador a un rival en un cruce), y con sol y sombra los colores se agrupaban mal.

**La medida.** 60 seguimientos por vídeo, 3 recortes de cada uno, etiquetados a mano por quien escribió el método. 1167
recortes de jugador en 9 vídeos. «Al rival» es el error grave: cuenta para el equipo contrario.

| vídeo | antes: bien / al rival | ahora: bien / al rival | ahora: otros* metidos en un equipo |
|---|---|---|---|
| c438 (blanco contra amarillo claro) | 58 / 42 % | 93 / 5 % | 25 % |
| e2b6 | 84 / 16 % | 99 / 1 % | 41 % |
| 7ec8 | 72 / 28 % | 98 / 1 % | 2 % |
| dd1a | 83 / 17 % | 97 / 3 % | 37 % |
| 9fa7 | 94 / 6 % | 99 / 0 % | 0 % |
| e7b9 | 80 / 20 % | 98 / 1 % | 39 % |
| 14f4 | 80 / 20 % | 99 / 0 % | 0 % |
| 13d4 | 92 / 8 % | 100 / 0 % | 11 % |
| 3f2f | 89 / 11 % | 99 / 1 % | 22 % |
| **total** | **81,7 / 18,3 %** | **98,2 / 1,1 %** | |

\* Árbitros, porteros, banquillo y público. Aquí se mide solo el color; después el rol quita a la mayoría de los árbitros.

**Qué vale y qué no.** Los parámetros se eligieron con seis vídeos. 13d4, 14f4 y 3f2f se etiquetaron después; 14f4 sirvió
para corregir un fallo (el banquillo ocupaba el puesto de un equipo), así que los únicos que no influyeron en ningún
ajuste son 13d4 y 3f2f.

Lo que falta hasta 100 % son recortes sin equipo. En vídeos largos el ajuste se hace con 12 000 recortes elegidos al azar;
con otra elección, c438 dio 91 / 9 % y e7b9 93 / 1 %: cuenta con uno o dos puntos de variación en el total.

**Resultado final.** Tras cortar, unir tramos y recalcular, contado en `tracks.csv`: c438 pasó de 74 a 91 % bien y de 25 a 4 % al
rival; 14f4, de 77 a 96 % y de 20 a 0 % (con una versión algo anterior del método). Con «Actualizar cifras» sobre un análisis ya
hecho de c438: de 59 a 88–93 % bien, en dos pasadas. Si el color salta de equipo en más del 6 % de los recortes seguidos de una
misma persona, la app avisa de que las equipaciones se parecen: solo pasa en c438 (8 %; el resto, 1–4 %).

**Probado y descartado.** Distinguir al público porque no corre: el temblor del recuadro y el zoom lo tapan (no cambió ni un
recorte). Suavizar más el equipo a lo largo del seguimiento: empeora, porque los seguimientos sí saltan de persona.

---

**In English.** Pizarra used to vote one team per track. In amateur footage 89 of 379 hand-labelled tracks mixed both teams.
It now looks at each player's kit every 0.4 s, groups colours without labels (joining sun and shade of the same kit) and cuts
a track where it jumps to an opponent. On 1,167 hand-labelled player crops from 9 videos, correct team went from 81.7% to
98.2% and crops given to the opponent from 18.3% to 1.1%. Parameters were chosen on six of them; only 13d4 and 3f2f had no
influence at all. To check your own match, see `medir.py`.
