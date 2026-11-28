# Receptor de informes anónimos

Pequeño servidor gratuito (Cloudflare Workers) para recibir los informes que los clubes envían desde la app
(«Enviar informe anónimo», evaluación federada, comparación con GPS). Mientras no exista, la app abre un correo a la
dirección de contacto configurada o guarda el informe en Descargas.

**Qué guarda:** solo el JSON del informe (números), validado: tamaño máximo 20 KB, sin textos de más de 200 caracteres, con
`report_id`. Añade el año y mes de recepción. **No guarda la IP** ni ningún dato de quien lo envía.

## Ponerlo en marcha (una vez, ~10 minutos)
1. Crea una cuenta gratuita en Cloudflare.
2. En esta carpeta:
   ```bash
   npx wrangler login
   npx wrangler kv namespace create REPORTS      # copia el id en wrangler.toml
   npx wrangler secret put EXPORT_KEY            # una clave larga inventada, para descargar los informes
   npx wrangler deploy                           # te da la dirección, p. ej. https://pizarra-informes.<tu-cuenta>.workers.dev
   ```
3. Pon esa dirección en `edition.json` de la app: `"report_endpoint": "https://…workers.dev"` y vuelve a generar la app.

## Ver los informes y publicar el panel
```bash
curl -s "https://…workers.dev/export?key=TU_CLAVE" -o informes/todos.json
.venv/bin/python tools/reports_dashboard.py informes --out docs/panel.html
```
