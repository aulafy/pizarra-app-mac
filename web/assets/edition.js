/* Edición: «full» (proyecto completo) o «public» (copia pública, la escribe tools/publish_public.py). En la pública
   se ocultan las partes experimentales (elementos con data-full-only). */
window.PIZARRA_EDITION = "public";
if (window.PIZARRA_EDITION === "public") {
  const st = document.createElement("style"); st.textContent = "[data-full-only]{display:none!important}"; document.head.appendChild(st);
}
