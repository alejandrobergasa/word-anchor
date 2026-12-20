// Interfaz de la versión web: tablero, pinceles, fotos, planes de los dos equipos,
// «Probar una pista» y ajustes. Todo se calcula en el navegador salvo el OCR de la foto
// del tablero (/api/leer_tablero). El estado se guarda en localStorage.

import { EspacioWeb } from "./espacio.js";
import { imagenDeArchivo, leerCarta } from "./carta.js";
import {
  AJUSTES_POR_DEFECTO, EQUIPOS, analizarEquipo, girar, palabrasDesconocidas, probarPista,
} from "./motor.js";

const CLAVE_GUARDADO = "word-anchor:estado:v1";
const LADO_FOTO_TABLERO = 1600;   // px; la foto se reduce antes de enviarla (límite de 4,5 MB de Vercel)

const AJUSTES = [
  ["margen_minimo", "Margen mínimo", 0.01, "El objetivo más débil debe superar a la palabra a evitar más peligrosa en al menos esto"],
  ["tamano_maximo_subconjunto", "Máx. objetivos por pista", 1, "Máximo de objetivos que puede cubrir una pista"],
  ["factor_critico", "Factor crítico", 0.5, "Multiplicador del riesgo del asesino"],
  ["suelo_de_ruido", "Suelo de ruido", 0.01, "Similitud mínima con cada objetivo cubierto"],
  ["peso_cobertura", "Peso de cobertura", 0.5, "Exponente que premia cubrir más objetivos (1 = lineal)"],
  ["peso_media", "Peso de la media", 0.05, "Cuánto cuenta la similitud media además de la del objetivo menos cercano"],
  ["tamano_ideal", "Tamaño ideal", 1, "Número de objetivos por pista al que intenta acercarse el plan"],
  ["cantidad_resultados", "Pistas sueltas", 1, "Número de pistas sueltas que se muestran"],
];

const $ = (selector) => document.querySelector(selector);
let espacio = null;
let pincel = "escribir";
let estado = cargarEstado();

function estadoVacio() {
  return {
    palabras: new Array(25).fill(""),
    colores: new Array(25).fill(""),
    descubiertas: new Array(25).fill(false),
    ajustes: { ...AJUSTES_POR_DEFECTO },
  };
}

function cargarEstado() {
  try {
    const guardado = JSON.parse(localStorage.getItem(CLAVE_GUARDADO));
    if (guardado && guardado.palabras?.length === 25) {
      return { ...estadoVacio(), ...guardado, ajustes: { ...AJUSTES_POR_DEFECTO, ...guardado.ajustes } };
    }
  } catch { /* estado corrupto: se empieza de cero */ }
  return estadoVacio();
}

function guardar() {
  try { localStorage.setItem(CLAVE_GUARDADO, JSON.stringify(estado)); } catch { /* sin espacio */ }
}

function aviso(texto, tipo = "") {
  const p = $("#aviso-tablero");
  p.textContent = texto;
  p.className = `aviso ${tipo}`;
}

function escapar(texto) {
  return String(texto).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------------------------------------------------------------------------
// Tablero
// ---------------------------------------------------------------------------

function dibujarTablero() {
  const tablero = $("#tablero");
  tablero.classList.toggle("escribiendo", pincel === "escribir");
  tablero.innerHTML = "";
  estado.palabras.forEach((palabra, i) => {
    const celda = document.createElement("div");
    celda.className = `celda color-${estado.colores[i] || "ninguno"}`;
    if (estado.descubiertas[i]) celda.classList.add("descubierta");
    if (palabra.trim() && espacio && !espacio.conoce(palabra)) celda.classList.add("desconocida");
    celda.dataset.indice = i;
    if (pincel === "escribir") {
      const input = document.createElement("input");
      input.value = palabra;
      input.setAttribute("aria-label", `Palabra ${i + 1}`);
      input.autocapitalize = "none";
      input.autocomplete = "off";
      input.spellcheck = false;
      input.addEventListener("input", () => {
        estado.palabras[i] = input.value;
        celda.classList.toggle("desconocida", Boolean(input.value.trim() && !espacio.conoce(input.value)));
        guardar();
        dibujarRecuento();
      });
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") document.querySelector(`.celda[data-indice="${(i + 1) % 25}"] input`)?.focus();
      });
      celda.append(input);
    } else {
      const texto = document.createElement("span");
      texto.textContent = palabra || "·";
      celda.append(texto);
      celda.setAttribute("role", "button");
      celda.tabIndex = 0;
      celda.addEventListener("click", () => pintar(i));
      celda.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pintar(i); } });
    }
    tablero.append(celda);
  });
  dibujarRecuento();
}

function dibujarRecuento() {
  const cuenta = (color) => estado.colores.filter((c, i) => c === color && !estado.descubiertas[i]).length;
  $("#recuento").innerHTML = `<span class="chip color-azul">${cuenta("azul")}</span>`
    + `<span class="chip color-rojo">${cuenta("rojo")}</span>`
    + `<span class="chip color-neutral">${cuenta("neutral")}</span>`
    + `<span class="chip color-asesino">${cuenta("asesino")}</span>`;
}

function pintar(i) {
  if (pincel === "descubrir") estado.descubiertas[i] = !estado.descubiertas[i];
  else if (pincel === "borrar") estado.colores[i] = "";
  else estado.colores[i] = pincel;
  guardar();
  dibujarTablero();
  planesDesactualizados();
}

function elegirPincel(nuevo) {
  pincel = nuevo;
  document.querySelectorAll(".pincel").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.pincel === pincel)));
  dibujarTablero();
}

function planesDesactualizados() {
  $("#resultado-pista").innerHTML = "";
  const planes = $("#planes");
  if (planes.children.length) planes.classList.add("desactualizado");
}

// ---------------------------------------------------------------------------
// Planes
// ---------------------------------------------------------------------------

async function planificar() {
  const desconocidas = palabrasDesconocidas(espacio, estado);
  if (desconocidas.length) {
    $("#planes").innerHTML = `<p class="error">Palabras que no están en el modelo: ${desconocidas.map(escapar).join(", ")}. Corrígelas en el tablero (aparecen tachadas).</p>`;
    return;
  }
  const boton = $("#planificar");
  boton.disabled = true;
  boton.textContent = "Calculando…";
  $("#planes").classList.add("desactualizado");
  await new Promise((r) => setTimeout(r, 30));
  try {
    const analisis = EQUIPOS.map((equipo) => analizarEquipo(espacio, estado, equipo, estado.ajustes));
    $("#planes").innerHTML = analisis.map(htmlDelEquipo).join("");
    $("#planes").classList.remove("desactualizado");
  } catch (error) {
    $("#planes").innerHTML = `<p class="error">${escapar(error.message)}</p>`;
  } finally {
    boton.disabled = false;
    boton.textContent = "Planificar";
  }
}

function htmlDelEquipo({ equipo, entrada, plan, sueltas }) {
  const titulo = `<h3 class="titulo-equipo color-${equipo}">Equipo ${equipo}</h3>`;
  if (!plan) return `<article class="equipo">${titulo}<p>No quedan palabras de este equipo.</p></article>`;
  const cubiertos = entrada.objetivo.length - plan.sin_cubrir.length;
  const tamanos = plan.turnos.map((t) => t.pista.objetivos_cubiertos.length).join(" + ") || "0";
  const turnos = plan.turnos.map((turno, n) => {
    const p = turno.pista;
    const seguro = turno.aciertos_simulados >= p.objetivos_cubiertos.length;
    const peligro = p.palabra_peligrosa
      ? `<span class="peligro">${p.peligrosa_es_critica ? "☠ " : ""}${escapar(p.palabra_peligrosa)} ${p.similitud_peligrosa.toFixed(2)}</span>` : "";
    const simulacion = seguro
      ? `<span class="ok">acierta ${turno.aciertos_simulados}/${p.objetivos_cubiertos.length}</span>`
      : `<span class="mal">acierta ${turno.aciertos_simulados}/${p.objetivos_cubiertos.length}, antes elegiría «${escapar(turno.primer_error)}»</span>`;
    return `<li class="turno">
      <div class="turno-cabecera">
        <span class="numero">${n + 1}</span>
        <strong class="pista">${escapar(p.palabra)}</strong>
        <span class="cantidad">${p.objetivos_cubiertos.length}</span>
        <button type="button" class="acertadas" data-palabras="${escapar(JSON.stringify(p.objetivos_cubiertos))}" title="Marca estas palabras como descubiertas y vuelve a planificar">✓ Acertadas</button>
      </div>
      <div class="turno-detalle">
        <span class="grupo">${p.objetivos_cubiertos.map(escapar).join(", ")}</span>
        <span class="metricas">margen ${(p.cercania - p.riesgo).toFixed(3)} · riesgo ${peligro || "—"} · ${simulacion}</span>
        ${turno.alternativas.length ? `<span class="alternativas">otras: ${turno.alternativas.map(escapar).join(", ")}</span>` : ""}
      </div>
    </li>`;
  }).join("");
  const sinCubrir = plan.sin_cubrir.length
    ? `<p class="sin-cubrir">Sin pista segura: ${plan.sin_cubrir.map(escapar).join(", ")}. Prueba a bajar el margen mínimo en Ajustes.</p>` : "";
  const listaSueltas = sueltas.map((r) => `<li><strong>${escapar(r.palabra)}</strong> ${r.objetivos_cubiertos.length}
      <span class="grupo">${r.objetivos_cubiertos.map(escapar).join(", ")}</span>
      <span class="metricas">${r.puntuacion.toFixed(3)}</span></li>`).join("");
  return `<article class="equipo">
    ${titulo}
    <p class="resumen">${plan.turnos.length} pistas para ${cubiertos} de ${entrada.objetivo.length} (${tamanos})</p>
    <ol class="turnos">${turnos}</ol>
    ${sinCubrir}
    <details class="sueltas"><summary>Mejores pistas sueltas</summary><ol>${listaSueltas}</ol></details>
  </article>`;
}

function marcarAcertadas(palabras) {
  const claves = new Set(palabras.map((p) => espacio.formaCanonica(p) ?? p));
  estado.palabras.forEach((p, i) => {
    if (claves.has(espacio.formaCanonica(p) ?? p.trim().toLowerCase())) estado.descubiertas[i] = true;
  });
  guardar();
  dibujarTablero();
  planificar();
}

// ---------------------------------------------------------------------------
// Probar una pista
// ---------------------------------------------------------------------------

function probar(evento) {
  evento.preventDefault();
  const salida = $("#resultado-pista");
  try {
    const r = probarPista(espacio, estado, $("#equipo-pista").value, $("#pista").value);
    const equipo = $("#equipo-pista").value;
    const colorDe = { objetivo: equipo, crítica: "asesino" };
    const filas = r.ordenadas.map((p, i) => {
      const indice = estado.palabras.findIndex((w) => (espacio.formaCanonica(w) ?? w) === (espacio.formaCanonica(p.palabra) ?? p.palabra));
      const color = colorDe[p.categoria] ?? (estado.colores[indice] || "neutral");
      return `<li class="${i === r.acertadas && p.categoria !== "objetivo" ? "primer-error" : ""}">
        <span class="chip color-${color}"></span>${escapar(p.palabra)} <span class="metricas">${p.similitud.toFixed(3)}</span></li>`;
    }).join("");
    salida.innerHTML = `<p>Con «${escapar(r.pista)}», el equipo ${equipo} acertaría <strong>${r.acertadas} de ${r.totalObjetivos}</strong> antes del primer error.</p><ol class="orden">${filas}</ol>`;
  } catch (error) {
    salida.innerHTML = `<p class="error">${escapar(error.message)}</p>`;
  }
}

// ---------------------------------------------------------------------------
// Fotos
// ---------------------------------------------------------------------------

async function reducirFoto(archivo, lado) {
  const bitmap = await createImageBitmap(archivo);
  const escala = Math.min(1, lado / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * escala);
  canvas.height = Math.round(bitmap.height * escala);
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return new Promise((resolver) => canvas.toBlob(resolver, "image/jpeg", 0.85));
}

async function leerFotoTablero(archivo) {
  aviso("Leyendo la foto del tablero…");
  try {
    const foto = await reducirFoto(archivo, LADO_FOTO_TABLERO);
    const respuesta = await fetch("/api/leer_tablero", { method: "POST", body: foto, headers: { "Content-Type": "image/jpeg" } });
    const datos = await respuesta.json().catch(() => ({ error: `Error ${respuesta.status}` }));
    if (!respuesta.ok) throw new Error(datos.error || `Error ${respuesta.status}`);
    // El OCR no siempre lee las tildes: se usa la forma del modelo ("LAPIZ" -> "lápiz").
    estado.palabras = datos.palabras.map((p) => (p ? espacio.formaPreferida(p) ?? p : ""));
    estado.descubiertas = new Array(25).fill(false);
    guardar();
    elegirPincel("escribir");
    const vacias = estado.palabras.filter((p) => !p).length;
    const desconocidas = palabrasDesconocidas(espacio, estado).length;
    aviso(`Tablero leído${vacias ? `; ${vacias} casillas sin texto` : ""}${desconocidas ? `; ${desconocidas} palabras que no están en el modelo (tachadas)` : ""}. Revisa las palabras.`,
      vacias || desconocidas ? "atencion" : "ok");
    planesDesactualizados();
  } catch (error) {
    aviso(`No se pudo leer la foto: ${error.message}`, "error");
  }
}

async function leerFotoCarta(archivo) {
  aviso("Leyendo la carta de colores…");
  try {
    const { colores, confianza } = leerCarta(await imagenDeArchivo(archivo));
    estado.colores = colores;
    guardar();
    elegirPincel("azul");
    const dudosas = confianza.filter((c) => c < 0.6).length;
    const cuenta = (c) => colores.filter((x) => x === c).length;
    const esperado = [9, 8].includes(cuenta("azul")) && [9, 8].includes(cuenta("rojo")) && cuenta("asesino") === 1;
    aviso(`Carta leída: ${cuenta("azul")} azules, ${cuenta("rojo")} rojas, ${cuenta("neutral")} neutrales, ${cuenta("asesino")} asesino.`
      + (dudosas ? ` ${dudosas} casillas dudosas.` : "")
      + (esperado ? " Si la carta estaba girada, usa «Girar colores»." : " No cuadra con una carta normal: revisa y corrige con los pinceles."),
      esperado && !dudosas ? "ok" : "atencion");
    planesDesactualizados();
  } catch (error) {
    aviso(error.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Ajustes
// ---------------------------------------------------------------------------

function dibujarAjustes() {
  $("#ajustes").innerHTML = AJUSTES.map(([clave, nombre, paso, ayuda]) => `
    <label title="${escapar(ayuda)}">${nombre}
      <input type="number" name="${clave}" step="${paso}" value="${estado.ajustes[clave]}">
      <small>${escapar(ayuda)} (por defecto ${AJUSTES_POR_DEFECTO[clave]})</small>
    </label>`).join("");
}

function cambiarAjuste(evento) {
  const valor = Number(evento.target.value);
  if (!Number.isFinite(valor)) return;
  const enteros = ["tamano_maximo_subconjunto", "tamano_ideal", "cantidad_resultados"];
  estado.ajustes[evento.target.name] = enteros.includes(evento.target.name) ? Math.max(1, Math.round(valor)) : valor;
  guardar();
  planesDesactualizados();
}

// ---------------------------------------------------------------------------
// Inicio
// ---------------------------------------------------------------------------

async function cargarEjemplo() {
  const ejemplos = await (await fetch("ejemplos.json")).json();
  const actual = ejemplos.findIndex((e) => e.palabras.join() === estado.palabras.join());
  const ejemplo = ejemplos[(actual + 1) % ejemplos.length];
  estado.palabras = [...ejemplo.palabras];
  estado.colores = [...ejemplo.colores];
  estado.descubiertas = new Array(25).fill(false);
  guardar();
  elegirPincel("escribir");
  aviso(`Ejemplo «${ejemplo.nombre}».`);
  planificar();
}

function conectarEventos() {
  document.querySelectorAll(".pincel").forEach((b) => b.addEventListener("click", () => elegirPincel(b.dataset.pincel)));
  $("#girar-colores").addEventListener("click", () => { estado.colores = girar(estado.colores); guardar(); dibujarTablero(); planesDesactualizados(); });
  $("#girar-palabras").addEventListener("click", () => {
    estado.palabras = girar(estado.palabras);
    estado.descubiertas = girar(estado.descubiertas);
    guardar(); dibujarTablero(); planesDesactualizados();
  });
  $("#ejemplo").addEventListener("click", cargarEjemplo);
  $("#limpiar-descubiertas").addEventListener("click", () => { estado.descubiertas.fill(false); guardar(); dibujarTablero(); planesDesactualizados(); });
  $("#vaciar").addEventListener("click", () => {
    const { ajustes } = estado;
    estado = { ...estadoVacio(), ajustes };
    guardar(); elegirPincel("escribir"); $("#planes").innerHTML = ""; aviso("");
  });
  $("#foto-tablero").addEventListener("change", (e) => { if (e.target.files[0]) leerFotoTablero(e.target.files[0]); e.target.value = ""; });
  $("#foto-carta").addEventListener("change", (e) => { if (e.target.files[0]) leerFotoCarta(e.target.files[0]); e.target.value = ""; });
  $("#planificar").addEventListener("click", planificar);
  $("#planes").addEventListener("click", (e) => {
    const boton = e.target.closest(".acertadas");
    if (boton) marcarAcertadas(JSON.parse(boton.dataset.palabras));
  });
  $("#form-probar").addEventListener("submit", probar);
  $("#ajustes").addEventListener("change", cambiarAjuste);
  $("#restaurar-ajustes").addEventListener("click", () => { estado.ajustes = { ...AJUSTES_POR_DEFECTO }; guardar(); dibujarAjustes(); planesDesactualizados(); });
}

async function iniciar() {
  try {
    espacio = await EspacioWeb.cargar("datos/vectores.bin?v=2", (recibido, total) => {
      $("#carga-texto").textContent = `Cargando vectores… ${(recibido / 1e6).toFixed(1)}${total ? ` de ${(total / 1e6).toFixed(1)}` : ""} MB`;
      if (total) $("#carga-barra").value = recibido / total;
    });
  } catch (error) {
    $("#carga-texto").textContent = `No se pudieron cargar los vectores: ${error.message}`;
    $("#carga").classList.add("error");
    return;
  }
  $("#carga").hidden = true;
  $("#app").hidden = false;
  $("#info-modelo").textContent = `${espacio.filasCandidatas.length.toLocaleString("es")} candidatas · `
    + `${espacio.n.toLocaleString("es")} palabras · fastText + Numberbatch`;
  conectarEventos();
  dibujarAjustes();
  elegirPincel("escribir");
  if (estado.palabras.every((p) => p.trim()) && estado.colores.every(Boolean)) planificar();
}

iniciar();
