// Espacio semántico de la web: lee el archivo generado por exportar_web.py.
// Los vectores ya vienen combinados (fastText + Numberbatch) y corregidos como en espacio.py,
// cuantizados a int8 con una escala por palabra.

import { normalizar } from "./texto.js";

export const FLAG_CANDIDATA = 1;
export const FLAG_PRINCIPAL_SIN_TILDES = 2;
export const FLAG_NUMBERBATCH = 4;

export class EspacioWeb {
  /** @param {ArrayBuffer} buffer contenido de vectores.bin */
  constructor(buffer) {
    const vista = new DataView(buffer);
    const magia = String.fromCharCode(...new Uint8Array(buffer, 0, 4));
    if (magia !== "WAV1") throw new Error("El archivo de vectores no tiene el formato esperado.");
    const longitudCabecera = vista.getUint32(4, true);
    const cabecera = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, longitudCabecera)));
    let desplazamiento = 8 + longitudCabecera;
    desplazamiento += (4 - (desplazamiento % 4)) % 4;

    this.cabecera = cabecera;
    this.n = cabecera.n;
    this.dimensiones = cabecera.dimensiones;
    this.palabras = cabecera.palabras;
    this.raices = cabecera.raices;
    this.flags = cabecera.flags;
    this.escalas = new Float32Array(buffer, desplazamiento, this.n);
    this.enteros = new Int8Array(buffer, desplazamiento + 4 * this.n, this.n * this.dimensiones);

    this.posicionExacta = new Map();
    this.posicionSinTildes = new Map();
    this.palabras.forEach((palabra, i) => {
      if (!this.posicionExacta.has(palabra)) this.posicionExacta.set(palabra, i);
      if (this.flags[i] & FLAG_PRINCIPAL_SIN_TILDES) {
        const clave = normalizar(palabra);
        if (!this.posicionSinTildes.has(clave)) this.posicionSinTildes.set(clave, i);
      }
    });
    // Para las palabras sin la marca (no debería pasar, pero por si acaso), la más frecuente.
    this.palabras.forEach((palabra, i) => {
      const clave = normalizar(palabra);
      if (!this.posicionSinTildes.has(clave)) this.posicionSinTildes.set(clave, i);
    });

    // Candidatas, en el mismo orden que EspacioSemantico.palabras (orden de frecuencia).
    this.filasCandidatas = [];
    for (let i = 0; i < this.n; i++) if (this.flags[i] & FLAG_CANDIDATA) this.filasCandidatas.push(i);
    this.raizDe = (palabra) => {
      const fila = this.posicion(palabra);
      return fila === null ? normalizar(palabra) : this.raices[fila];
    };
  }

  static async cargar(url, alProgresar) {
    // "no-cache": el navegador revalida con el servidor (ETag) en cada carga; si el archivo no ha
    // cambiado la respuesta es un 304 sin cuerpo, y nunca se queda con una copia vieja o con un error.
    const respuesta = await fetch(url, { cache: "no-cache" });
    if (!respuesta.ok) throw new Error(`No se pudo descargar ${url} (${respuesta.status}).`);
    const total = Number(respuesta.headers.get("content-length")) || 0;
    if (!respuesta.body || !alProgresar) return new EspacioWeb(await respuesta.arrayBuffer());
    const lector = respuesta.body.getReader();
    const trozos = [];
    let recibido = 0;
    for (;;) {
      const { done, value } = await lector.read();
      if (done) break;
      trozos.push(value);
      recibido += value.length;
      alProgresar(recibido, total);
    }
    const todo = new Uint8Array(recibido);
    let p = 0;
    for (const t of trozos) { todo.set(t, p); p += t.length; }
    return new EspacioWeb(todo.buffer);
  }

  /** Posición de la palabra (como Embeddings.posicion): exacta en minúsculas o ignorando tildes. */
  posicion(palabra) {
    const minusculas = palabra.trim().toLowerCase();
    if (this.posicionExacta.has(minusculas)) return this.posicionExacta.get(minusculas);
    const fila = this.posicionSinTildes.get(normalizar(palabra));
    return fila === undefined ? null : fila;
  }

  conoce(palabra) {
    return this.posicion(palabra) !== null;
  }

  /** Forma con la que la palabra está en el modelo ("lapiz" -> "lápiz"). */
  formaCanonica(palabra) {
    const fila = this.posicion(palabra);
    return fila === null ? null : this.palabras[fila];
  }

  /** La forma más frecuente con las mismas letras sin tildes ("camara" -> "cámara"). Para el OCR. */
  formaPreferida(palabra) {
    const fila = this.posicionSinTildes.get(normalizar(palabra));
    return fila === undefined ? this.formaCanonica(palabra) : this.palabras[fila];
  }

  vectorDeFila(fila) {
    const d = this.dimensiones;
    const v = new Float32Array(d);
    const escala = this.escalas[fila];
    const base = fila * d;
    for (let j = 0; j < d; j++) v[j] = this.enteros[base + j] * escala;
    return v;
  }

  vectorDe(palabra) {
    const fila = this.posicion(palabra);
    if (fila === null) throw new Error(`La palabra "${palabra}" no está en el modelo.`);
    return this.vectorDeFila(fila);
  }

  /** Producto escalar de la fila `fila` con el vector `v`. */
  producto(fila, v) {
    const d = this.dimensiones;
    const base = fila * d;
    const e = this.enteros;
    let s = 0;
    for (let j = 0; j < d; j++) s += e[base + j] * v[j];
    return s * this.escalas[fila];
  }

  /** Grupo de palabras de entrada: {palabras, vectores}. */
  grupo(palabras) {
    return { palabras, vectores: palabras.map((p) => this.vectorDe(p)) };
  }
}
