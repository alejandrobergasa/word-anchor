// Traduce el tablero de 25 palabras con colores a la entrada del método (objetivos, evitar,
// críticas) para cada equipo, y calcula el plan, las pistas sueltas y «Probar una pista».
//
// Para el equipo azul: objetivos = azules sin descubrir; evitar = rojas y neutrales sin
// descubrir; críticas = el asesino. Para el rojo, al revés.

import { PARAMETROS_POR_DEFECTO, buscar, evaluarCandidatas } from "./buscador.js";
import { TAMANO_IDEAL_POR_DEFECTO, crearPlan } from "./planificador.js";
import { normalizar } from "./texto.js";
import { objetivosAntesDelPrimerError, ordenarPorSimilitud } from "./verificacion.js";

export const AJUSTES_POR_DEFECTO = Object.freeze({ ...PARAMETROS_POR_DEFECTO, tamano_ideal: TAMANO_IDEAL_POR_DEFECTO });

export const EQUIPOS = ["azul", "rojo"];
export const RIVAL = { azul: "rojo", rojo: "azul" };

/** Como quitar_repetidas de puente.py: sin repetidas (ignorando tildes), en minúsculas. */
export function quitarRepetidas(palabras) {
  const vistas = new Set();
  const resultado = [];
  for (const p of palabras) {
    const clave = normalizar(p);
    if (clave && !vistas.has(clave)) { vistas.add(clave); resultado.push(p.trim().toLowerCase()); }
  }
  return resultado;
}

/** Palabras de cada grupo para un equipo. `tablero` = {palabras, colores, descubiertas}. */
export function entradaDelEquipo(tablero, equipo) {
  const objetivo = [], evitar = [], criticas = [];
  tablero.palabras.forEach((palabra, i) => {
    if (!palabra.trim() || tablero.descubiertas[i]) return;
    const color = tablero.colores[i];
    if (color === equipo) objetivo.push(palabra);
    else if (color === RIVAL[equipo] || color === "neutral") evitar.push(palabra);
    else if (color === "asesino") criticas.push(palabra);
  });
  return { objetivo: quitarRepetidas(objetivo), evitar: quitarRepetidas(evitar), criticas: quitarRepetidas(criticas) };
}

export function palabrasDesconocidas(espacio, tablero) {
  return tablero.palabras.filter((p) => p.trim() && !espacio.conoce(p));
}

function grupos(espacio, entrada) {
  return [espacio.grupo(entrada.objetivo), espacio.grupo(entrada.evitar), espacio.grupo(entrada.criticas)];
}

/** Plan y pistas sueltas de un equipo. */
export function analizarEquipo(espacio, tablero, equipo, ajustes) {
  const entrada = entradaDelEquipo(tablero, equipo);
  if (entrada.objetivo.length === 0) return { equipo, entrada, plan: null, sueltas: [] };
  const { tamano_ideal: tamanoIdeal, ...parametros } = ajustes;
  const [objetivos, evitar, criticas] = grupos(espacio, entrada);
  const evaluacion = evaluarCandidatas(espacio, objetivos, evitar, criticas, parametros.factor_critico);
  const plan = crearPlan(evaluacion, parametros, tamanoIdeal);
  const sueltas = buscar(espacio, objetivos, evitar, criticas, parametros, evaluacion);
  return { equipo, entrada, plan, sueltas, candidatas: evaluacion.palabras.length };
}

/** «Probar una pista»: orden en que alguien elegiría las palabras guiándose solo por la pista. */
export function probarPista(espacio, tablero, equipo, pista) {
  if (!espacio.conoce(pista)) throw new Error(`La palabra "${pista}" no está en el modelo.`);
  const entrada = entradaDelEquipo(tablero, equipo);
  const [objetivos, evitar, criticas] = grupos(espacio, entrada);
  const ordenadas = ordenarPorSimilitud(espacio.vectorDe(pista), objetivos, evitar, criticas);
  return {
    pista: espacio.formaCanonica(pista),
    ordenadas,
    acertadas: objetivosAntesDelPrimerError(ordenadas),
    totalObjetivos: entrada.objetivo.length,
  };
}

/** Gira una cuadrícula 5x5 (lista de 25) 90° en el sentido de las agujas del reloj. */
export function girar(lista) {
  const resultado = new Array(25);
  for (let f = 0; f < 5; f++) for (let c = 0; c < 5; c++) resultado[c * 5 + (4 - f)] = lista[f * 5 + c];
  return resultado;
}
