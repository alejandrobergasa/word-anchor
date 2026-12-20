// Port de planificador.py: reparte TODOS los objetivos en una secuencia de pistas.
// Mismo método (ver el docstring de planificador.py).

import { cercaniaDelGrupo } from "./buscador.js";

export const TAMANO_IDEAL_POR_DEFECTO = 3;
export const PISTAS_GUARDADAS_POR_GRUPO = 5;
export const ALTERNATIVAS_MOSTRADAS = 3;

function* combinaciones(n, k, inicio = 0, prefijo = []) {
  if (prefijo.length === k) { yield prefijo; return; }
  for (let i = inicio; i < n; i++) yield* combinaciones(n, k, i + 1, [...prefijo, i]);
}

/** Map (máscara de bits del grupo -> mejores pistas), en el mismo orden que el dict de Python. */
export function calcularOpcionesPorGrupo(evaluacion, parametros) {
  const cantidadObjetivos = evaluacion.objetivos.palabras.length;
  const tamanoMaximo = Math.min(parametros.tamano_maximo_subconjunto, cantidadObjetivos);
  const opciones = new Map();
  const filas = evaluacion.palabras.length;

  for (let tamano = 1; tamano <= tamanoMaximo; tamano++) {
    for (const indices of combinaciones(cantidadObjetivos, tamano)) {
      const validas = [];   // [margen, fila]
      for (let f = 0; f < filas; f++) {
        const so = evaluacion.simObjetivos[f];
        const del_grupo = indices.map((j) => so[j]);
        const minimo = Math.min(...del_grupo);
        const riesgo = evaluacion.riesgo[f];
        if (minimo - riesgo >= parametros.margen_minimo && minimo >= parametros.suelo_de_ruido) {
          validas.push([cercaniaDelGrupo(del_grupo, parametros.peso_media) - riesgo, f]);
        }
      }
      if (validas.length === 0) continue;
      validas.sort((a, b) => b[0] - a[0]);
      const mascara = indices.reduce((m, j) => m | (1 << j), 0);
      opciones.set(mascara, validas.slice(0, PISTAS_GUARDADAS_POR_GRUPO)
        .map(([, f]) => evaluacion.resultado(f, indices, parametros)));
    }
  }
  return opciones;
}

function coste(pistas, sinCubrir, tamanoIdeal) {
  let desviacion = 0, margenTotal = 0;
  for (const p of pistas) {
    desviacion += Math.abs(p.objetivos_cubiertos.length - tamanoIdeal);
    margenTotal += p.cercania - p.riesgo;
  }
  return [sinCubrir.length, pistas.length, desviacion, -margenTotal];
}

function menor(a, b) {
  for (let i = 0; i < a.length; i++) {
    if (a[i] < b[i]) return true;
    if (a[i] > b[i]) return false;
  }
  return false;
}

/** Mejor reparto de los objetivos en grupos: {pistas, sinCubrir}. Programación dinámica. */
export function elegirPistas(opciones, objetivos, tamanoIdeal) {
  const memo = new Map([[0, { pistas: [], sinCubrir: [] }]]);
  const grupos = [...opciones.entries()];

  const mejorPlan = (pendientes) => {
    if (memo.has(pendientes)) return memo.get(pendientes);
    let primero = 0;
    while (!(pendientes & (1 << primero))) primero++;
    const bitPrimero = 1 << primero;

    const resto = mejorPlan(pendientes & ~bitPrimero);
    let mejor = { pistas: resto.pistas, sinCubrir: [...resto.sinCubrir, objetivos[primero]] };
    let costeMejor = coste(mejor.pistas, mejor.sinCubrir, tamanoIdeal);

    for (const [grupo, pistasPosibles] of grupos) {
      if (!(grupo & bitPrimero) || (grupo & ~pendientes)) continue;
      const delResto = mejorPlan(pendientes & ~grupo);
      const usadas = new Set(delResto.pistas.map((p) => p.palabra));
      const pista = pistasPosibles.find((p) => !usadas.has(p.palabra));
      if (!pista) continue;
      const propuesta = { pistas: [pista, ...delResto.pistas], sinCubrir: delResto.sinCubrir };
      const costePropuesta = coste(propuesta.pistas, propuesta.sinCubrir, tamanoIdeal);
      if (menor(costePropuesta, costeMejor)) { mejor = propuesta; costeMejor = costePropuesta; }
    }
    memo.set(pendientes, mejor);
    return mejor;
  };

  return mejorPlan((1 << objetivos.length) - 1);
}

/** Simula a un jugador que ordena el tablero restante solo por similitud con la pista. */
function simularTurno(evaluacion, fila, pendientes, objetivosDelGrupo) {
  const tablero = [];
  evaluacion.objetivos.palabras.forEach((palabra, j) => {
    if (pendientes.has(palabra)) tablero.push([evaluacion.simObjetivos[fila][j], palabra, true]);
  });
  evaluacion.evitar.palabras.forEach((palabra, j) => tablero.push([evaluacion.simEvitar[fila][j], palabra, false]));
  evaluacion.criticas.palabras.forEach((palabra, j) => tablero.push([evaluacion.simCriticas[fila][j], palabra, false]));
  tablero.sort((a, b) => b[0] - a[0]);   // estable, como sorted() de Python

  let aciertos = 0;
  for (const [similitud, palabra, esObjetivo] of tablero) {
    if (!esObjetivo) return { aciertos, primerError: palabra, similitudDelError: similitud };
    if (objetivosDelGrupo.includes(palabra)) aciertos++;
  }
  return { aciertos, primerError: null, similitudDelError: 0 };
}

/** Plan completo: pistas elegidas, ordenadas y simuladas turno a turno. */
export function crearPlan(evaluacion, parametros, tamanoIdeal = TAMANO_IDEAL_POR_DEFECTO) {
  const objetivos = evaluacion.objetivos.palabras;
  if (objetivos.length > 30) throw new Error("Demasiados objetivos para el plan.");
  const opciones = calcularOpcionesPorGrupo(evaluacion, parametros);
  const { pistas, sinCubrir } = elegirPistas(opciones, objetivos, tamanoIdeal);

  const ordenadas = [...pistas].sort((a, b) => (b.cercania - b.riesgo) - (a.cercania - a.riesgo));
  const delPlan = new Set(ordenadas.map((p) => p.palabra));
  const filaDe = new Map(evaluacion.palabras.map((p, f) => [p, f]));
  const pendientes = new Set(objetivos.filter((o) => !sinCubrir.includes(o)));

  const turnos = ordenadas.map((pista) => {
    const mascara = pista.objetivos_cubiertos.reduce((m, o) => m | (1 << objetivos.indexOf(o)), 0);
    const alternativas = opciones.get(mascara).map((p) => p.palabra)
      .filter((p) => !delPlan.has(p)).slice(0, ALTERNATIVAS_MOSTRADAS);
    const sim = simularTurno(evaluacion, filaDe.get(pista.palabra), pendientes, pista.objetivos_cubiertos);
    for (const o of pista.objetivos_cubiertos) pendientes.delete(o);
    return {
      pista,
      alternativas,
      aciertos_simulados: sim.aciertos,
      primer_error: sim.primerError,
      similitud_del_error: sim.similitudDelError,
    };
  });
  return { turnos, sin_cubrir: sinCubrir };
}
