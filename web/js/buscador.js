// Port de buscador.py: puntúa cada candidata frente a objetivos, palabras a evitar y críticas.
// Mismo método y mismos parámetros por defecto (ver el docstring de buscador.py).

import { FiltroDeParentesco } from "./texto.js";

export const PARAMETROS_POR_DEFECTO = Object.freeze({
  margen_minimo: 0.05,             // el objetivo más débil debe superar al riesgo en al menos esto
  tamano_maximo_subconjunto: 4,    // máximo de objetivos que una candidata puede cubrir
  factor_critico: 3.0,             // multiplicador del riesgo de las palabras críticas
  suelo_de_ruido: 0.10,            // similitud mínima con cada objetivo
  peso_cobertura: 3.0,             // exponente que premia cubrir más objetivos
  peso_media: 0.35,                // parte de la cercanía que viene de la similitud media
  cantidad_resultados: 10,
});

export function cercaniaDelGrupo(similitudes, pesoMedia) {
  let minimo = Infinity, suma = 0;
  for (const s of similitudes) { if (s < minimo) minimo = s; suma += s; }
  return (1 - pesoMedia) * minimo + pesoMedia * (suma / similitudes.length);
}

function argmax(fila) {
  let mejor = 0;
  for (let j = 1; j < fila.length; j++) if (fila[j] > fila[mejor]) mejor = j;
  return mejor;
}

/**
 * Evaluación (como `Evaluacion` en Python): similitudes y riesgo de todas las candidatas
 * que no están emparentadas con la entrada. `simObjetivos[i]` es un Float64Array por candidata.
 */
export class Evaluacion {
  constructor(espacio, objetivos, evitar, criticas, factorCritico) {
    const entrada = [...objetivos.palabras, ...evitar.palabras, ...criticas.palabras];
    const filtro = new FiltroDeParentesco(entrada, espacio.raizDe);

    this.objetivos = objetivos;
    this.evitar = evitar;
    this.criticas = criticas;
    this.palabras = [];
    this.filasEspacio = [];
    this.simObjetivos = [];
    this.simEvitar = [];
    this.simCriticas = [];
    this.riesgo = [];
    this.indicePeligrosa = [];
    this.esCritica = [];

    const sims = (fila, grupo) => Float64Array.from(grupo.vectores, (v) => espacio.producto(fila, v));

    for (const fila of espacio.filasCandidatas) {
      const palabra = espacio.palabras[fila];
      if (filtro.estaEmparentada(palabra, espacio.raices[fila])) continue;
      const so = sims(fila, objetivos), se = sims(fila, evitar), sc = sims(fila, criticas);

      // Las similitudes negativas no son un riesgo (se recortan a 0).
      let riesgo = 0, indice = 0, critica = false;
      if (se.length > 0) {
        indice = argmax(se);
        riesgo = Math.max(0, se[indice]);
      }
      if (sc.length > 0) {
        const ic = argmax(sc);
        const riesgoCritico = factorCritico * Math.max(0, sc[ic]);
        critica = riesgoCritico > riesgo || se.length === 0;
        if (critica) { riesgo = riesgoCritico; indice = ic; }
      }

      this.palabras.push(palabra);
      this.filasEspacio.push(fila);
      this.simObjetivos.push(so);
      this.simEvitar.push(se);
      this.simCriticas.push(sc);
      this.riesgo.push(riesgo);
      this.indicePeligrosa.push(indice);
      this.esCritica.push(critica);
    }
  }

  /** Resultado de la candidata `fila` cubriendo exactamente esos objetivos. */
  resultado(fila, indicesObjetivos, parametros) {
    const so = this.simObjetivos[fila];
    const indices = [...indicesObjetivos].sort((a, b) => so[b] - so[a]);
    const cercania = cercaniaDelGrupo(indices.map((j) => so[j]), parametros.peso_media);
    const riesgo = this.riesgo[fila];
    const critica = this.esCritica[fila];
    const grupo = critica ? this.criticas : this.evitar;
    const simsPeligrosas = critica ? this.simCriticas[fila] : this.simEvitar[fila];
    const hayPeligro = grupo.palabras.length > 0;
    const indice = this.indicePeligrosa[fila];
    return {
      palabra: this.palabras[fila],
      objetivos_cubiertos: indices.map((j) => this.objetivos.palabras[j]),
      cercania,
      riesgo,
      puntuacion: indices.length ** parametros.peso_cobertura * (cercania - riesgo),
      palabra_peligrosa: hayPeligro ? grupo.palabras[indice] : null,
      similitud_peligrosa: hayPeligro ? simsPeligrosas[indice] : 0,
      peligrosa_es_critica: critica,
    };
  }
}

export function evaluarCandidatas(espacio, objetivos, evitar, criticas, factorCritico) {
  return new Evaluacion(espacio, objetivos, evitar, criticas, factorCritico);
}

/** Las mejores candidatas, de mayor a menor puntuación (como `buscar`). */
export function buscar(espacio, objetivos, evitar, criticas, parametros = PARAMETROS_POR_DEFECTO,
                       evaluacion = null) {
  evaluacion ??= evaluarCandidatas(espacio, objetivos, evitar, criticas, parametros.factor_critico);
  const tamanoMaximo = Math.min(parametros.tamano_maximo_subconjunto, objetivos.palabras.length);
  if (tamanoMaximo < 1) return [];

  const mejores = [];   // [puntuación, fila, orden de objetivos, tamaño]
  for (let i = 0; i < evaluacion.palabras.length; i++) {
    const so = evaluacion.simObjetivos[i];
    const orden = [...so.keys()].sort((a, b) => so[b] - so[a]);
    const riesgo = evaluacion.riesgo[i];
    let mejorPuntuacion = -Infinity, mejorTamano = 0, suma = 0;
    for (let tamano = 1; tamano <= tamanoMaximo; tamano++) {
      const minimo = so[orden[tamano - 1]];          // los n objetivos más cercanos
      suma += minimo;
      const cercania = (1 - parametros.peso_media) * minimo + parametros.peso_media * (suma / tamano);
      const margen = cercania - riesgo;
      const esValida = minimo - riesgo >= parametros.margen_minimo && minimo >= parametros.suelo_de_ruido;
      if (esValida) {
        const puntuacion = tamano ** parametros.peso_cobertura * margen;
        if (puntuacion > mejorPuntuacion) { mejorPuntuacion = puntuacion; mejorTamano = tamano; }
      }
    }
    if (mejorTamano > 0) mejores.push([mejorPuntuacion, i, orden, mejorTamano]);
  }
  mejores.sort((a, b) => b[0] - a[0]);
  return mejores.slice(0, parametros.cantidad_resultados)
    .map(([, i, orden, tamano]) => evaluacion.resultado(i, orden.slice(0, tamano), parametros));
}
