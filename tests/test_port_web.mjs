// Comprueba que el port a JavaScript (web/js) da los mismos planes que Python.
//
//   node tests/test_port_web.mjs [--vectores web/datos/vectores.bin]
//                                [--referencia tests/referencia_planes.json] [--estricto]
//
// La referencia la genera Python:
//   * `python exportar_web.py --referencia` -> tests/referencia_planes.json, con los vectores
//     SIN cuantizar. Las pistas pueden cambiar en casos de casi empate: el test lo acepta si el
//     plan de JavaScript es igual de bueno (mismo coste salvo diferencias de margen pequeñas)
//     y explica cada diferencia.
//   * `python tests/generar_referencia_web.py` -> con los MISMOS vectores cuantizados que usa la
//     web. Ahí el port debe coincidir exactamente (usa --estricto).

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { EspacioWeb } from "../web/js/espacio.js";
import { PARAMETROS_POR_DEFECTO, buscar, evaluarCandidatas } from "../web/js/buscador.js";
import { crearPlan } from "../web/js/planificador.js";
import { ordenarPorSimilitud } from "../web/js/verificacion.js";

const RAIZ = join(dirname(fileURLToPath(import.meta.url)), "..");
const argumentos = process.argv.slice(2);
const opcion = (nombre, porDefecto) => {
  const i = argumentos.indexOf(nombre);
  return i >= 0 ? argumentos[i + 1] : porDefecto;
};
const rutaVectores = opcion("--vectores", join(RAIZ, "web", "datos", "vectores.bin"));
const rutaReferencia = opcion("--referencia", join(RAIZ, "tests", "referencia_planes.json"));
const estricto = argumentos.includes("--estricto");

const TOLERANCIA_SIMILITUD = estricto ? 1e-4 : 0.02;   // diferencia numérica aceptable
const TOLERANCIA_MARGEN_PLAN = estricto ? 1e-4 : 0.03; // casi empate entre dos planes
const TOLERANCIA_LIMITE = 0.005;                        // pista en el límite de validez

const datos = readFileSync(rutaVectores);
const espacio = new EspacioWeb(datos.buffer.slice(datos.byteOffset, datos.byteOffset + datos.byteLength));
const referencia = JSON.parse(readFileSync(rutaReferencia, "utf8"));
const parametros = { ...PARAMETROS_POR_DEFECTO, ...referencia.parametros };
delete parametros.tamano_ideal;
const tamanoIdeal = referencia.parametros.tamano_ideal ?? 3;

const claveTurno = (pista, objetivos) => `${pista} → ${[...objetivos].sort().join("+")}`;
const margen = (r) => r.cercania - r.riesgo;
let fallos = 0, diferenciasExplicadas = 0, maxDiferencia = 0;

function costePlan(turnos, sinCubrir) {
  return {
    sinCubrir: sinCubrir.length,
    pistas: turnos.length,
    desviacion: turnos.reduce((s, t) => s + Math.abs(t.objetivos.length - tamanoIdeal), 0),
    margen: turnos.reduce((s, t) => s + t.margen, 0),
  };
}

for (const caso of referencia.casos) {
  const objetivos = espacio.grupo(caso.objetivo);
  const evitar = espacio.grupo(caso.evitar);
  const criticas = espacio.grupo(caso.criticas);
  const evaluacion = evaluarCandidatas(espacio, objetivos, evitar, criticas, parametros.factor_critico);
  const plan = crearPlan(evaluacion, parametros, tamanoIdeal);
  const problemas = [];

  // 1. Pistas y grupos del plan.
  const turnosPy = caso.plan.turnos.map((t) => ({ pista: t.pista.palabra, objetivos: t.pista.objetivos_cubiertos,
                                                   margen: margen(t.pista), turno: t }));
  const turnosJs = plan.turnos.map((t) => ({ pista: t.pista.palabra, objetivos: t.pista.objetivos_cubiertos,
                                             margen: margen(t.pista), turno: t }));
  const clavesPy = turnosPy.map((t) => claveTurno(t.pista, t.objetivos));
  const clavesJs = turnosJs.map((t) => claveTurno(t.pista, t.objetivos));
  const mismoPlan = clavesPy.length === clavesJs.length && clavesPy.every((c) => clavesJs.includes(c))
    && [...caso.plan.sin_cubrir].sort().join() === [...plan.sin_cubrir].sort().join();

  if (mismoPlan) {
    for (const tp of turnosPy) {
      const tj = turnosJs.find((t) => t.pista === tp.pista);
      const d = Math.abs(tj.margen - tp.margen);
      maxDiferencia = Math.max(maxDiferencia, d);
      if (d > TOLERANCIA_SIMILITUD) problemas.push(`margen de "${tp.pista}": ${tp.margen.toFixed(4)} vs ${tj.margen.toFixed(4)}`);
      if (estricto && tj.turno.aciertos_simulados !== tp.turno.aciertos_simulados)
        problemas.push(`aciertos simulados de "${tp.pista}" distintos`);
    }
    if (clavesPy.join() !== clavesJs.join()) {
      diferenciasExplicadas++;
      console.log(`  ${caso.nombre}: mismas pistas en otro orden (márgenes casi iguales).`);
    }
  } else {
    // ¿Es un casi empate? Se valora el plan de Python con los vectores de la web.
    const filaDe = new Map(evaluacion.palabras.map((p, f) => [p, f]));
    const turnosPyEnJs = turnosPy.map((t) => {
      const f = filaDe.get(t.pista);
      if (f === undefined) return null;
      const indices = t.objetivos.map((o) => caso.objetivo.indexOf(o));
      return { ...t, margen: margen(evaluacion.resultado(f, indices, parametros)) };
    });
    const cPy = costePlan(turnosPy, caso.plan.sin_cubrir);
    const cJs = costePlan(turnosJs, plan.sin_cubrir);
    const mismaEstructura = cPy.sinCubrir === cJs.sinCubrir && cPy.pistas === cJs.pistas && cPy.desviacion === cJs.desviacion;
    const margenPyEnJs = turnosPyEnJs.every(Boolean) ? costePlan(turnosPyEnJs, caso.plan.sin_cubrir).margen : NaN;
    const explicacion = [
      `    Python:     ${clavesPy.join(" | ")}${caso.plan.sin_cubrir.length ? `  (sin pista: ${caso.plan.sin_cubrir.join(", ")})` : ""}`,
      `    JavaScript: ${clavesJs.join(" | ")}${plan.sin_cubrir.length ? `  (sin pista: ${plan.sin_cubrir.join(", ")})` : ""}`,
      `    margen total: Python ${cPy.margen.toFixed(4)} | JavaScript ${cJs.margen.toFixed(4)} | plan de Python con los vectores de la web ${margenPyEnJs.toFixed(4)}`,
    ];
    // Holgura de validez de una pista para un grupo con los vectores de la web: si está muy cerca
    // de 0, la cuantización puede hacer que la pista sea válida en un lado y no en el otro.
    const holgura = (pista, objetivosGrupo) => {
      const f = filaDe.get(pista);
      if (f === undefined) return null;
      const minimo = Math.min(...objetivosGrupo.map((o) => evaluacion.simObjetivos[f][caso.objetivo.indexOf(o)]));
      return Math.min(minimo - evaluacion.riesgo[f] - parametros.margen_minimo, minimo - parametros.suelo_de_ruido);
    };
    const soloJs = turnosJs.filter((t) => !clavesPy.includes(claveTurno(t.pista, t.objetivos)));
    const soloPy = turnosPy.filter((t) => !clavesJs.includes(claveTurno(t.pista, t.objetivos)));
    const limites = [...soloJs, ...soloPy].map((t) => ({ t, h: holgura(t.pista, t.objetivos) }));
    for (const { t, h } of limites) {
      explicacion.push(`    "${t.pista}" (${t.objetivos.join("+")}): en ${soloJs.includes(t) ? "JavaScript" : "Python"}; `
        + `holgura de validez con los vectores de la web ${h === null ? "?" : h.toFixed(4)}`);
    }
    const enElLimite = limites.filter(({ h }) => h !== null && Math.abs(h) <= TOLERANCIA_LIMITE);
    const casiEmpate = mismaEstructura && Math.abs(cPy.margen - cJs.margen) <= TOLERANCIA_MARGEN_PLAN;
    if (!estricto && (casiEmpate || enElLimite.length > 0)) {
      diferenciasExplicadas++;
      console.log(`  ${caso.nombre}: pistas distintas, explicado por la cuantización: `
        + (enElLimite.length
          ? `${enElLimite.map(({ t }) => `"${t.pista}" para ${t.objetivos.join("+")}`).join(", ")} está justo en el `
            + "límite de validez (margen mínimo o suelo de ruido): en un lado es válida y en el otro no, "
            + "y el resto del reparto se rehace a partir de ahí."
          : `casi empate (misma cantidad de pistas, objetivos cubiertos y tamaños; el margen total difiere en `
            + `${Math.abs(cPy.margen - cJs.margen).toFixed(4)}).`));
      console.log(explicacion.join("\n"));
    } else {
      problemas.push("plan distinto:\n" + explicacion.join("\n"));
    }
  }

  // 2. Búsqueda de pistas sueltas: las primeras deben coincidir (salvo casi empates).
  const busqueda = buscar(espacio, objetivos, evitar, criticas, parametros, evaluacion);
  const n = Math.min(5, caso.busqueda.length);
  const primerasPy = caso.busqueda.slice(0, n).map((r) => r.palabra);
  const primerasJs = busqueda.slice(0, n).map((r) => r.palabra);
  if (primerasPy.join() !== primerasJs.join()) {
    const mensaje = `búsqueda (5 primeras): Python ${primerasPy.join(", ")} | JavaScript ${primerasJs.join(", ")}`;
    if (estricto) problemas.push(mensaje);
    else console.log(`  ${caso.nombre}: ${mensaje} (orden de puntuaciones casi iguales)`);
  }

  // 3. «Probar una pista»: mismas similitudes para cada palabra del tablero.
  for (const v of caso.verificaciones) {
    if (!espacio.conoce(v.pista)) { problemas.push(`la pista "${v.pista}" no está en el archivo de vectores`); continue; }
    const ordenJs = ordenarPorSimilitud(espacio.vectorDe(v.pista), objetivos, evitar, criticas);
    const simJs = new Map(ordenJs.map((p) => [p.palabra, p.similitud]));
    for (const [palabra, , similitud] of v.orden) {
      const d = Math.abs(simJs.get(palabra) - similitud);
      maxDiferencia = Math.max(maxDiferencia, d);
      if (d > TOLERANCIA_SIMILITUD) problemas.push(`similitud ${v.pista}-${palabra}: ${similitud} vs ${simJs.get(palabra)}`);
    }
  }

  if (problemas.length) {
    fallos++;
    console.log(`✗ ${caso.nombre}\n  - ${problemas.join("\n  - ")}`);
  } else {
    console.log(`✓ ${caso.nombre}: ${clavesJs.join(" | ")}`);
  }
}

console.log(`\n${referencia.casos.length - fallos}/${referencia.casos.length} casos correctos`
  + `${diferenciasExplicadas ? `, ${diferenciasExplicadas} con diferencias de pistas explicadas por la cuantización` : ""}`
  + `; diferencia numérica máxima ${maxDiferencia.toExponential(2)}.`);
process.exit(fallos ? 1 : 0);
