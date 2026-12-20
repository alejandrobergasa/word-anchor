// Port de verificacion.py: ordena todas las palabras de entrada por similitud con una pista.

export const CATEGORIA_OBJETIVO = "objetivo";
export const CATEGORIA_EVITAR = "evitar";
export const CATEGORIA_CRITICA = "crítica";

function producto(a, b) {
  let s = 0;
  for (let j = 0; j < a.length; j++) s += a[j] * b[j];
  return s;
}

export function ordenarPorSimilitud(vectorPista, objetivos, evitar, criticas) {
  const palabras = [];
  for (const [categoria, grupo] of [[CATEGORIA_OBJETIVO, objetivos], [CATEGORIA_EVITAR, evitar],
                                    [CATEGORIA_CRITICA, criticas]]) {
    grupo.palabras.forEach((palabra, i) => {
      palabras.push({ palabra, categoria, similitud: producto(grupo.vectores[i], vectorPista) });
    });
  }
  return palabras.sort((a, b) => b.similitud - a.similitud);
}

export function objetivosAntesDelPrimerError(ordenadas) {
  let cantidad = 0;
  for (const p of ordenadas) {
    if (p.categoria !== CATEGORIA_OBJETIVO) break;
    cantidad++;
  }
  return cantidad;
}
