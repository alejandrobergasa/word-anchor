// Port de texto.py: normalización y filtro de parentesco léxico.
// La raíz (stemmer Snowball) de cada palabra viene precalculada en el archivo de vectores.

export const LONGITUD_PREFIJO_COMUN = 5;

export function quitarTildes(texto) {
  return texto.normalize("NFD").replace(/\p{M}/gu, "");
}

export function normalizar(palabra) {
  return quitarTildes(palabra.trim().toLowerCase());
}

export function longitudPrefijoComun(a, b) {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a[i] === b[i]) i++;
  return i;
}

/** Igual que FiltroDeParentesco de texto.py. `raizDe(palabra)` devuelve la raíz Snowball sin tildes. */
export class FiltroDeParentesco {
  constructor(palabrasDeEntrada, raizDe) {
    this.raizDe = raizDe;
    this.palabras = palabrasDeEntrada.map(normalizar);
    this.raices = palabrasDeEntrada.map(raizDe);
  }

  estaEmparentada(candidata, raizCandidata = this.raizDe(candidata)) {
    const c = normalizar(candidata);
    for (let i = 0; i < this.palabras.length; i++) {
      const p = this.palabras[i];
      if (p.includes(c) || c.includes(p)) return true;
      if (raizCandidata === this.raices[i]) return true;
      if (longitudPrefijoComun(c, p) >= LONGITUD_PREFIJO_COMUN) return true;
    }
    return false;
  }
}
