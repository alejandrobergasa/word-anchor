// Lectura de la foto de la carta de colores (5x5) en el navegador, con canvas.
// Clasifica cada píxel por su tono (HSV) en azul, rojo, neutral (beige) o asesino (negro),
// localiza la cuadrícula por la densidad de píxeles de color y vota en el centro de cada casilla.

export const COLORES = ["azul", "rojo", "neutral", "asesino"];
const OTRO = -1;

export function rgbAHsv(r, g, b) {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
  let h = 0;
  if (d > 0) {
    if (max === r) h = ((g - b) / d) % 6;
    else if (max === g) h = (b - r) / d + 2;
    else h = (r - g) / d + 4;
    h *= 60;
    if (h < 0) h += 360;
  }
  return [h, max === 0 ? 0 : d / max, max];
}

/** 0 azul, 1 rojo, 2 neutral, 3 asesino, -1 otra cosa. */
export function clasificarPixel(r, g, b) {
  const [h, s, v] = rgbAHsv(r, g, b);
  if (v < 0.22) return 3;
  if (s > 0.35 && v > 0.25 && h >= 185 && h <= 265) return 0;
  if (s > 0.4 && v > 0.3 && (h <= 20 || h >= 330)) return 1;
  if (h >= 18 && h <= 65 && s >= 0.12 && s <= 0.55 && v > 0.5) return 2;
  return OTRO;
}

function limitesPorDensidad(cuentas, umbralRelativo) {
  const max = Math.max(...cuentas);
  if (max === 0) return null;
  const umbral = max * umbralRelativo;
  let a = 0, b = cuentas.length - 1;
  while (a < b && cuentas[a] < umbral) a++;
  while (b > a && cuentas[b] < umbral) b--;
  return [a, b + 1];
}

/**
 * @param {{data: Uint8ClampedArray, width: number, height: number}} imagen
 * @returns {{colores: string[], caja: number[], confianza: number[]}}
 */
export function leerCarta(imagen) {
  const { data, width: w, height: h } = imagen;
  const clases = new Int8Array(w * h);
  const filas = new Array(h).fill(0), columnas = new Array(w).fill(0);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const c = clasificarPixel(data[i], data[i + 1], data[i + 2]);
      clases[y * w + x] = c;
      // Solo azul, rojo y neutral marcan la cuadrícula (el marco de la carta suele ser negro).
      if (c >= 0 && c <= 2) { filas[y]++; columnas[x]++; }
    }
  }
  const ly = limitesPorDensidad(filas, 0.25), lx = limitesPorDensidad(columnas, 0.25);
  if (!ly || !lx) throw new Error("No se encuentra la carta de colores en la foto.");
  const [y0, y1] = ly, [x0, x1] = lx;
  const ancho = (x1 - x0) / 5, alto = (y1 - y0) / 5;

  const colores = [], confianza = [];
  for (let f = 0; f < 5; f++) {
    for (let c = 0; c < 5; c++) {
      const votos = [0, 0, 0, 0];
      const ya = Math.floor(y0 + (f + 0.25) * alto), yb = Math.ceil(y0 + (f + 0.75) * alto);
      const xa = Math.floor(x0 + (c + 0.25) * ancho), xb = Math.ceil(x0 + (c + 0.75) * ancho);
      for (let y = ya; y < yb; y++) for (let x = xa; x < xb; x++) {
        const k = clases[y * w + x];
        if (k >= 0) votos[k]++;
      }
      const total = votos.reduce((a, b) => a + b, 0);
      const mejor = votos.indexOf(Math.max(...votos));
      colores.push(total ? COLORES[mejor] : "neutral");
      confianza.push(total ? votos[mejor] / total : 0);
    }
  }
  return { colores, caja: [x0, y0, x1, y1], confianza };
}

/** Dibuja la imagen en un canvas reducido (lado máximo `lado`) y devuelve su ImageData. */
export async function imagenDeArchivo(archivo, lado = 320) {
  const bitmap = await createImageBitmap(archivo);
  const escala = Math.min(1, lado / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * escala);
  canvas.height = Math.round(bitmap.height * escala);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}
