# puente: búsqueda semántica de palabras en español

Dadas unas palabras **objetivo** y otras **a evitar** (algunas **críticas**), encuentra palabras
del español cercanas a varios objetivos a la vez y lejanas a las que hay que evitar.

## Instalación

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
.venv\Scripts\activate          # en Linux/macOS: source .venv/bin/activate
pip install -r requirements-local.txt
```

(`requirements.txt` contiene solo las dependencias de la función de OCR de la versión web.)

La **primera ejecución descarga dos modelos** y los guarda en `~/.cache/puente`: fastText `cc.es.300`
(sus 1.000.000 de palabras más frecuentes, unos 600 MB) y ConceptNet Numberbatch en español (se leen
~1 GB del archivo multilingüe y se guarda solo la parte española, unos 600 MB). Tarda unos minutos.
Las siguientes ejecuciones usan ese caché y tardan unos segundos. Puedes cambiar la carpeta con
`--cache-dir` o la variable de entorno `PUENTE_CACHE`. Con `--sin-numberbatch` solo se usa fastText.

## Uso

Con un JSON (`"criticas"` y `"evitar"` son opcionales):

```bash
python puente.py --json ejemplos/ejemplo1_mar.json
```

```json
{
  "objetivo": ["luna", "playa", "ola", "barco", "estrella"],
  "evitar": ["hospital", "banco", "lápiz", "tren"],
  "criticas": ["piscina"]
}
```

O con argumentos (si se combinan con `--json`, los argumentos sustituyen a la lista correspondiente):

```bash
python puente.py --objetivo luna playa ola --evitar banco tren --critica piscina
```

Las tildes y mayúsculas no importan: `LAPIZ` se entiende como `lápiz`.

| Opción | Por defecto | Significado |
|---|---|---|
| `--margen-minimo` | 0.05 | Margen mínimo de seguridad: el objetivo más débil debe superar a la palabra a evitar más peligrosa en al menos esto |
| `--max-subconjunto` | 4 | Máximo de objetivos que puede cubrir una candidata |
| `--factor-critico` | 3 | Multiplicador del riesgo de las palabras críticas |
| `--suelo-de-ruido` | 0.10 | Similitud mínima con cada objetivo cubierto, solo para descartar coincidencias de azar |
| `--peso-cobertura` | 3 | Exponente que premia cubrir más objetivos (1 = lineal; más alto = más cobertura) |
| `--llm`, `--llm-modelo`, `--llm-asociaciones`, `--llm-puentes` | – / claude-opus-5-6 / 40 / 50 | Asociaciones y puentes de un modelo de lenguaje (ver abajo) |
| `--swow`, `--peso-humanas`, `--peso-llm`, `--peso-puentes` | – / 1.0 / 0.5 / 0.5 | Asociaciones humanas SWOW y pesos de cada fuente (`--peso-puentes 0` desactiva los puentes) |
| `--top` | 10 | Número de resultados |
| `--peso-media` | 0.35 | Cuánto cuenta la similitud media con los objetivos cubiertos, además de la del menos cercano (0 = solo el menos cercano) |
| `--sin-numberbatch`, `--peso-numberbatch` | – / 0.5 | Usar solo fastText; o peso de Numberbatch frente a fastText (entre 0 y 1) |
| `--zipf-minimo` | 3.0 | Frecuencia mínima de las candidatas (escala Zipf de `wordfreq`); más alto = palabras más comunes. Con 3.0 quedan unas 10.500 |
| `--tamano-vocabulario` | 50000 | Máximo de palabras candidatas (el filtro de frecuencia deja bastantes menos) |
| `--verificar PALABRA` | – | Modo verificación (ver abajo) |
| `--plan`, `--tamano-ideal` | – / 3 | Modo plan de juego: secuencia de pistas que cubre todos los objetivos (ver abajo) |
| `--rehacer-cache`, `--filas-cache` | – / 1000000 | Vuelve a descargar el modelo; con más filas hay más vocabulario. Si el caché tiene menos filas de las pedidas, se vuelve a descargar solo |

Todas las similitudes mostradas son coseno tras la corrección de fondo (ver más abajo).

### Cómo se puntúa

Para cada candidata y cada subconjunto de objetivos de tamaño 1 a `--max-subconjunto`:

- **cercanía** = `(1 − peso-media) × similitud con el objetivo menos cercano + peso-media × similitud
  media con los objetivos del subconjunto`.
- **riesgo** = similitud con la palabra a evitar *más* cercana (la de las críticas se multiplica por
  `--factor-critico`; las similitudes negativas cuentan como 0).
- **puntuación** = `(nº de objetivos ^ --peso-cobertura) × (cercanía − riesgo)`.
- **validez**: lo que importa es el **orden**, no la cercanía literal. Quien recibe la pista ordena
  las palabras por similitud con ella, así que "miel" sirve para "oso" aunque se parezcan poco,
  mientras "oso" quede por encima de las palabras a evitar. Por eso una candidata solo es válida si
  `similitud con el objetivo menos cercano − riesgo ≥ --margen-minimo`: el objetivo más débil debe
  quedar por encima de la palabra a evitar más peligrosa. Un único suelo absoluto,
  `--suelo-de-ruido` (0,10), descarta las coincidencias de azar (entre palabras al azar la
  similitud ronda 0 ± 0,07, y entre miles de candidatas siempre habría alguna que supere por
  casualidad a las palabras a evitar).

Si los objetivos tienen poco que ver entre sí (por ejemplo `luna`, `recoger`, `cubo`), las palabras
que enlazan varios tienen similitudes bajas (0,10-0,35). Por eso los valores por defecto son
permisivos con la cercanía y **priorizan la cobertura**: con el peso 3, una candidata que cubre 2
objetivos vale unas 3,4 veces más que una que cubre 1 con el mismo margen. A cambio, las palabras
que cubren muchos objetivos suelen estar más débilmente asociadas a cada uno. Si prefieres palabras
más "fuertes" con un solo objetivo, baja `--peso-cobertura` (1 = lineal) o sube `--suelo-de-ruido`.

Se muestra el mejor subconjunto de cada candidata. Como tanto el mínimo como la media mejoran al
cambiar un objetivo por otro más similar, el mejor subconjunto de tamaño *n* son siempre los *n*
objetivos más similares, así que no hace falta enumerar combinaciones
(un test lo comprueba contra la fuerza bruta). Se descartan las candidatas iguales, que contienen, que
están contenidas, que comparten raíz (stemmer) o que comparten 5 letras iniciales con cualquier palabra
de entrada ("mar" → "marinero", "amargo").

### Asociaciones adicionales (opcional)

Los vectores de fastText captan bien la cercanía "de diccionario" (luna–estrella), pero poco la
**cultural** (oso–miel, por Winnie the Pooh). Hay dos fuentes opcionales que suman un **bono** a la
similitud de cada candidata con cada palabra de entrada (en objetivos, evitar y críticas, así que
también avisan de riesgos). Sin ninguna de las dos, la herramienta funciona como antes.

**1. Modelo de lenguaje (`--llm`).** Pregunta a Claude (`claude-opus-5-6`) dos cosas, que se guardan
en `~/.cache/puente/llm/` (repetir una consulta no vuelve a llamar a la API):

- **Asociaciones** de cada palabra de entrada: las palabras que la gente asocia con ella, de la más
  a la menos fuerte (oso → peluche, miel, abeja…).
- **Puentes** de cada pareja de objetivos: palabras que conectan a las dos aunque sea por motivos
  distintos (luna + oso → miel, ternura, abrazo, soledad, estrella…). Se le pide que piense primero
  en lo que evoca cada palabra (expresiones hechas, cuentos, símbolos, emociones, ideas abstractas)
  y luego busque los cruces. Un puente recibe el bono con **las dos** palabras de su pareja, así que
  es la forma de que una palabra "cubra" varios objetivos por una conexión indirecta.

```powershell
$env:ANTHROPIC_API_KEY = "tu-clave"
python puente.py --objetivo luna recoger oso --evitar banco tren --critica piscina --llm
```

- La clave se lee **solo** de la variable de entorno `ANTHROPIC_API_KEY`; nunca se guarda en archivos.
  Se crea en <https://platform.claude.com>.
- **Privacidad:** con `--llm` las palabras de entrada se envían a la API de Claude (Anthropic). Por eso es
  opt-in. Claude Opus 5.6 exige que Anthropic retenga los datos 30 días.
- Bono = peso × fuerza, donde la fuerza es `1 / (1 + posición / 5)`: 1.ª palabra = 1, 6.ª = 0,5,
  21.ª = 0,2. Pesos: `--peso-llm` (0,5) para asociaciones y `--peso-puentes` (0,5) para puentes.
  `--llm-asociaciones` (40) y `--llm-puentes` (50) controlan cuántas palabras se piden. Con N objetivos
  se hacen N·(N−1)/2 consultas de puentes (10 con 5 objetivos).
- **Límite:** el modelo no siempre propone la conexión que tú tienes en mente. Por ejemplo, para
  `luna` + `oso`, `deepseek-flash` (el modelo que se usaba antes) no sugería `amor` (por
  "luna de miel" y "oso amoroso"); solo llegaba a `romance`, `ternura` y `abrazo`. Lo que no esté en su lista, solo cuenta si ya lo ven los vectores.

**2. Normas de asociación libre humanas (`--swow`).** Usa el corpus SWOW-RP (*Small World of Words*,
español rioplatense: ~13.000 palabras, 210 respuestas cada una). Es una descarga manual porque exige
registro y su licencia (CC BY-NC-ND 3.0) impide redistribuirlo y su uso comercial:

1. Regístrate (nombre y correo) en <https://smallworldofwords.org/en/project/research> y descarga
   el CSV balanceado `SWOW-RP.R70.*.csv`.
2. Úsalo con `--swow ruta\al\archivo.csv` (o define `PUENTE_SWOW`). Se leen las columnas `cue`,
   `R1`, `R2`, `R3`.

Bono = `--peso-humanas` (1,0) × √(proporción de personas que dieron esa respuesta), contando en ambos
sentidos. **Nota:** esta lectura está probada con un CSV sintético; no pude validarla con el archivo
real por el registro obligatorio. Si tiene otro formato, el error indica las columnas que faltan.

Los pesos son una primera calibración razonable (con la corrección de fondo, 0,2 es una asociación
media y 0,5 una fuerte), no un valor óptimo: ajústalos con `--peso-llm`, `--peso-puentes` y
`--peso-humanas`.

Con `--llm`, `miel` pasa a cubrir `luna`, `oso` y hasta `recoger` (salida obtenida con `deepseek-flash`, el
modelo anterior; con Claude las listas y las puntuaciones cambiarán):

```
> python puente.py --objetivo luna recoger oso --evitar banco tren --critica piscina --llm
...
Asociaciones adicionales: modelo de lenguaje (deepseek-flash) con puentes entre objetivos

#   candidata  cubre  objetivos cubiertos  puntuación  cercanía  riesgo  palabra más peligrosa (similitud)
--  ---------  -----  -------------------  ----------  --------  ------  ---------------------------------
1   miel       3      luna, oso, recoger   14.955      0.55      0.00    tren (-0.03)
2   abrazo     3      oso, recoger, luna   7.495       0.33      0.05    tren (0.05)
3   lobo       2      oso, luna            3.799       0.61      0.13    tren (0.13)
4   ternura    2      oso, luna            2.691       0.34      0.00    tren (-0.00)
5   aullido    3      luna, oso, recoger   2.330       0.18      0.10    tren (0.10)
...
```

(Sin `--llm`, `miel` no entraba en el top 10.) La salida del modelo no es determinista;
el caché fija las respuestas una vez obtenidas.

### Modo verificación

Ordena todas las palabras de entrada por similitud con una pista, para ver qué elegiría alguien
guiándose solo por ella:

```bash
python puente.py --verificar lucero --json ejemplos/ejemplo1_mar.json
```

```
Orden en que alguien elegiría las palabras guiándose solo por la pista "lucero":

#   palabra   categoría  similitud
--  --------  ---------  ---------
1   luna      objetivo   0.384
2   estrella  objetivo   0.368
3   barco     objetivo   0.041
4   ola       objetivo   0.031
5   hospital  evitar     0.012
6   tren      evitar     -0.002
7   playa     objetivo   -0.013
8   lápiz     evitar     -0.016
9   banco     evitar     -0.051
10  piscina   crítica    -0.067

Objetivos seguidos antes de la primera palabra que no es objetivo: 4 de 5.
Primera palabra equivocada: "hospital" (evitar).
```

### Modo plan de juego

Pensado para partidas tipo Código Secreto: en vez de pistas sueltas, reparte **todos** los objetivos
en una secuencia de pistas (idealmente de 3 palabras cada una) y las ordena de la más segura a la
menos segura:

```bash
python puente.py --plan --json ejemplos/ejemplo_partida.json
```

Hay más tableros de prueba (9 objetivos, 15 a evitar, 1 crítica) en `ejemplos/partida_01.json` a
`ejemplos/partida_05.json` y en `ejemplos/ejemplo_codigo_secreto.json`.

```
Plan de juego: 3 pistas para 9 de 9 objetivos (3 + 3 + 3). Orden: de la pista más segura a la menos segura.

turno  pista    objetivos que cubre     cercanía  riesgo  palabra más peligrosa (similitud)  simulación  pistas alternativas
-----  -------  ----------------------  --------  ------  ---------------------------------  ----------  --------------------------
1      tortuga  oso, playa, pirata      0.18      0.04    globo (0.04)                       3 de 3      tiburón, cangrejo, ballena
2      mar      barco, ola, luna        0.24      0.11    globo (0.11)                       3 de 3      marea
3      reina    corona, estrella, miel  0.15      0.04    nieve (0.04)                       3 de 3      -
```

El reparto se elige, por este orden de prioridad: (1) dejar el menor número de objetivos sin pista,
(2) usar el menor número de pistas, (3) acercarse al tamaño de grupo `--tamano-ideal`, (4) mayor
margen total. La columna *simulación* comprueba, turno a turno (sin los objetivos ya acertados),
cuántas palabras del grupo elegiría antes de equivocarse alguien que solo se guía por la pista.
Las pistas alternativas valen para el mismo grupo. Se combina con `--llm`, `--margen-minimo`,
`--max-subconjunto`, etc.

## Por qué fastText

Se compararon fastText (`cc.es.300`) y tres modelos de sentence-transformers, desde el pequeño
`paraphrase-multilingual-MiniLM-L12-v2` hasta los grandes `intfloat/multilingual-e5-large` y
`BAAI/bge-m3` (560 M de parámetros), con las mismas reglas de puntuación y filtros:

- **Asociación de parejas** (41 parejas como luna–estrella o médico–hospital; percentil medio de la
  pareja correcta entre 3.000 palabras): fastText **99,3 %**, e5-large 91,7 %, mpnet 81,8 %, bge-m3 85,1 %.
- **Palabras puente** (23 casos como `rey + ajedrez → torre/peón`; posición del mejor puente correcto
  entre ~6.000 palabras, puntuando por la similitud mínima a los objetivos): fastText mediana **2**
  (el puente siempre entre las 50 primeras); e5-large mediana 28; mpnet mediana 32.
- **Combinaciones** (promediar fastText con e5-large y/o mpnet) y **penalizar palabras "hub"** (CSLS)
  tampoco mejoraron a fastText solo.

Los modelos de frases están entrenados con oraciones completas; con una palabra aislada se apoyan en
fragmentos de la palabra (`solería` ≈ "sol") y en un contexto que no existe. fastText aprende de
co-ocurrencias de palabras, que es justo la "asociación" que buscamos, y además es instantáneo
(los vectores ya existen; un modelo grande tarda ~3 minutos en codificar 6.000 palabras en CPU).
Los benchmarks son pequeños y hechos a mano, así que son orientativos.

**Límite de cualquier modelo.** Cada palabra es un único punto del espacio. Si los objetivos tienen
poco que ver entre sí (`luna`, `recoger`, `cubo`: similitudes 0,02-0,19), no existe una palabra cercana
a todos, y la herramienta lo avisa. Con objetivos coherentes, los puentes aparecen sin problema.

**Combinación con ConceptNet Numberbatch.** fastText aprende de co-ocurrencias en texto; Numberbatch
añade conocimiento de sentido común (ConceptNet + vectores de palabras), que ayuda en enlaces como
luna–lobo u oso–miel. Sin tocar ningún modelo de lenguaje, se combinan los dos espacios (cada uno con
su corrección de fondo) como una media ponderada de cosenos (`--peso-numberbatch`, 0,5). En un banco de
30 casos hechos a mano (grupos de objetivos con pistas aceptables), el rango medio recíproco de la
primera pista correcta subió de 0,41 (solo fastText) a 0,55, y la proporción con una pista aceptable
entre las 30 primeras de 83 % a 93 %. Numberbatch solo rinde algo peor que fastText (0,37), pero se
complementan. Es un banco pequeño: orientativo.

**Corrección de fondo.** En fastText casi todas las palabras comunes tienen similitud 0,2-0,4 entre sí.
Multiplicado por el factor crítico, ese ruido descartaba todo lo razonable. Por eso se resta la media
del vocabulario y se eliminan las 3 direcciones principales (*all-but-the-top*, Mu y Viswanath, 2018).

## Vocabulario

Solo palabras **comunes**: de las 1.000.000 de palabras más frecuentes de fastText se conservan las que
existen en el diccionario de `simplemma` (elimina erratas, siglas y palabras extranjeras) y tienen
una frecuencia de uso de al menos 3,0 en la escala Zipf de `wordfreq` (`--zipf-minimo`; aprox. una
aparición por cada 100.000 palabras). Quedan unas 10.500 palabras; con un umbral más bajo entran palabras
raras como "cocuyo" o "avetoro". Además se descartan: palabras con números o símbolos, funcionales,
nombres propios, formas verbales (conjugaciones e infinitivos; se conservan participios como
"cansado"), adverbios en *-mente* y plurales/femeninos. No hay etiquetador gramatical, así que es una
aproximación: algún verbo o nombre ambiguo puede colarse o faltar. Solo se usan como candidatas las
que también tienen vector en Numberbatch.

## Ejemplos

`python ejecutar_ejemplos.py` ejecuta todos los de `ejemplos/` (aquí, los tres primeros):

```
========================= ejemplo1_mar.json =========================
Objetivo: luna, playa, ola, barco, estrella
Evitar:   hospital, banco, lápiz, tren
Críticas: piscina
Candidatas evaluadas: 10,528 | margen mínimo: 0.05 | subconjunto máximo: 4

Aviso: los objetivos están poco relacionados entre sí (similitud media 0.14; la menor, barco-estrella: 0.02).
       Es difícil que una palabra se acerque a varios a la vez; las candidatas que cubran varios tendrán poca cercanía.

#   candidata  cubre  objetivos cubiertos         puntuación  cercanía  riesgo  palabra más peligrosa (similitud)
--  ---------  -----  --------------------------  ----------  --------  ------  ---------------------------------
1   estela     4      ola, estrella, luna, barco  7.682       0.15      0.03    tren (0.03)
2   faro       4      barco, playa, luna, ola     6.751       0.15      0.05    banco (0.05)
3   ocaso      4      luna, playa, estrella, ola  5.787       0.14      0.05    piscina (0.02) [CRÍTICA]
4   tormenta   4      ola, barco, playa, luna     5.119       0.14      0.06    tren (0.06)
5   planeta    3      luna, estrella, barco       4.237       0.16      0.00    hospital (-0.00)
6   navegante  3      barco, luna, ola            4.180       0.15      0.00    lápiz (-0.02)
7   tempestad  3      ola, barco, playa           4.096       0.19      0.04    tren (0.04)
8   nube       3      luna, estrella, ola         3.940       0.17      0.02    banco (0.02)
9   astro      2      estrella, luna              3.933       0.49      0.00    hospital (-0.01)
10  aurora     3      luna, estrella, ola         3.892       0.16      0.02    hospital (0.02)

========================= ejemplo2_cocina.json =========================
Objetivo: sal, pimienta, aceite, horno, cuchillo
Evitar:   montaña, tren, libro, pared
Críticas: restaurante
Candidatas evaluadas: 10,528 | margen mínimo: 0.05 | subconjunto máximo: 4

#   candidata    cubre  objetivos cubiertos           puntuación  cercanía  riesgo  palabra más peligrosa (similitud)
--  -----------  -----  ----------------------------  ----------  --------  ------  ---------------------------------
1   canela       4      pimienta, sal, aceite, horno  12.386      0.19      0.00    libro (-0.02)
2   manteca      4      aceite, sal, pimienta, horno  11.690      0.26      0.08    restaurante (0.03) [CRÍTICA]
3   levadura     4      horno, sal, pimienta, aceite  10.823      0.17      0.00    libro (-0.01)
4   bicarbonato  4      sal, pimienta, aceite, horno  9.776       0.15      0.00    pared (-0.03)
5   molido       4      pimienta, sal, aceite, horno  9.513       0.18      0.03    restaurante (0.01) [CRÍTICA]
6   hervir       4      horno, sal, pimienta, aceite  8.603       0.17      0.04    restaurante (0.01) [CRÍTICA]
7   vinagre      3      sal, aceite, pimienta         8.527       0.41      0.09    restaurante (0.03) [CRÍTICA]
8   amoníaco     4      sal, aceite, horno, pimienta  8.468       0.13      0.00    tren (-0.02)
9   rallado      4      pimienta, sal, horno, aceite  8.402       0.19      0.06    restaurante (0.02) [CRÍTICA]
10  curado       4      sal, horno, aceite, pimienta  7.716       0.12      0.00    montaña (-0.02)

========================= ejemplo3_bosque.json =========================
Objetivo: árbol, pájaro, río, hoguera, lobo
Evitar:   ciudad, coche, ordenador, oficina
Críticas: selva
Candidatas evaluadas: 10,528 | margen mínimo: 0.05 | subconjunto máximo: 4

Aviso: los objetivos están poco relacionados entre sí (similitud media 0.06; la menor, pájaro-hoguera: -0.07).
       Es difícil que una palabra se acerque a varios a la vez; las candidatas que cubran varios tendrán poca cercanía.

#   candidata  cubre  objetivos cubiertos  puntuación  cercanía  riesgo  palabra más peligrosa (similitud)
--  ---------  -----  -------------------  ----------  --------  ------  ---------------------------------
1   cisne      3      pájaro, lobo, río    5.342       0.20      0.00    ordenador (-0.01)
2   pato       3      pájaro, lobo, río    3.938       0.15      0.00    coche (-0.06)
3   anguila    3      río, pájaro, lobo    3.045       0.11      0.00    ciudad (-0.04)
4   pez        3      pájaro, lobo, río    3.040       0.18      0.07    selva (0.02) [CRÍTICA]
5   cuervo     2      pájaro, lobo         2.907       0.37      0.00    selva (0.00) [CRÍTICA]
6   cigüeña    3      pájaro, lobo, árbol  2.755       0.14      0.04    oficina (0.04)
7   pescador   3      río, lobo, pájaro    2.105       0.14      0.06    selva (0.02) [CRÍTICA]
8   halcón     2      pájaro, lobo         2.052       0.29      0.03    ordenador (0.03)
9   conejo     2      lobo, pájaro         1.894       0.26      0.02    selva (0.01) [CRÍTICA]
10  gaviota    2      pájaro, lobo         1.771       0.22      0.00    coche (-0.00)
```

En la tabla, **riesgo** ya incluye el factor crítico, mientras que la similitud entre paréntesis es la
real. Si una palabra empieza a aparecer demasiado, prueba a subir `--margen-minimo` o
`--suelo-de-ruido`.

## Versión web (Vercel)

La carpeta `web/` es una versión estática que funciona en el navegador, sin el servidor local:
la página descarga un archivo de vectores precalculado (`web/datos/vectores.bin`, unos 20 MB) y
calcula en JavaScript la puntuación, el plan de los dos equipos y «Probar una pista», con el mismo
método y los mismos parámetros por defecto que `buscador.py`, `planificador.py` y `verificacion.py`
(el port está en `web/js/`). No usa el modo de modelo de lenguaje.

- **Tablero**: 25 casillas editables; pinceles de color (azul, rojo, neutral, asesino), casillas
  descubiertas, «✓ Acertadas» en cada pista del plan (marca su grupo como descubierto y vuelve a
  planificar), girar colores o palabras 90°, ejemplos (los de `ejemplos/`; en ellos las 8 primeras
  palabras de `evitar` se toman como rojas) y guardado automático en el navegador.
- **Equipos**: para el azul, objetivos = azules sin descubrir, evitar = rojas y neutrales sin
  descubrir, críticas = el asesino; para el rojo, al revés.
- **Foto del tablero**: la página reduce la foto (1600 px) y la envía a la función
  `api/leer_tablero.py`, que la lee con RapidOCR (copiado en `api/_vendor`) y coloca cada palabra
  en su casilla. El OCR no siempre lee las tildes; la página usa la forma más frecuente del modelo
  ("LAPIZ" → "lápiz"). Revisa las palabras tachadas.
- **Foto de la carta**: se lee en el navegador (`web/js/carta.js`): se clasifica cada píxel por su
  tono, se localiza la cuadrícula y se vota el color del centro de cada casilla. Si la carta estaba
  girada respecto al tablero, usa «Girar colores».
- **Contraseña**: `middleware.js` pide el usuario y la contraseña de las variables de entorno
  `SITE_USER` y `SITE_PASSWORD`. Para cambiarlos: Vercel → proyecto word-anchor → Settings →
  Environment Variables → Edit, y vuelve a desplegar (Deployments → ⋯ → Redeploy). Sin `SITE_USER`
  vale cualquier usuario; sin `SITE_PASSWORD` el sitio queda abierto.

### Regenerar el archivo de vectores

Hace falta el caché local de los modelos (se crea la primera vez que se ejecuta `puente.py`):

```powershell
.venv\Scripts\activate
python exportar_web.py --referencia
node tests/test_port_web.mjs
git add web/datos/vectores.bin tests/referencia_planes.json
git commit -m "Regenerar vectores de la web"
git push
```

`exportar_web.py` exporta las candidatas (las mismas que usa `puente.py` con las opciones por
defecto) y las 30.000 palabras más frecuentes de fastText (`--frecuentes`), además de las de
`ejemplos/` y `web/palabras_extra.txt` (añade ahí palabras de tablero poco frecuentes). Los vectores
van ya combinados (fastText + Numberbatch) y corregidos como en `EspacioSemantico`, cuantizados a
int8 con una escala por palabra; el archivo incluye también la lista de palabras, sus raíces (para
el filtro de parentesco) y qué palabra se elige al buscar sin tildes. Con `--referencia` guarda en
`tests/referencia_planes.json` los planes de los ejemplos calculados en Python sin cuantizar.

`tests/test_port_web.mjs` comprueba que el plan de JavaScript coincide con el de Python. Con los
mismos vectores cuantizados (`tests/test_port_web.py` lo hace en modo `--estricto`) debe coincidir
exactamente; frente a Python sin cuantizar, una pista puede cambiar cuando está justo en el límite de
validez o hay un casi empate, y el test explica cada diferencia.

### Desplegar

El proyecto de Vercel está conectado al repositorio: cada push despliega solo (la rama `main` en
producción y las demás como vista previa). La configuración está en `vercel.json`: la carpeta
`web/` se sirve tal cual y `api/leer_tablero.py` es la única función Python
(dependencias en `requirements.txt`).

Para probarla en local sin Vercel: `python -m http.server -d web` sirve la página (todo menos la
foto del tablero).

## Tests

```bash
python -m unittest discover -s tests -t .
```

`tests/test_port_web.py` se salta si no hay Node.js o `web/datos/vectores.bin`.

## Estructura

| Archivo | Contenido |
|---|---|
| `puente.py` | Línea de comandos |
| `embeddings.py` | Descarga, caché y consulta de fastText |
| `numberbatch.py` | Descarga, caché y consulta de ConceptNet Numberbatch |
| `espacio.py` | Combinación de fastText y Numberbatch en un único espacio de vectores |
| `vocabulario.py` | Filtros del vocabulario de candidatas |
| `correccion.py` | Corrección de la similitud de fondo |
| `buscador.py` | Puntuación y ranking |
| `verificacion.py` | Modo verificación |
| `planificador.py` | Modo plan de juego (reparto de objetivos en pistas) |
| `asociaciones.py` | Bono de asociación (SWOW + modelo de lenguaje) |
| `llm.py` | Cliente de Claude con caché en disco |
| `texto.py` | Normalización de tildes y parentesco entre palabras |
| `exportar_web.py` | Genera el archivo de vectores de la web y la referencia de los ejemplos |
| `espacio_web.py` | Lee el archivo de vectores de la web desde Python (para los tests) |
| `web/` | Versión web: `index.html`, `js/` (port del método, interfaz, carta de colores) |
| `api/leer_tablero.py`, `api/_ocr.py` | Función de Vercel: OCR de la foto del tablero |
| `middleware.js` | Contraseña del sitio (`SITE_PASSWORD`) |
