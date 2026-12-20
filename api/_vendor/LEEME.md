# Código de terceros

`rapidocr_onnxruntime/` es el paquete [RapidOCR](https://github.com/RapidAI/RapidOCR) 1.4.4
(licencia Apache 2.0), copiado tal cual desde su wheel de PyPI, con sus modelos ONNX.

Se incluye aquí en vez de instalarlo con pip porque su paquete depende de `opencv-python`,
que necesita librerías gráficas (libGL) que no existen en las funciones de Vercel. Copiado,
usa `opencv-python-headless`, que se instala desde `requirements.txt`.
