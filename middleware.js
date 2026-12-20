// Protege todo el sitio (página, vectores y /api) con un usuario y una contraseña sencillos.
// Se configuran en Vercel con las variables de entorno SITE_USER y SITE_PASSWORD
// (Settings → Environment Variables). El navegador los pide con su diálogo de usuario y
// contraseña. Sin SITE_USER vale cualquier usuario; sin SITE_PASSWORD el sitio queda abierto.

export const config = {
  matcher: "/:path*",
};

function iguales(a, b) {
  // Comparación en tiempo constante para no dar pistas por el tiempo de respuesta.
  if (a.length !== b.length) return false;
  let diferencia = 0;
  for (let i = 0; i < a.length; i++) diferencia |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diferencia === 0;
}

export default function middleware(request) {
  const contrasena = process.env.SITE_PASSWORD;
  if (!contrasena) return;
  const usuario = process.env.SITE_USER;

  const cabecera = request.headers.get("authorization") || "";
  if (cabecera.startsWith("Basic ")) {
    try {
      const decodificado = new TextDecoder().decode(
        Uint8Array.from(atob(cabecera.slice(6)), (c) => c.charCodeAt(0)));
      const separador = decodificado.indexOf(":");
      const usuarioRecibido = decodificado.slice(0, separador);
      const recibida = decodificado.slice(separador + 1);
      if (iguales(recibida, contrasena) && (!usuario || iguales(usuarioRecibido, usuario))) return;
    } catch {
      // cabecera mal formada: se vuelve a pedir la contraseña
    }
  }
  return new Response("Hace falta la contraseña.", {
    status: 401,
    headers: { "WWW-Authenticate": 'Basic realm="word-anchor", charset="UTF-8"' },
  });
}
