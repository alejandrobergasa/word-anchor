// Protege todo el sitio (página, vectores y /api) con una contraseña sencilla.
// La contraseña se configura en Vercel con la variable de entorno SITE_PASSWORD
// (Settings → Environment Variables). El navegador la pide con su diálogo de usuario y
// contraseña: el usuario puede ser cualquiera. Si la variable no existe, el sitio queda abierto.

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

  const cabecera = request.headers.get("authorization") || "";
  if (cabecera.startsWith("Basic ")) {
    try {
      const decodificado = new TextDecoder().decode(
        Uint8Array.from(atob(cabecera.slice(6)), (c) => c.charCodeAt(0)));
      const recibida = decodificado.slice(decodificado.indexOf(":") + 1);
      if (iguales(recibida, contrasena)) return;
    } catch {
      // cabecera mal formada: se vuelve a pedir la contraseña
    }
  }
  return new Response("Hace falta la contraseña.", {
    status: 401,
    headers: { "WWW-Authenticate": 'Basic realm="word-anchor", charset="UTF-8"' },
  });
}
