"""Figuras PDF vectoriales sin dependencias (el entorno no tiene matplotlib y no se instalan paquetes). Solo dibuja: recibe series y devuelve bytes.
Paleta categórica validada (azul, naranja, aqua, amarillo) en orden fijo, con trazo distinto y rótulo directo: la identidad no depende solo del color."""
import numpy as np
COLOR, TRAZO = ("#257de0", "#f47230", "#00b894", "#f2a600"), ("", "6 3", "2 2", "8 3 2 3")
TINTA, GRIS, REJA = "#191919", "#666666", "#e3e3e3"
def _rgb(h, t=0.0): return " ".join(f"{(int(h[i:i + 2], 16) / 255) * (1 - t) + t:.3f}" for i in (1, 3, 5))
def _ancho(s, z): return .5 * z * len(s)

class Lienzo:
    def __init__(s, w, h): s.w, s.h, s.c = w, h, []
    def linea(s, x, y, color=TINTA, g=.6, trazo=""): s.c.append(f"q {_rgb(color)} RG {g} w 1 j [{trazo}] 0 d " + " ".join(f"{a:.2f} {b:.2f} {'l' if i else 'm'}" for i, (a, b) in enumerate(zip(x, y))) + " S Q")
    def poligono(s, x, y, color, t=0.0): s.c.append(f"q {_rgb(color, t)} rg " + " ".join(f"{a:.2f} {b:.2f} {'l' if i else 'm'}" for i, (a, b) in enumerate(zip(x, y))) + " h f Q")
    def texto(s, x, y, t, z=8, color=TINTA, ancla="i", vert=False, negrita=False):
        d = {"i": 0, "c": .5, "d": 1}[ancla] * _ancho(t, z); e = t.encode("cp1252", "replace").decode("latin-1").replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)"); m = f"0 1 -1 0 {x:.2f} {y - d:.2f}" if vert else f"1 0 0 1 {x - d:.2f} {y:.2f}"
        s.c.append(f"BT {_rgb(color)} rg /F{2 if negrita else 1} {z} Tf {m} Tm ({e}) Tj ET")
    def pdf(s):
        c = "\n".join(s.c).encode("latin-1"); f = lambda n: f"<< /Type /Font /Subtype /Type1 /BaseFont /{n} /Encoding /WinAnsiEncoding >>".encode()
        O = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {s.w} {s.h}] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>".encode(), b"<< /Length %d >>\nstream\n" % len(c) + c + b"\nendstream", f("Helvetica"), f("Helvetica-Bold")]
        b, p = b"%PDF-1.4\n", []
        for i, o in enumerate(O, 1): p.append(len(b)); b += b"%d 0 obj\n" % i + o + b"\nendobj\n"
        return b + b"xref\n0 %d\n0000000000 65535 f \n" % (len(O) + 1) + b"".join(b"%010d 00000 n \n" % x for x in p) + b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(O) + 1, len(b))

def _marcas(a, b, log):
    if log: return [10.0 ** k for k in range(int(np.ceil(np.log10(a) - 1e-9)), int(np.floor(np.log10(b) + 1e-9)) + 1)]
    p = 10 ** np.floor(np.log10((b - a) / 4)); p *= min((1, 2, 5, 10), key=lambda m: abs((b - a) / (p * m) - 5)); return [float(v) + 0.0 for v in np.arange(np.ceil(a / p - 1e-9), b / p + 1e-9) * p]   # + 0.0 evita "-0"

def figura(paneles, ancho=468, alto=250, nota=""):
    """paneles: [{titulo, xlab, ylab, xlim, ylim, log, series: [{nombre, x, y, lo, hi, puntos}], xticks: [(x, texto)], ref: y}]. Un eje y por panel."""
    L, n = Lienzo(ancho, alto), len(paneles); W = ancho / n
    for j, p in enumerate(paneles):
        x0, x1, y0, y1 = j * W + 42, (j + 1) * W - 12, 40 + 10 * bool(nota), alto - 42; (a, b), (c, d), lg = p["xlim"], p["ylim"], p.get("log", False); fx = lambda v: np.log10(v) if lg else np.asarray(v, float)
        X = lambda v: x0 + (fx(np.asarray(v, float)) - fx(a)) / (fx(b) - fx(a)) * (x1 - x0); Y = lambda v: y0 + (np.asarray(v, float) - c) / (d - c) * (y1 - y0)
        L.texto(x0, alto - 14, p["titulo"], 9, negrita=True); L.texto((x0 + x1) / 2, y0 - 26, p["xlab"], 8, GRIS, "c")
        if p.get("ylab"): L.texto(j * W + 12, (y0 + y1) / 2, p["ylab"], 8, GRIS, "c", vert=True)
        for v in _marcas(c, d, False): L.linea([x0, x1], [Y(v)] * 2, REJA, .5); L.texto(x0 - 4, Y(v) - 2.5, f"{v:.4g}", 7, GRIS, "d")
        for v, t in p.get("xticks") or [(v, f"{v:g}") for v in _marcas(a, b, lg)]: L.texto(float(X(v)), y0 - 12, t, 7, GRIS, "c")
        L.linea([x0, x1], [y0, y0], GRIS, .6)
        if p.get("ref") is not None: L.linea([x0, x1], [Y(p["ref"])] * 2, GRIS, .6, "3 2")
        S = p["series"]
        for i, s in enumerate(S):
            x, y = np.asarray(s["x"], float), np.asarray(s["y"], float); ok = np.isfinite(y)
            if s.get("lo") is not None: lo, hi = (np.clip(np.asarray(s[k], float), c, d) for k in ("lo", "hi")); q = ok & np.isfinite(lo) & np.isfinite(hi); L.poligono(np.r_[X(x[q]), X(x[q])[::-1]], np.r_[Y(lo[q]), Y(hi[q])[::-1]], COLOR[i], .82)
        px = x0
        for i, s in enumerate(S):
            x, y = np.asarray(s["x"], float), np.asarray(s["y"], float); ok = np.isfinite(y)
            if s.get("puntos"):
                r = s["puntos"]
                for u, v in zip(X(x[ok]), Y(y[ok])): L.poligono([u - r, u, u + r, u], [v, v + r, v, v - r], COLOR[i])
            elif ok.any(): L.linea(X(x[ok]), Y(np.clip(y[ok], c, d)), COLOR[i], 1.6, TRAZO[i])
            if len(S) > 1 and j == 0:      # una sola leyenda: todos los paneles comparten series
                if s.get("puntos"): L.poligono([px + 5, px + 8, px + 11, px + 8], [alto - 28, alto - 25, alto - 28, alto - 31], COLOR[i])
                else: L.linea([px, px + 16], [alto - 28] * 2, COLOR[i], 1.8, TRAZO[i])
                L.texto(px + 20, alto - 30.5, s["nombre"], 7.5); px += 30 + _ancho(s["nombre"], 7.5)
    if nota: L.texto(8, 8, nota, 7, GRIS)
    return L.pdf()
