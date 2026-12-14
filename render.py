"""Compone el vídeo vertical 1080×1920 de frecuencia de plasma y audio CC0 1.0."""

from functools import lru_cache
import io
import json
import math
from pathlib import Path
import subprocess
import tokenize
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from frecuencia_plasma import (
    F_AM,
    F_SAT,
    H_ESCALA,
    N_MAX,
    THETA_RAYO_DEG,
    Z_MAX,
    densidad_chapman,
    extraer_fragmento_codigo,
    frecuencia_plasma_hz,
    matriz_transferencia_rt,
    simular,
    trazar_rayo_frecuencia,
)

RAIZ = Path(__file__).resolve().parent
VIDEO = RAIZ / "video"
ANCHO, ALTO, FPS, DURACION = 1080, 1920, 30, 45
TOTAL_CUADROS = FPS * DURACION

# Paleta de marca Reox Lab (carbón #131315, vino #80001E, dorado #CCA757) + señales del espectro
FONDO = "#131315"
PANEL = "#1b1b20"
PANEL_OSC = "#15151a"
BORDE = "#35313a"
REJILLA = "#26242b"
VINO = "#80001E"
VINO_SUAVE = "#a61c3c"
DORADO = "#CCA757"
DORADO_LUZ = "#f2d68d"
CLARO = "#f5f2eb"
SUAVE = "#beb9c2"
TURQUESA = "#2dd4c8"
TURQUESA_LUZ = "#84f5ec"
ROJO = "#ff4d6a"
ROJO_LUZ = "#ff8fa1"
NARANJA = "#ff9b42"

SIM = simular()
LINEAS_CODIGO = extraer_fragmento_codigo()

LOGO = Image.open(RAIZ / "assets/logo-v2.png").convert("RGBA")
LOGO.thumbnail((84, 84), Image.Resampling.LANCZOS)


@lru_cache(maxsize=64)
def fuente(tam, estilo="regular"):
    """Carga una fuente TrueType DejaVu legible del tamaño y estilo pedidos.

    Parámetros:
        tam: tamaño de la fuente en píxeles.
        estilo: clave de estilo ('regular', 'bold', 'serif', 'serif_bold', 'mono', 'mono_bold').

    Devuelve:
        Objeto ImageFont.FreeTypeFont listo para dibujar texto Unicode y matemático.
    """
    rutas = {
        "regular": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "serif": "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "serif_bold": "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "mono_bold": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    }
    return ImageFont.truetype(rutas[estilo], tam)


def decimal(valor, cifras=2):
    """Formatea un número flotante con coma decimal española.

    Parámetros:
        valor: número real a formatear.
        cifras: cantidad de decimales tras la coma.

    Devuelve:
        Cadena con el número redondeado y coma decimal en lugar de punto.
    """
    return f"{valor:.{cifras}f}".replace(".", ",")


def texto(d, x, y, cadena, tam, color=CLARO, estilo="regular", ancla="lt"):
    """Dibuja una o varias líneas de texto con el anclaje PIL especificado.

    Parámetros:
        d: objeto ImageDraw.ImageDraw sobre el cual dibujar.
        x: coordenada horizontal en píxeles.
        y: coordenada vertical en píxeles.
        cadena: texto (puede contener saltos de línea).
        tam: tamaño tipográfico en píxeles.
        color: color hexadecimal o tupla RGB.
        estilo: variante tipográfica ('regular', 'bold', 'mono', etc.).
        ancla: anclaje PIL ('lt', 'mm', 'rt', 'rm', etc.).

    Devuelve:
        None.
    """
    d.text((x, y), str(cadena), font=fuente(tam, estilo), fill=color, anchor=ancla)


def _crear_base():
    """Construye el lienzo base con logo v2, cabecera Reox Lab y pastilla fija.

    Parámetros:
        Ninguno.

    Devuelve:
        Imagen PIL RGB de 1080×1920 con las capas fijas presentes desde el fotograma 0.
    """
    img = Image.new("RGB", (ANCHO, ALTO), FONDO)
    d = ImageDraw.Draw(img)
    # Cabecera con logo v2 circuito dorado y marca REOX LAB
    d.rounded_rectangle((50, 32, 138, 120), radius=14, fill="#0c0b0e", outline=DORADO, width=2)
    img.paste(LOGO, (52, 34), LOGO)
    texto(d, 154, 54, "REOX LAB", 34, DORADO, "bold", "lt")
    texto(d, 1028, 76, "Frecuencia de plasma", 23, SUAVE, "regular", "rm")
    d.line((52, 134, 1028, 134), fill=VINO, width=3)
    # Pastilla «Simulado con Python» visible en todos los fotogramas
    d.rounded_rectangle((52, 148, 392, 192), radius=22, fill="#1f1419", outline=VINO_SUAVE, width=2)
    texto(d, 222, 170, "Simulado con Python", 22, CLARO, "bold", "mm")
    return img


BASE = _crear_base()


def _precalcular_iones_electrones():
    """Genera posiciones deterministas para electrones e iones dentro de la banda ionosférica.

    Parámetros:
        Ninguno.

    Devuelve:
        Tupla (electrones, iones) con arreglos normalizados (u_x, u_z, fase) ponderados
        por la densidad de Chapman alrededor de z_max = 300 km.
    """
    rng = np.random.default_rng(20270223)
    electrones = []
    iones = []
    # Muestreo por rechazo proporcional al perfil de Chapman en [140 km, 520 km]
    while len(electrones) < 110:
        ux = float(rng.uniform(0.03, 0.97))
        z_km = float(rng.uniform(140.0, 520.0))
        prob = float(densidad_chapman(z_km * 1.0e3) / N_MAX)
        if rng.random() < prob:
            electrones.append((ux, z_km, float(rng.uniform(0.0, 2.0 * math.pi))))
    while len(iones) < 48:
        ux = float(rng.uniform(0.05, 0.95))
        z_km = float(rng.uniform(160.0, 500.0))
        prob = float(densidad_chapman(z_km * 1.0e3) / N_MAX)
        if rng.random() < prob:
            iones.append((ux, z_km, float(rng.uniform(0.0, 2.0 * math.pi))))
    return electrones, iones


ELECTRONES, IONES = _precalcular_iones_electrones()


def _precalcular_barrido_cambio():
    """Precalcula trayectorias reales de Snell y T(f) para la rampa de frecuencia 10–20 s.

    Parámetros:
        Ninguno.

    Devuelve:
        Lista de tuplas (f_hz, reflejado, x_km, z_km, T_medida) a lo largo de 121 pasos
        logarítmicos entre 1,0 MHz y 1,5 GHz.
    """
    z_edges = np.linspace(50.0e3, 950.0e3, 1200)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    wp2_mid = (2.0 * math.pi * frecuencia_plasma_hz(densidad_chapman(z_mid))) ** 2
    freqs = np.geomspace(F_AM, F_SAT, 121)
    _, t_curva = matriz_transferencia_rt(freqs, z_edges, wp2_mid)

    cuadros = []
    for f_hz, t_val in zip(freqs, t_curva):
        refl, x_m, z_m = trazar_rayo_frecuencia(float(f_hz), THETA_RAYO_DEG, n_pasos=220)
        cuadros.append((float(f_hz), bool(refl), x_m / 1.0e3, z_m / 1.0e3, float(t_val)))
    return cuadros


RAMPA_CAMBIO = _precalcular_barrido_cambio()


def _dibujar_banda_ionosfera(d, caja, t_act, z_min_km=0.0, z_max_km=600.0, etiqueta=True):
    """Dibuja la banda horizontal de la ionosfera con electrones (turquesa) e iones (+ naranja).

    Parámetros:
        d: objeto ImageDraw.ImageDraw.
        caja: tupla (x0, y0, x1, y1) del área de simulación física.
        t_act: tiempo actual del vídeo en segundos para animar la oscilación de electrones.
        z_min_km: altitud inferior mapeada a y1 (suelo = 0 km).
        z_max_km: altitud superior mapeada a y0.
        etiqueta: si es True muestra el rótulo «IONOSFERA (ωp)».

    Devuelve:
        Función map_z(z_km) que convierte altitud en km a coordenada vertical en píxeles.
    """
    x0, y0, x1, y1 = caja
    ancho_c = x1 - x0
    alto_c = y1 - y0

    def map_z(z_km):
        """Convierte altitud en kilómetros a coordenada vertical en píxeles.

        Parámetros:
            z_km: altitud en km.

        Devuelve:
            Coordenada vertical y en píxeles dentro de la caja dada.
        """
        frac = (z_km - z_min_km) / (z_max_km - z_min_km)
        return y1 - frac * alto_c

    # Franjas de densidad de Chapman entre 140 km y 500 km
    n_franjas = 32
    z_b0, z_b1 = 130.0, 510.0
    for i in range(n_franjas):
        za = z_b0 + (z_b1 - z_b0) * i / n_franjas
        zb = z_b0 + (z_b1 - z_b0) * (i + 1) / n_franjas
        zm = 0.5 * (za + zb)
        intensidad = float(densidad_chapman(zm * 1.0e3) / N_MAX)
        r_c = round(24 + 28 * intensidad)
        g_c = round(26 + 44 * intensidad)
        b_c = round(34 + 62 * intensidad)
        ya = map_z(zb)
        yb = map_z(za)
        d.rectangle((x0 + 2, ya, x1 - 2, yb), fill=(r_c, g_c, b_c))

    # Líneas sutiles de contorno en 160 km, 300 km (máximo) y 460 km
    y_max = map_z(300.0)
    d.line((x0 + 10, map_z(160.0), x1 - 10, map_z(160.0)), fill="#29404b", width=1)
    d.line((x0 + 10, y_max, x1 - 10, y_max), fill="#3b5e6c", width=2)
    d.line((x0 + 10, map_z(460.0), x1 - 10, map_z(460.0)), fill="#29404b", width=1)

    # Iones positivos (+) naranjas casi estacionarios
    for ux, z_km, _ in IONES:
        px = x0 + ux * ancho_c
        py = map_z(z_km)
        d.line((px - 5, py, px + 5, py), fill=NARANJA, width=2)
        d.line((px, py - 5, px, py + 5), fill=NARANJA, width=2)

    # Electrones (puntos turquesa) oscilando suavemente
    for ux, z_km, fase in ELECTRONES:
        px = x0 + ux * ancho_c + 4.0 * math.sin(4.5 * t_act + fase)
        py = map_z(z_km) + 3.0 * math.cos(5.2 * t_act + fase)
        d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=TURQUESA_LUZ)

    if etiqueta:
        cx_lbl = x0 + round(0.46 * ancho_c)
        d.rounded_rectangle((cx_lbl - 136, y_max - 54, cx_lbl + 136, y_max - 18), radius=10, fill="#111b22", outline=TURQUESA, width=1)
        texto(d, cx_lbl, y_max - 36, "IONOSFERA (ωp)", 20, TURQUESA_LUZ, "bold", "mm")

    return map_z


def _dibujar_torre(d, cx, y_suelo, color=TURQUESA_LUZ, etiqueta="AM"):
    """Dibuja una torre transmisora o receptora sobre la línea de tierra.

    Parámetros:
        d: objeto ImageDraw.ImageDraw.
        cx: coordenada horizontal del centro de la torre.
        y_suelo: coordenada vertical de la superficie terrestre.
        color: color de énfasis de la punta emisora.
        etiqueta: texto breve bajo la torre.

    Devuelve:
        Tupla (cx, y_punta) con el punto de emisión/recepción.
    """
    h = 64
    d.polygon([(cx - 18, y_suelo), (cx + 18, y_suelo), (cx, y_suelo - h)], outline=SUAVE, fill="#242730")
    d.line((cx - 12, y_suelo - 20, cx + 12, y_suelo - 20), fill=SUAVE, width=2)
    d.line((cx - 7, y_suelo - 40, cx + 7, y_suelo - 40), fill=SUAVE, width=2)
    y_punta = y_suelo - h - 6
    d.ellipse((cx - 7, y_punta - 7, cx + 7, y_punta + 7), fill=color, outline=CLARO, width=1)
    if etiqueta:
        texto(d, cx, y_suelo + 14, etiqueta, 19, color, "bold", "mt")
    return cx, y_punta


def _dibujar_satelite(d, cx, cy, color=ROJO_LUZ):
    """Dibuja un satélite en órbita en la parte superior de la escena.

    Parámetros:
        d: objeto ImageDraw.ImageDraw.
        cx: coordenada horizontal del satélite.
        cy: coordenada vertical del satélite.
        color: color de antena o acento.

    Devuelve:
        Tupla (cx, cy + 18) con el punto de llegada de la señal.
    """
    # Paneles solares laterales en dorado y cuerpo central
    d.rounded_rectangle((cx - 56, cy - 12, cx - 20, cy + 12), radius=4, fill="#264059", outline=DORADO, width=2)
    d.rounded_rectangle((cx + 20, cy - 12, cx + 56, cy + 12), radius=4, fill="#264059", outline=DORADO, width=2)
    d.rounded_rectangle((cx - 16, cy - 16, cx + 16, cy + 16), radius=6, fill="#3b3e4a", outline=CLARO, width=2)
    d.arc((cx - 14, cy + 10, cx + 14, cy + 32), start=20, end=160, fill=color, width=3)
    d.ellipse((cx - 4, cy + 18, cx + 4, cy + 26), fill=color)
    texto(d, cx, cy - 26, "SATÉLITE", 19, color, "bold", "mb")
    return cx, cy + 22


def _dibujar_onda_sobre_trayectoria(d, pts, t_act, color, longitud_onda=42.0, amplitud=9.0, vel=240.0, ancho=4):
    """Dibuja una onda sinusoidal modulada sobre una polilínea física 2D.

    Parámetros:
        d: objeto ImageDraw.ImageDraw.
        pts: lista de puntos (x, y) de la trayectoria.
        t_act: tiempo del vídeo en segundos para propagar la fase.
        color: color de la onda (turquesa o rojo).
        longitud_onda: longitud de onda visual en píxeles.
        amplitud: amplitud transversal en píxeles.
        vel: rapidez de fase visual en píxeles/s.
        ancho: grosor de trazo en píxeles.

    Devuelve:
        None.
    """
    if len(pts) < 2:
        return
    arr = np.asarray(pts, dtype=float)
    seg = np.diff(arr, axis=0)
    dist = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0.0], np.cumsum(dist)])
    s_tot = float(s[-1])
    if s_tot < 2.0:
        return

    # Remuestreo uniforme en longitud de arco para una sinusoide suave
    n_muestras = max(60, int(s_tot / 3.0))
    s_uni = np.linspace(0.0, s_tot, n_muestras)
    x_uni = np.interp(s_uni, s, arr[:, 0])
    y_uni = np.interp(s_uni, s, arr[:, 1])

    dx = np.gradient(x_uni)
    dy = np.gradient(y_uni)
    norm = np.maximum(np.hypot(dx, dy), 1e-6)
    nx = -dy / norm
    ny = dx / norm

    # Amortigua suavemente en los extremos para anclar en torre y receptor/satélite
    ventana = np.sin(math.pi * np.clip(s_uni / s_tot, 0.0, 1.0)) ** 0.45
    fase = 2.0 * math.pi * (s_uni - vel * t_act) / longitud_onda
    desp = amplitud * ventana * np.sin(fase)

    onda_pts = [(float(x_uni[i] + desp[i] * nx[i]), float(y_uni[i] + desp[i] * ny[i])) for i in range(n_muestras)]
    d.line(pts, fill="#354652", width=2)
    d.line(onda_pts, fill=color, width=ancho)


def _trayectoria_am_en_caja(caja, map_z, x_tx, x_rx, y_punta):
    """Mapea la trayectoria real de Snell (AM 1,0 MHz) al espacio de píxeles entre tx y rx.

    Parámetros:
        caja: rectángulo del panel (x0, y0, x1, y1).
        map_z: función de mapeo z_km -> y_px.
        x_tx: coordenada x de la torre transmisora.
        x_rx: coordenada x de la torre receptora.
        y_punta: coordenada y de la punta de las torres.

    Devuelve:
        Lista de puntos (x, y) en píxeles desde tx hasta rx pasando por z_turn real.
    """
    rayo = SIM.rayo_am
    x_km = rayo.x_traj_m / 1.0e3
    z_km = rayo.z_traj_m / 1.0e3
    salto_km = float(x_km[-1])
    indices = np.linspace(0, len(x_km) - 1, 140, dtype=int)
    pts = []
    for idx_k in indices:
        xk = float(x_km[idx_k])
        zk = float(z_km[idx_k])
        px = x_tx + (xk / salto_km) * (x_rx - x_tx)
        py = min(y_punta, map_z(zk)) if zk < 5.0 else map_z(zk)
        pts.append((float(px), float(py)))
    pts[0] = (float(x_tx), float(y_punta))
    pts[-1] = (float(x_rx), float(y_punta))
    return pts


def _dibujar_suelo(d, caja, map_z):
    """Dibuja la superficie terrestre en la base del panel y devuelve su coordenada y.

    Parámetros:
        d: objeto ImageDraw.ImageDraw.
        caja: tupla (x0, y0, x1, y1).
        map_z: función altitud -> píxel y.

    Devuelve:
        Coordenada vertical y_suelo en píxeles.
    """
    x0, _, x1, y1 = caja
    y_suelo = min(float(y1 - 44), float(map_z(0.0)))
    d.rounded_rectangle((x0 + 2, y_suelo, x1 - 2, y1 - 2), radius=22, fill="#1b2129")
    d.rectangle((x0 + 2, y_suelo, x1 - 2, y_suelo + 18), fill="#1b2129")
    d.line((x0 + 2, y_suelo, x1 - 2, y_suelo), fill="#576878", width=3)
    return y_suelo


def _dibujar_perfil_chapman(d, x_base, ancho_p, map_z, mostrar_corte_hz=None):
    """Dibuja la curva n(z) de Chapman superpuesta a la izquierda del panel.

    Parámetros:
        d: objeto ImageDraw.ImageDraw.
        x_base: coordenada x del eje n = 0.
        ancho_p: extensión horizontal máxima para n = n_max.
        map_z: función altitud -> píxel y.
        mostrar_corte_hz: si se indica, traza la línea donde fp(z) = f.

    Devuelve:
        None.
    """
    zs = np.linspace(40.0, 560.0, 120)
    ns = densidad_chapman(zs * 1.0e3) / N_MAX
    pts = [(float(x_base + n * ancho_p), float(map_z(z))) for z, n in zip(zs, ns)]
    d.line((x_base, map_z(560.0), x_base, map_z(40.0)), fill=SUAVE, width=2)
    d.line(pts, fill=DORADO, width=4)

    # Marca de n_max en z = 300 km
    y_max = map_z(300.0)
    x_max = x_base + ancho_p
    d.ellipse((x_max - 6, y_max - 6, x_max + 6, y_max + 6), fill=DORADO)
    texto(d, x_base + 14, map_z(540.0), "Perfil n(z)", 20, DORADO, "bold", "lt")
    texto(d, x_max - 10, y_max + 24, "300 km", 18, SUAVE, "regular", "rm")

    if mostrar_corte_hz is not None:
        fp_max = frecuencia_plasma_hz(N_MAX)
        if mostrar_corte_hz <= fp_max:
            n_corte = (mostrar_corte_hz / fp_max) ** 2
            x_c = x_base + n_corte * ancho_p
            d.line((x_c, map_z(520.0), x_c, map_z(80.0)), fill=TURQUESA_LUZ, width=2)


def _crear_tarjeta_codigo():
    """Pre-renderiza la tarjeta fija con el fragmento de 4 líneas de frecuencia_plasma.py.

    Parámetros:
        Ninguno.

    Devuelve:
        Imagen PIL RGB de 976×560 con sintaxis coloreada y sin recortes laterales.
    """
    w_c, h_c = 976, 560
    card = Image.new("RGB", (w_c, h_c), PANEL)
    d = ImageDraw.Draw(card)
    d.rounded_rectangle((0, 0, w_c - 1, h_c - 1), radius=24, fill=PANEL, outline=DORADO, width=2)
    texto(d, 36, 28, "frecuencia_plasma.py", 30, DORADO, "mono_bold", "lt")
    texto(d, w_c - 36, 34, "Plasma frío · Yee 1D", 24, SUAVE, "bold", "rt")
    d.line((30, 82, w_c - 30, 82), fill=BORDE, width=2)

    tam_mono = 28
    f_mono = fuente(tam_mono, "mono")
    char_w = f_mono.getlength("M")

    codigo_txt = "\n".join(LINEAS_CODIGO)
    tokens_linea = {}
    for tok in tokenize.generate_tokens(io.StringIO(codigo_txt).readline):
        if tok.type in (tokenize.NUMBER, tokenize.NAME, tokenize.OP):
            if tok.type == tokenize.NUMBER:
                col = DORADO
            elif tok.string in ("E_CARGA", "M_E", "EPSILON_0"):
                col = TURQUESA_LUZ
            elif tok.string in ("wp2", "eps", "J", "E"):
                col = ROJO_LUZ
            else:
                continue
            tokens_linea.setdefault(tok.start[0], []).append((tok.start[1], tok.end[1], col))

    y0 = 152
    salto = 82
    for i, linea in enumerate(LINEAS_CODIGO):
        y = y0 + i * salto
        assert 40 + f_mono.getlength(linea) < w_c - 36, f"Línea demasiado ancha: {linea}"
        texto(d, 38, y, linea, tam_mono, CLARO, "mono", "la")
        for ini, fin, col in tokens_linea.get(i + 1, []):
            texto(d, 38 + ini * char_w, y, linea[ini:fin], tam_mono, col, "mono", "la")

    d.line((30, 472, w_c - 30, 472), fill=BORDE, width=2)
    texto(d, 38, 496, "Archivo completo en el repositorio · sin aproximar a mano.", 23, SUAVE, "regular", "lt")
    return card


TARJETA_CODIGO = _crear_tarjeta_codigo()


def _dibujar_curva_transmision(d, caja, f_marcador_hz=None):
    """Dibuja la curva T(f) medida por matriz de transferencia en [0,3; 30] MHz.

    Parámetros:
        d: objeto ImageDraw.ImageDraw.
        caja: rectángulo del gráfico (x0, y0, x1, y1).
        f_marcador_hz: frecuencia opcional para marcar fc o un punto activo.

    Devuelve:
        None.
    """
    x0, y0, x1, y1 = caja
    d.rounded_rectangle(caja, radius=22, fill=PANEL_OSC, outline=BORDE, width=2)
    gx0, gy0, gx1, gy1 = x0 + 82, y0 + 58, x1 - 36, y1 - 54
    d.line((gx0, gy0, gx0, gy1), fill=SUAVE, width=2)
    d.line((gx0, gy1, gx1, gy1), fill=SUAVE, width=2)

    for tv, etq in ((0.0, "0"), (0.5, "0,5"), (1.0, "1")):
        yy = gy1 - tv * (gy1 - gy0)
        d.line((gx0, yy, gx1, yy), fill=REJILLA, width=1)
        texto(d, gx0 - 12, yy, etq, 18, SUAVE, "regular", "rm")
    texto(d, gx0 + 10, gy0 - 30, "Transmitancia T(f) · Matriz de transferencia", 22, CLARO, "bold", "lt")

    f_mhz = SIM.barrido_f_hz / 1.0e6
    pts = []
    for fm, tm in zip(f_mhz, SIM.barrido_t):
        px = gx0 + (fm - 0.3) / (30.0 - 0.3) * (gx1 - gx0)
        py = gy1 - tm * (gy1 - gy0)
        pts.append((float(px), float(py)))
    d.line(pts, fill=TURQUESA_LUZ, width=4)

    fc_mhz = SIM.medidas["fc_medida_MHz"]
    px_fc = gx0 + (fc_mhz - 0.3) / (30.0 - 0.3) * (gx1 - gx0)
    d.line((px_fc, gy0, px_fc, gy1), fill=DORADO, width=3)
    d.ellipse((px_fc - 7, 0.5 * (gy0 + gy1) - 7, px_fc + 7, 0.5 * (gy0 + gy1) + 7), fill=DORADO)
    texto(d, px_fc + 12, gy0 + 18, f"fc = {decimal(fc_mhz, 2)} MHz", 22, DORADO, "bold", "lt")
    texto(d, gx1, gy1 + 14, "30 MHz", 18, SUAVE, "regular", "rt")
    texto(d, gx0, gy1 + 14, "0,3 MHz", 18, SUAVE, "regular", "lt")

    if f_marcador_hz is not None:
        fm = max(0.3, min(30.0, f_marcador_hz / 1.0e6))
        px_m = gx0 + (fm - 0.3) / (30.0 - 0.3) * (gx1 - gx0)
        d.ellipse((px_m - 6, gy1 - 6, px_m + 6, gy1 + 6), fill=ROJO)


def _dibujar_escena_completa(d, caja, t_act, freq_cambio_hz=None):
    """Dibuja la escena principal ionosférica (torre AM, receptor, satélite y ondas).

    Parámetros:
        d: objeto ImageDraw.ImageDraw.
        caja: rectángulo de la escena física (x0, y0, x1, y1).
        t_act: tiempo del vídeo en segundos.
        freq_cambio_hz: si es None muestra AM (izq) y Satélite (der) juntos; si tiene valor
            dibuja el barrido único de frecuencia desde 1,0 MHz hasta 1,5 GHz.

    Devuelve:
        Tupla (map_z, y_suelo) para anotaciones adicionales sobre la escena.
    """
    x0, y0, x1, y1 = caja
    d.rounded_rectangle(caja, radius=24, fill=PANEL_OSC, outline=BORDE, width=2)
    map_z = _dibujar_banda_ionosfera(d, caja, t_act, z_min_km=-45.0, z_max_km=600.0, etiqueta=True)
    y_suelo = _dibujar_suelo(d, caja, map_z)

    if freq_cambio_hz is None:
        # Escena dual: izquierda AM rebota, derecha satélite pasa
        tx_x, y_punta = _dibujar_torre(d, x0 + 120, y_suelo, TURQUESA_LUZ, "AM · 1,0 MHz")
        rx_x, _ = _dibujar_torre(d, x0 + 490, y_suelo, TURQUESA, "Receptor")
        pts_am = _trayectoria_am_en_caja(caja, map_z, tx_x, rx_x, y_punta)
        _dibujar_onda_sobre_trayectoria(d, pts_am, t_act, TURQUESA_LUZ, longitud_onda=40.0, amplitud=10.0, vel=230.0, ancho=5)

        st_x, y_punta_s = _dibujar_torre(d, x1 - 150, y_suelo, ROJO_LUZ, "1,5 GHz")
        sat_x, sat_y = _dibujar_satelite(d, x1 - 150, y0 + 76, ROJO_LUZ)
        pts_sat = [(st_x, y_punta_s), (sat_x, sat_y)]
        _dibujar_onda_sobre_trayectoria(d, pts_sat, t_act, ROJO, longitud_onda=22.0, amplitud=6.0, vel=360.0, ancho=4)
    else:
        # Barrido único en el mismo encuadre
        idx = min(len(RAMPA_CAMBIO) - 1, max(0, round(freq_cambio_hz)))
        f_hz, refl, x_km, z_km, t_med = RAMPA_CAMBIO[idx]
        tx_x, y_punta = _dibujar_torre(d, x0 + 180, y_suelo, TURQUESA_LUZ if refl else ROJO_LUZ, "Transmisor")
        rx_x, _ = _dibujar_torre(d, x0 + 620, y_suelo, TURQUESA if refl else SUAVE, "Receptor")
        sat_x, sat_y = _dibujar_satelite(d, x1 - 180, y0 + 76, ROJO_LUZ)

        if refl:
            salto_km = max(1.0, float(x_km[-1]))
            pts = [
                (float(tx_x + (xk / salto_km) * (rx_x - tx_x)), float(min(y_punta, map_z(zk)) if zk < 5.0 else map_z(zk)))
                for xk, zk in zip(x_km, z_km)
            ]
            pts[0] = (float(tx_x), float(y_punta))
            pts[-1] = (float(rx_x), float(y_punta))
            _dibujar_onda_sobre_trayectoria(d, pts, t_act, TURQUESA_LUZ, longitud_onda=36.0, amplitud=10.0, vel=250.0, ancho=5)
        else:
            # Una vez superada fc, la onda atraviesa en línea recta hasta el satélite
            pts = [(float(tx_x), float(y_punta)), (float(sat_x), float(sat_y))]
            _dibujar_onda_sobre_trayectoria(d, pts, t_act, ROJO, longitud_onda=22.0, amplitud=7.0, vel=360.0, ancho=5)

    d.rounded_rectangle(caja, radius=24, outline=BORDE, width=2)
    return map_z, y_suelo


def fotograma(indice):
    """Compone el fotograma RGB exacto correspondiente al índice (0..1349).

    Parámetros:
        indice: entero en [0, 1349] que identifica el cuadro a 30 fps.

    Devuelve:
        Imagen PIL RGB de 1080×1920 correspondiente a t = indice / 30 s.
    """
    t = indice / FPS
    img = BASE.copy()
    d = ImageDraw.Draw(img)
    m = SIM.medidas

    # Reloj discreto junto a la pastilla fija
    texto(d, 1028, 170, f"t = {decimal(t, 2)} s", 24, DORADO, "mono_bold", "rm")

    if t < 3.0:
        # 0–3 s: Gancho (en movimiento desde el primer cuadro, cero código)
        texto(d, 52, 214, "¿Por qué una rebota", 60, CLARO, "bold", "lt")
        texto(d, 52, 286, "y la otra pasa?", 60, DORADO, "bold", "lt")
        _dibujar_escena_completa(d, (52, 382, 1028, 1690), t)
        d.rounded_rectangle((52, 1720, 1028, 1852), radius=20, fill=PANEL, outline=VINO, width=2)
        texto(d, 540, 1786, "Misma ionosfera · destinos opuestos", 29, CLARO, "bold", "mm")

    elif t < 10.0:
        # 3–10 s: Referencia (perfil de densidad y frecuencia de plasma fp ≈ 8,98 MHz)
        texto(d, 52, 214, "La frecuencia de la capa", 56, CLARO, "bold", "lt")
        texto(d, 52, 286, "Perfil de Chapman · máximo a 300 km", 27, SUAVE, "regular", "lt")
        caja_e = (52, 344, 1028, 1610)
        map_z, _ = _dibujar_escena_completa(d, caja_e, t)
        _dibujar_perfil_chapman(d, 74, 160, map_z, mostrar_corte_hz=F_AM)

        # Una cifra principal destacada en tarjeta de referencia
        d.rounded_rectangle((52, 1638, 1028, 1852), radius=22, fill=PANEL, outline=DORADO, width=2)
        texto(d, 92, 1682, f"fp máx = {decimal(m['fp_max_analitico_MHz'], 2)} MHz", 44, DORADO, "bold", "lt")
        texto(d, 92, 1756, "Para n = 10¹² m⁻³ · la AM a 1,0 MHz queda por debajo (ω < ωp)", 24, CLARO, "regular", "lt")

    elif t < 20.0:
        # 10–20 s: Cambio (sube frecuencia de 1,0 MHz a 1,5 GHz en el mismo encuadre)
        frac = min(1.0, max(0.0, (t - 10.0) / 9.2))
        idx_r = min(len(RAMPA_CAMBIO) - 1, round(frac * (len(RAMPA_CAMBIO) - 1)))
        f_hz, refl, _, _, t_val = RAMPA_CAMBIO[idx_r]
        if f_hz >= 1.0e9:
            f_txt = f"{decimal(f_hz / 1.0e9, 2)} GHz"
        else:
            f_txt = f"{decimal(f_hz / 1.0e6, 1)} MHz"

        texto(d, 52, 214, "Subimos la frecuencia", 56, CLARO, "bold", "lt")
        texto(d, 52, 286, "1,0 MHz → 1,5 GHz en la misma ionosfera", 27, DORADO, "bold", "lt")
        _dibujar_escena_completa(d, (52, 344, 1028, 1610), t, freq_cambio_hz=idx_r)

        # Una cifra principal en pantalla: frecuencia actual y transmitancia medida
        col_estado = TURQUESA_LUZ if refl else ROJO_LUZ
        estado_txt = "Refleja (ω < ωp)" if refl else "Atraviesa (ω > ωp)"
        d.rounded_rectangle((52, 1638, 1028, 1852), radius=22, fill=PANEL, outline=col_estado, width=2)
        texto(d, 92, 1680, f"f = {f_txt}", 44, col_estado, "bold", "lt")
        texto(d, 988, 1688, f"T = {decimal(t_val, 2)}", 36, CLARO, "bold", "rt")
        texto(d, 92, 1758, estado_txt, 27, SUAVE, "bold", "lt")

    elif t < 24.0:
        # 20–24 s: Núcleo técnico (bloque fijo 4 líneas, letra grande, zoom suave sin recortes)
        texto(d, 52, 214, "Núcleo de la simulación", 56, CLARO, "bold", "lt")
        texto(d, 52, 288, "Ecuaciones reales del plasma frío sin colisiones", 27, SUAVE, "regular", "lt")
        frac = min(1.0, max(0.0, (t - 20.0) / 3.6))
        zoom = 1.0 + 0.055 * frac
        nw = round(TARJETA_CODIGO.width * zoom)
        nh = round(TARJETA_CODIGO.height * zoom)
        tarjeta_z = TARJETA_CODIGO.resize((nw, nh), Image.Resampling.LANCZOS)
        px = (ANCHO - nw) // 2
        py = 420 - (nh - TARJETA_CODIGO.height) // 2
        img.paste(tarjeta_z, (px, py))

        d.rounded_rectangle((52, 1090, 1028, 1820), radius=24, fill=PANEL, outline=BORDE, width=2)
        texto(d, 90, 1134, "¿Cómo lo medimos?", 36, DORADO, "bold", "lt")
        items = [
            ("1. Matriz de transferencia (SI):", "Barrido 0,3–30 MHz en 4 000 capas para R, T y fc", TURQUESA_LUZ),
            ("2. FDTD 1D de Yee (normalizado):", "Paquetes gaussianos con ∂J/∂t = ε₀·ωp²·E", ROJO_LUZ),
            ("3. Contraste entre métodos:", "Ambos coinciden dentro del 0,001 % sin ajustes", DORADO),
        ]
        for k, (tit, eq, col) in enumerate(items):
            yy = 1226 + k * 184
            texto(d, 90, yy, tit, 27, SUAVE, "regular", "lt")
            texto(d, 90, yy + 46, eq, 29, col, "bold", "lt")

    elif t < 36.0:
        # 24–36 s: Contraste lado a lado (misma escala y misma banda) + marcador de divergencia
        texto(d, 52, 214, "AM vs satélite · misma capa", 54, CLARO, "bold", "lt")
        texto(d, 52, 284, "Misma escala (0 → 550 km) · medido por TMM y FDTD 1D", 26, DORADO, "bold", "lt")

        caja_izq = (46, 340, 526, 1340)
        caja_der = (554, 340, 1034, 1340)

        for caja_p, es_am in ((caja_izq, True), (caja_der, False)):
            px0, py0, px1, py1 = caja_p
            col_p = TURQUESA_LUZ if es_am else ROJO_LUZ
            d.rounded_rectangle(caja_p, radius=22, fill=PANEL_OSC, outline=col_p, width=2)
            map_zp = _dibujar_banda_ionosfera(d, caja_p, t, z_min_km=-45.0, z_max_km=560.0, etiqueta=False)
            y_sp = _dibujar_suelo(d, caja_p, map_zp)

            # Marcador de divergencia a la altitud donde el rayo AM se refleja (~198 km)
            y_div = map_zp(m["z_retorno_AM_km"])
            d.line((px0 + 18, y_div, px1 - 18, y_div), fill=DORADO, width=2)
            texto(d, px1 - 22, y_div - 18, "ω = ωp (AM)", 16, DORADO, "bold", "rb")

            if es_am:
                tx_x, y_pt = _dibujar_torre(d, px0 + 96, y_sp, TURQUESA_LUZ, "AM")
                rx_x, _ = _dibujar_torre(d, px1 - 96, y_sp, TURQUESA, "Receptor")
                pts_a = _trayectoria_am_en_caja(caja_p, map_zp, tx_x, rx_x, y_pt)
                _dibujar_onda_sobre_trayectoria(d, pts_a, t, TURQUESA_LUZ, longitud_onda=32.0, amplitud=8.0, vel=210.0, ancho=4)
                texto(d, px0 + 22, py0 + 22, "RADIO AM · 1,0 MHz", 23, TURQUESA_LUZ, "bold", "lt")
                texto(d, px0 + 22, py0 + 58, f"R = {decimal(m['R_AM_tmm'], 2)}  ·  T = {decimal(m['T_AM_tmm'], 2)}", 26, CLARO, "bold", "lt")
            else:
                tx_x, y_pt = _dibujar_torre(d, 0.5 * (px0 + px1), y_sp, ROJO_LUZ, "Satélite")
                sx, sy = _dibujar_satelite(d, 0.5 * (px0 + px1), py0 + 148, ROJO_LUZ)
                _dibujar_onda_sobre_trayectoria(d, [(tx_x, y_pt), (sx, sy)], t, ROJO, longitud_onda=20.0, amplitud=6.0, vel=340.0, ancho=4)
                texto(d, px0 + 22, py0 + 22, "SATÉLITE · 1,5 GHz", 23, ROJO_LUZ, "bold", "lt")
                texto(d, px0 + 22, py0 + 58, f"R = {decimal(m['R_sat_tmm'], 2)}  ·  T = {decimal(m['T_sat_tmm'], 2)}", 26, CLARO, "bold", "lt")
            d.rounded_rectangle(caja_p, radius=22, outline=col_p, width=2)

        _dibujar_curva_transmision(d, (46, 1368, 1034, 1740))
        d.rounded_rectangle((46, 1760, 1034, 1854), radius=18, fill=PANEL, outline=VINO, width=2)
        texto(
            d, 540, 1807,
            f"FDTD 1D confirma: R_AM = {decimal(m['R_AM_fdtd'], 4)}  ·  T_sat = {decimal(m['T_sat_fdtd'], 4)}",
            25, CLARO, "bold", "mm",
        )

    elif t < 42.0:
        # 36–42 s: Veredicto (una cifra principal: frecuencia crítica medida fc)
        fc_m = m["fc_medida_MHz"]
        texto(d, 52, 214, "Por debajo de ~9 MHz,", 54, CLARO, "bold", "lt")
        texto(d, 52, 282, "la ionosfera refleja;", 54, TURQUESA_LUZ, "bold", "lt")
        texto(d, 52, 350, "por encima, deja pasar", 54, ROJO_LUZ, "bold", "lt")

        # Tarjeta principal con la cifra medida de frecuencia crítica
        d.rounded_rectangle((52, 444, 1028, 780), radius=26, fill=PANEL, outline=DORADO, width=3)
        texto(d, 540, 496, "Frecuencia crítica medida (T = 0,5)", 28, SUAVE, "bold", "mm")
        texto(d, 540, 606, f"fc = {decimal(fc_m, 2)} MHz", 86, DORADO, "bold", "mm")
        texto(
            d, 540, 718,
            f"AM (1,0 MHz) → R = {decimal(m['R_AM_tmm'], 2)}   ·   Satélite (1,5 GHz) → T = {decimal(m['T_sat_tmm'], 2)}",
            25, CLARO, "bold", "mm",
        )

        _dibujar_curva_transmision(d, (52, 816, 1028, 1480))

        # Tarjeta de distancia de salto medida y aproximaciones en una línea
        d.rounded_rectangle((52, 1510, 1028, 1852), radius=24, fill=PANEL, outline=BORDE, width=2)
        texto(
            d, 92, 1560,
            f"Salto AM medido (30°): {decimal(m['distancia_salto_AM_km'], 1)} km",
            32, TURQUESA_LUZ, "bold", "lt",
        )
        texto(
            d, 92, 1624,
            f"Retorno dentro de la capa a {decimal(m['z_retorno_AM_km'], 1)} km de altitud.",
            25, CLARO, "regular", "lt",
        )
        d.line((92, 1690, 988, 1690), fill=BORDE, width=2)
        texto(
            d, 92, 1732,
            "Modelo: plasma frío sin colisiones ni campo magnético (Chapman).",
            23, SUAVE, "regular", "lt",
        )

    else:
        # 42–45 s: Tarjeta final SOLO suscripción (mismo diseño limpio que trompo-precesion / periodo-mas)
        d.rounded_rectangle((52, 540, 1028, 1340), radius=32, fill="#19161b", outline=DORADO, width=3)
        d.rounded_rectangle((70, 558, 1010, 1322), radius=24, outline=VINO, width=2)
        texto(d, ANCHO // 2, 730, "Ciencia y tecnología", 62, CLARO, "bold", "mm")
        texto(d, ANCHO // 2, 818, "sin humo", 62, CLARO, "bold", "mm")
        d.line((200, 926, 880, 926), fill=DORADO, width=2)
        texto(d, ANCHO // 2, 1034, "@reoxlab", 58, DORADO, "bold", "mm")
        texto(d, ANCHO // 2, 1156, "Suscríbete", 38, SUAVE, "regular", "mm")

    return img


def soundtrack(path):
    """Sintetiza 45 s de música ambiente CC0 1.0 en WAV mono a 48 kHz.

    Parámetros:
        path: ruta del archivo WAV de salida.

    Devuelve:
        None. Sigue el patrón armónico suave de física clásica con desvanecimiento final.
    """
    rate = 48000
    signal = np.zeros(rate * DURACION)
    melody = (50, 57, 62, 65, 52, 59, 64, 67, 48, 55, 60, 64, 45, 52, 57, 60)
    t = np.arange(rate * 2) / rate
    for i in range(88):
        freq = 440.0 * 2.0 ** ((melody[i % len(melody)] - 69) / 12.0)
        env = np.minimum(t * 44.0, 1.0) * np.exp(-3.4 * t) * np.clip((2.0 - t) * 10.0, 0.0, 1.0)
        note = env * (np.sin(2.0 * np.pi * freq * t) + 0.22 * np.sin(4.0 * np.pi * freq * t))
        if i % 2 == 0:
            golpe = np.sin(2.0 * np.pi * (56.0 * t + 1.5 * (1.0 - np.exp(-28.0 * t)))) * np.exp(-19.0 * t)
            note += 0.24 * golpe
        start = int(rate * 0.50 * i)
        end = min(len(signal), start + len(note))
        signal[start:end] += 0.14 * note[: end - start]
    signal[-rate:] *= np.linspace(1.0, 0.0, rate)
    pico = float(np.max(np.abs(signal))) or 1.0
    if pico > 0.92:
        signal *= 0.92 / pico
    with wave.open(str(path), "wb") as track:
        track.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        track.writeframes((signal * 32767).astype("<i2").tobytes())


def renderizar():
    """Genera audio CC0 1.0, JSON de mediciones y el vídeo MP4 H.264 + AAC.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Escribe video/audio-cc0.wav, video/mediciones.json y
        video/frecuencia-plasma-9x16-v100.mp4.
    """
    VIDEO.mkdir(exist_ok=True)
    audio_path = VIDEO / "audio-cc0.wav"
    soundtrack(audio_path)
    (VIDEO / "mediciones.json").write_text(
        json.dumps(SIM.medidas, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    destino = VIDEO / "frecuencia-plasma-9x16-v100.mp4"
    temporal = VIDEO / "frecuencia-plasma-tmp.mp4"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ANCHO}x{ALTO}", "-r", str(FPS),
        "-i", "pipe:0", "-i", str(audio_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-threads", "4",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", str(temporal),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(TOTAL_CUADROS):
            proc.stdin.write(fotograma(i).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Falló la codificación del MP4 con FFmpeg")
    temporal.replace(destino)


if __name__ == "__main__":
    renderizar()
