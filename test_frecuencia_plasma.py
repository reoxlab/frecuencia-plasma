"""Suite de 10 verificaciones del proyecto frecuencia-plasma v1.0.0."""

import json
import math
from pathlib import Path
import subprocess
import wave

import numpy as np

from frecuencia_plasma import (
    F_AM,
    F_SAT,
    N_MAX,
    Z_MAX,
    densidad_chapman,
    extraer_fragmento_codigo,
    frecuencia_plasma_hz,
    frecuencia_plasma_rad,
    permitividad_plasma,
)
from render import (
    ALTO,
    ANCHO,
    DURACION,
    FPS,
    LINEAS_CODIGO,
    RAIZ,
    SIM,
    TARJETA_CODIGO,
    VIDEO,
    decimal,
    fotograma,
    fuente,
)

ARCHIVO_MP4 = VIDEO / "frecuencia-plasma-9x16-v100.mp4"
ARCHIVO_WAV = VIDEO / "audio-cc0.wav"
ARCHIVO_JSON = VIDEO / "mediciones.json"
PUB_LOCAL = RAIZ / "frecuencia-plasma-texto-publicacion.md"
PUB_EXTERNO = Path("/home/rixuko/workspace/reoxlab/frecuencia-plasma-texto-publicacion.md")

PROHIBIDOS = (
    "borrador",
    "sciencevisualised",
    "de-w-jjki3b",
    "reel-de-w",
    "inspirado en",
)


def _leer_cuadro_mp4(indice):
    """Extrae un fotograma RGB24 exacto del archivo MP4 mediante FFmpeg.

    Parámetros:
        indice: número de fotograma en [0, 1349].

    Devuelve:
        Arreglo NumPy uint8 de forma (1920, 1080, 3).
    """
    rgb = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-ss", f"{indice / FPS:.8f}",
            "-i", str(ARCHIVO_MP4), "-frames:v", "1", "-pix_fmt", "rgb24",
            "-f", "rawvideo", "-",
        ]
    )
    return np.frombuffer(rgb, dtype="uint8").reshape((ALTO, ANCHO, 3))


def test_01_perfil_chapman():
    """1. El perfil de Chapman tiene máximo en z_max = 300 km con fp ≈ 8,98 MHz.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Verifica máximo, decaimiento lateral y fp_max dentro del 0,1 %.
    """
    n_en_zmax = densidad_chapman(Z_MAX)
    assert math.isclose(n_en_zmax, N_MAX, rel_tol=1e-12)
    assert densidad_chapman(Z_MAX - 50.0e3) < n_en_zmax
    assert densidad_chapman(Z_MAX + 50.0e3) < n_en_zmax
    assert float(np.max(SIM.n_perfil_m3)) <= N_MAX * (1.0 + 1e-12)
    fp_max_mhz = frecuencia_plasma_hz(N_MAX) / 1.0e6
    assert abs(fp_max_mhz - 8.98) / 8.98 < 0.001


def test_02_eps_negativa_bajo_fp():
    """2. Para 1,0 MHz ε < 0 en la zona densa; para 1,5 GHz ε ≈ 1 en todo el perfil.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Comprueba la permitividad del plasma frío en ambos casos.
    """
    z_densa = np.linspace(220.0e3, 420.0e3, 100)
    wp_densa = frecuencia_plasma_rad(densidad_chapman(z_densa))
    eps_am = permitividad_plasma(F_AM, wp_densa)
    assert np.all(eps_am < 0.0)

    eps_sat = permitividad_plasma(F_SAT, frecuencia_plasma_rad(SIM.n_perfil_m3))
    assert np.all(eps_sat > 0.9999)
    assert np.all(eps_sat <= 1.0)


def test_03_reflexion_am_medida():
    """3. R medido por matriz de transferencia a 1,0 MHz >= 0,95 y T <= 0,05.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Verifica reflexión total de la onda AM.
    """
    m = SIM.medidas
    assert m["R_AM_tmm"] >= 0.95
    assert m["T_AM_tmm"] <= 0.05


def test_04_transmision_satelite_medida():
    """4. T medido por matriz de transferencia a 1,5 GHz >= 0,98 y R <= 0,02.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Verifica transmisión casi completa de la señal satelital.
    """
    m = SIM.medidas
    assert m["T_sat_tmm"] >= 0.98
    assert m["R_sat_tmm"] <= 0.02


def test_05_frecuencia_critica_medida():
    """5. La frecuencia crítica medida fc (T = 0,5) está dentro del 5 % de fp_max.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Comprueba consistencia entre fc medida y fp_max analítica.
    """
    m = SIM.medidas
    fp_max = m["fp_max_analitico_MHz"]
    fc_med = m["fc_medida_MHz"]
    assert abs(fc_med - fp_max) / fp_max < 0.05


def test_06_fdtd_vs_transferencia():
    """6. R y T por FDTD 1D coinciden con matriz de transferencia dentro del 5 %.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Contrasta ambos métodos independientes para AM y satélite.
    """
    m = SIM.medidas
    assert abs(m["R_AM_fdtd"] - m["R_AM_tmm"]) < 0.05
    assert abs(m["T_AM_fdtd"] - m["T_AM_tmm"]) < 0.05
    assert abs(m["R_sat_fdtd"] - m["R_sat_tmm"]) < 0.05
    assert abs(m["T_sat_fdtd"] - m["T_sat_tmm"]) < 0.05


def test_07_conservacion_energia_vacio():
    """7. En vacío (sin plasma), R + T = 1 dentro de 1e-6 y el pulso no se deforma.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Verifica conservación discreta de energía y correlación de forma.
    """
    assert abs(SIM.fdtd_vacio_am.r_mas_t - 1.0) < 1e-6
    assert abs(SIM.fdtd_vacio_sat.r_mas_t - 1.0) < 1e-6
    assert SIM.fdtd_vacio_am.correlacion_forma > 0.99
    assert SIM.fdtd_vacio_sat.correlacion_forma > 0.98


def test_08_fragmento_codigo_fijo_sin_recortes():
    """8. Fragmento 20–24 s: 1–6 líneas fijas de frecuencia_plasma.py sin recortes.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Verifica ancho tipográfico, márgenes limpios y zoom en 20–24 s.
    """
    assert 1 <= len(LINEAS_CODIGO) <= 6
    assert LINEAS_CODIGO == extraer_fragmento_codigo()
    f_mono = fuente(28, "mono")
    assert max(f_mono.getlength(linea) for linea in LINEAS_CODIGO) < TARJETA_CODIGO.width - 70

    f_ini = _leer_cuadro_mp4(20 * FPS + 5)
    f_fin = _leer_cuadro_mp4(23 * FPS + 20)
    assert f_ini[400:1020, :12].std(axis=(0, 1)).max() < 2.0
    assert f_ini[400:1020, -12:].std(axis=(0, 1)).max() < 2.0
    assert f_fin[390:1030, :12].std(axis=(0, 1)).max() < 2.0
    assert f_fin[390:1030, -12:].std(axis=(0, 1)).max() < 2.0
    tarjeta_arr = np.asarray(TARJETA_CODIGO)
    assert tarjeta_arr[110:460, -28:-4].std(axis=(0, 1)).max() < 2.0
    assert np.abs(f_fin.astype(int) - f_ini.astype(int)).mean() > 1.5


def test_09_video_formato_audio_logo_pastilla_tarjeta():
    """9. Vídeo 45,0 s, 1080×1920, 30 fps, audio real, logo v2, pastilla y tarjeta final.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Audita metadatos FFprobe, audio WAV/AAC, capas fijas y ausencia de créditos.
    """
    assert ARCHIVO_MP4.is_file() and ARCHIVO_WAV.is_file() and ARCHIVO_JSON.is_file()
    datos = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(ARCHIVO_MP4)]
        )
    )
    v, a = datos["streams"]
    assert (v["codec_name"], v["width"], v["height"], v["r_frame_rate"], v["nb_frames"]) == (
        "h264", 1080, 1920, "30/1", str(DURACION * FPS),
    )
    assert a["codec_name"] == "aac"
    assert abs(float(datos["format"]["duration"]) - 45.0) < 0.05

    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(ARCHIVO_MP4), "-vn", "-f", "s16le", "-"])
    muestras = np.frombuffer(pcm, dtype="<i2").astype(float)
    assert np.sqrt(np.mean(muestras ** 2)) > 500.0
    with wave.open(str(ARCHIVO_WAV)) as wav:
        assert wav.getnframes() == DURACION * wav.getframerate()

    for idx in (0, 180, 450, 660, 810, 1140, 1300):
        leido = _leer_cuadro_mp4(idx).astype(np.int16)
        ref = np.asarray(fotograma(idx), dtype=np.int16)
        assert np.abs(leido - ref).mean() < 4.5
        assert leido[34:118, 52:136].std() > 12.0   # logo v2 en cabecera
        assert leido[152:188, 60:384].max() > 140  # pastilla «Simulado con Python»

    # Tarjeta final de suscripción únicamente en 42–45 s (nada más en el cuerpo)
    f_final = _leer_cuadro_mp4(43 * FPS)
    assert f_final[540:1340, 52:1028].std() > 25.0
    assert f_final[1400:1850, 52:1028].std() < 2.0
    f_antes = _leer_cuadro_mp4(41 * FPS)
    f_inicio = _leer_cuadro_mp4(15)
    assert f_antes[1400:1850, 52:1028].std() > 15.0
    assert np.abs(f_final[540:1340, 52:1028].astype(int) - f_antes[540:1340, 52:1028].astype(int)).mean() > 12.0
    assert np.abs(f_final[540:1340, 52:1028].astype(int) - f_inicio[540:1340, 52:1028].astype(int)).mean() > 15.0

    for ruta in (RAIZ / "frecuencia_plasma.py", RAIZ / "render.py", RAIZ / "README.md"):
        txt = ruta.read_text(encoding="utf-8").lower()
        assert not any(p in txt for p in PROHIBIDOS[1:])


def test_10_texto_publicacion_actualizado():
    """10. Texto de publicación con medidos, 5 redes, X <= 280, #cfd y sin créditos.

    Parámetros:
        Ninguno.

    Devuelve:
        None. Valida el archivo local y, si existe en workspace externo, su sincronía.
    """
    local = PUB_LOCAL.read_text(encoding="utf-8")
    if PUB_EXTERNO.is_file():
        assert local == PUB_EXTERNO.read_text(encoding="utf-8")

    for seccion in ("## Instagram", "## Threads", "## Facebook", "## YouTube", "## X"):
        assert seccion in local

    bloque_x = local.split("## X\n")[1].split("## Fechas")[0].strip()
    assert len(bloque_x) <= 280
    assert "#cfd" in local.lower()
    assert "#reoxlab" in bloque_x.lower()

    m = SIM.medidas
    esperados = (
        decimal(m["fc_medida_MHz"], 2),
        decimal(m["R_AM_tmm"], 2),
        decimal(m["T_sat_tmm"], 2),
        decimal(m["distancia_salto_AM_km"], 1),
    )
    assert all(val in local for val in esperados), esperados
    assert not any(p in local.lower() for p in PROHIBIDOS)
