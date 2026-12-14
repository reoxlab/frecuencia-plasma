"""Simulación física de la frecuencia de plasma ionosférica y propagación electromagnética."""

from dataclasses import dataclass
import math
import numpy as np

# Constantes físicas SI exactas (CODATA / SPEC)
E_CARGA = 1.602176634e-19       # C (carga elemental)
M_ELECTRON = 9.1093837e-31      # kg (masa del electrón)
M_E = M_ELECTRON                  # alias compacto para el fragmento de código
EPSILON_0 = 8.8541878128e-12    # F/m (permitividad del vacío)
C_LUZ = 299792458.0             # m/s (velocidad de la luz en el vacío)

# Parámetros del perfil de Chapman (capa F ionosférica)
N_MAX = 1.0e12                  # m^-3 (densidad electrónica máxima)
Z_MAX = 300.0e3                 # m (altitud del máximo, 300 km)
H_ESCALA = 50.0e3               # m (escala de altura, 50 km)

# Frecuencias de los dos casos de estudio
F_AM = 1.0e6                    # Hz (radio AM, 1,0 MHz)
F_SAT = 1.5e9                   # Hz (enlace por satélite en banda L, 1,5 GHz)
THETA_RAYO_DEG = 30.0           # grados respecto a la vertical (60° de elevación)

# Dominio espacial para matriz de transferencia en unidades SI
Z_DOM_MIN = 50.0e3              # m (50 km, densidad despreciable)
Z_DOM_MAX = 950.0e3             # m (950 km, cola superior despreciable)
N_CAPAS_TMM = 4000              # número de capas delgadas en el perfil


@dataclass
class ResultadoFDTD:
    """Resultados medidos de una corrida FDTD 1D en unidades normalizadas."""

    omega_norm: float
    con_plasma: bool
    r_medido: float
    t_medido: float
    r_mas_t: float
    correlacion_forma: float
    flujo_incidente: float
    flujo_reflejado: float
    flujo_transmitido: float
    n_celdas: int
    n_pasos: int
    dz: float
    dt: float


@dataclass
class ResultadoRayo:
    """Trayectoria y distancia de salto (skip) medidas por trazado de rayos."""

    f_hz: float
    theta0_deg: float
    z_turn_m: float
    distancia_salto_m: float
    x_traj_m: np.ndarray
    z_traj_m: np.ndarray
    convergencia_limpia: bool
    diff_rel_convergencia: float


@dataclass
class SimulacionPlasma:
    """Contenedor completo de resultados de matriz de transferencia, FDTD y rayos."""

    z_perfil_m: np.ndarray
    n_perfil_m3: np.ndarray
    fp_perfil_hz: np.ndarray
    barrido_f_hz: np.ndarray
    barrido_r: np.ndarray
    barrido_t: np.ndarray
    fdtd_am: ResultadoFDTD
    fdtd_sat: ResultadoFDTD
    fdtd_vacio_am: ResultadoFDTD
    fdtd_vacio_sat: ResultadoFDTD
    rayo_am: ResultadoRayo
    medidas: dict


def densidad_chapman(z, n_max=N_MAX, z_max=Z_MAX, h_escala=H_ESCALA):
    """Calcula la densidad electrónica n(z) [m^-3] de una capa de Chapman.

    Parámetros:
        z: altitud en metros (escalar o arreglo NumPy).
        n_max: densidad máxima en m^-3 (por defecto 1,0e12).
        z_max: altitud del máximo en metros (por defecto 300 km).
        h_escala: altura de escala en metros (por defecto 50 km).

    Devuelve:
        Densidad electrónica n(z) en m^-3 con el mismo tipo/forma que z.
        Para altitudes muy por debajo de z_max, recorta -zeta para evitar desbordamiento
        en exp(-zeta); en el límite z << z_max la densidad tiende rápidamente a cero.
    """
    z_arr = np.asarray(z, dtype=float)
    zeta = (z_arr - z_max) / h_escala
    exp_neg = np.exp(np.clip(-zeta, -700.0, 700.0))
    exponente = np.clip(1.0 - zeta - exp_neg, -700.0, 50.0)
    resultado = n_max * np.exp(exponente)
    if np.ndim(z) == 0:
        return float(resultado)
    return resultado


def frecuencia_plasma_rad(n_e):
    """Calcula la frecuencia angular de plasma ωp [rad/s] a partir de n_e [m^-3].

    Parámetros:
        n_e: densidad electrónica en m^-3 (escalar o arreglo NumPy no negativo).

    Devuelve:
        Frecuencia angular de plasma ωp = √(n_e · e² / (m_e · ε₀)) en rad/s.
        Supone plasma de electrones fríos sobre un fondo iónico estacionario.
    """
    factor = (E_CARGA ** 2) / (M_ELECTRON * EPSILON_0)
    n_arr = np.maximum(np.asarray(n_e, dtype=float), 0.0)
    wp = np.sqrt(n_arr * factor)
    if np.ndim(n_e) == 0:
        return float(wp)
    return wp


def frecuencia_plasma_hz(n_e):
    """Calcula la frecuencia lineal de plasma fp = ωp / (2π) [Hz] para n_e [m^-3].

    Parámetros:
        n_e: densidad electrónica en m^-3 (escalar o arreglo NumPy).

    Devuelve:
        Frecuencia de plasma fp en hercios (Hz).
    """
    return frecuencia_plasma_rad(n_e) / (2.0 * math.pi)


def permitividad_plasma(f_hz, wp_rad):
    """Calcula la permitividad relativa ε(ω) = 1 − ωp² / ω² de un plasma frío sin colisiones.

    Parámetros:
        f_hz: frecuencia de la onda electromagnética en Hz (> 0).
        wp_rad: frecuencia angular de plasma ωp en rad/s (escalar o arreglo).

    Devuelve:
        Permitividad relativa adimensional ε(ω). Valores negativos indican corte
        evanescente (reflexión); valores positivos permiten propagación.
    """
    w = 2.0 * math.pi * np.asarray(f_hz, dtype=float)
    wp = np.asarray(wp_rad, dtype=float)
    eps = 1.0 - (wp ** 2) / (w ** 2)
    if np.ndim(f_hz) == 0 and np.ndim(wp_rad) == 0:
        return float(eps)
    return eps


def nucleo_fisica_plasma(n_e, f_hz, E, H_der, H_izq, J, dt, cfl):
    """Ejecuta un paso de referencia con las ecuaciones centrales del plasma frío.

    Parámetros:
        n_e: densidad electrónica en m^-3.
        f_hz: frecuencia de la onda en Hz.
        E: campo eléctrico transversal actual (V/m o normalizado).
        H_der: campo magnético en el borde derecho de la celda.
        H_izq: campo magnético en el borde izquierdo de la celda.
        J: densidad de corriente electrónica previa.
        dt: paso temporal de integración.
        cfl: número de Courant c·dt/dz en la malla.

    Devuelve:
        Tupla (wp2, eps, J_nuevo, E_nuevo) tras actualizar corriente y campo eléctrico.
        Incluye el fragmento exacto mostrado en la tarjeta técnica del vídeo.
    """
    w = 2.0 * math.pi * f_hz
    # --- INICIO FRAGMENTO CODIGO ---
    wp2 = n_e * (E_CARGA**2) / (M_E * EPSILON_0)
    eps = 1.0 - wp2 / (w**2)
    J = J + dt * EPSILON_0 * wp2 * E
    E = E - cfl * (H_der - H_izq) - dt * J
    # --- FIN FRAGMENTO CODIGO ---
    return wp2, eps, J, E


def extraer_fragmento_codigo():
    """Extrae de este archivo las líneas fijas del bloque de física central.

    Parámetros:
        Ninguno.

    Devuelve:
        Lista de cadenas sin sangría inicial comprendidas entre los marcadores
        INICIO FRAGMENTO CODIGO y FIN FRAGMENTO CODIGO (entre 1 y 6 líneas).
    """
    lineas = open(__file__, encoding="utf-8").read().splitlines()
    i0 = next(i for i, linea in enumerate(lineas) if "INICIO FRAGMENTO CODIGO" in linea) + 1
    i1 = next(i for i, linea in enumerate(lineas) if "FIN FRAGMENTO CODIGO" in linea)
    return [linea.lstrip() for linea in lineas[i0:i1]]


def matriz_transferencia_rt(f_hz, z_edges, wp2_mid):
    """Calcula reflectancia R y transmitancia T en incidencia normal por matriz S por capas.

    Parámetros:
        f_hz: frecuencia en Hz (escalar o arreglo 1D) de las ondas incidentes.
        z_edges: arreglo 1D creciente con los bordes de las capas en metros (N+1).
        wp2_mid: arreglo 1D con ωp² [rad²/s²] en el punto medio de cada capa (N).

    Devuelve:
        Tupla (R, T) con reflectancia y transmitancia totales para cada frecuencia.
        Usa la formulación de matriz de dispersión (producto estrella de Redheffer)
        equivalente a la matriz de transferencia característica 2×2, evitando el
        desbordamiento de cosh(k·κ·d) en capas evanescentes gruesas.
    """
    escalar = np.ndim(f_hz) == 0
    f_arr = np.atleast_1d(np.asarray(f_hz, dtype=float))
    w = 2.0 * math.pi * f_arr
    k0 = w / C_LUZ
    dz = np.diff(z_edges)

    s11 = np.zeros(len(f_arr), dtype=np.complex128)
    s21 = np.ones(len(f_arr), dtype=np.complex128)
    s12 = np.ones(len(f_arr), dtype=np.complex128)
    s22 = np.zeros(len(f_arr), dtype=np.complex128)

    w2 = w ** 2
    for wp2_j, dz_j in zip(wp2_mid, dz):
        eps = 1.0 - wp2_j / w2
        n_idx = np.where(
            eps >= 0.0,
            np.sqrt(np.maximum(eps, 0.0)),
            1j * np.sqrt(np.maximum(-eps, 0.0)),
        )
        casi_cero = np.abs(n_idx) < 1e-12
        n_seg = np.where(casi_cero, 1e-12 + 0j, n_idx)
        rho = (1.0 - n_seg) / (1.0 + n_seg)
        p = np.exp(1j * k0 * n_seg * dz_j)
        denom = 1.0 - (rho ** 2) * (p ** 2)
        r_capa = np.where(
            casi_cero,
            -1j * k0 * dz_j / (2.0 - 1j * k0 * dz_j),
            rho * (1.0 - p ** 2) / denom,
        )
        t_capa = np.where(
            casi_cero,
            2.0 / (2.0 - 1j * k0 * dz_j),
            (1.0 - rho ** 2) * p / denom,
        )
        d_red = 1.0 - s22 * r_capa
        s11_n = s11 + (s12 * r_capa * s21) / d_red
        s21_n = (t_capa * s21) / d_red
        s12_n = (s12 * t_capa) / d_red
        s22_n = r_capa + (t_capa * s22 * t_capa) / d_red
        s11, s21, s12, s22 = s11_n, s21_n, s12_n, s22_n

    r_tot = np.real(s11 * np.conj(s11))
    t_tot = np.real(s21 * np.conj(s21))
    if escalar:
        return float(r_tot[0]), float(t_tot[0])
    return r_tot, t_tot


def medir_frecuencia_critica(z_edges, wp2_mid, f_min_hz=0.3e6, f_max_hz=30.0e6):
    """Mide la frecuencia crítica fc donde T(fc) = 0,5 mediante barrido y bisección.

    Parámetros:
        z_edges: bordes de las capas del perfil en metros.
        wp2_mid: valores de ωp² en el centro de cada capa (rad²/s²).
        f_min_hz: cota inferior del barrido inicial en Hz (por defecto 0,3 MHz).
        f_max_hz: cota superior del barrido inicial en Hz (por defecto 30,0 MHz).

    Devuelve:
        Tupla (fc_hz, barrido_f, barrido_r, barrido_t) con la frecuencia crítica medida
        por bisección (tolerancia < 1 Hz) y las curvas R(f), T(f) del barrido.
    """
    f_grueso = np.linspace(f_min_hz, f_max_hz, 120)
    fp_est = math.sqrt(float(np.max(wp2_mid))) / (2.0 * math.pi)
    f_fino = np.linspace(max(f_min_hz, fp_est - 0.5e6), min(f_max_hz, fp_est + 0.5e6), 81)
    barrido_f = np.unique(np.concatenate([f_grueso, f_fino]))
    barrido_r, barrido_t = matriz_transferencia_rt(barrido_f, z_edges, wp2_mid)

    # Localiza el primer intervalo donde T cruza 0,5
    idx_cruce = int(np.argmax(barrido_t >= 0.5))
    lo = float(barrido_f[max(0, idx_cruce - 1)])
    hi = float(barrido_f[idx_cruce])
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        _, t_mid = matriz_transferencia_rt(mid, z_edges, wp2_mid)
        if t_mid < 0.5:
            lo = mid
        else:
            hi = mid
    fc_hz = 0.5 * (lo + hi)
    return fc_hz, barrido_f, barrido_r, barrido_t


def simular_fdtd_1d(omega_norm, h_norm=5.0, dz=None, sigma_t=None, con_plasma=True):
    """Ejecuta una simulación FDTD 1D de Yee con corriente de plasma frío normalizada.

    Parámetros:
        omega_norm: frecuencia normalizada ω / ωp_max (> 0).
        h_norm: altura de escala normalizada de la capa de Chapman en unidades de c/ωp_max.
        dz: paso espacial en unidades de c/ωp_max (si es None se elige según omega_norm).
        sigma_t: ancho temporal del paquete gaussiano (si es None se ajusta a omega_norm).
        con_plasma: si es True incluye la capa de Chapman; si es False simula vacío puro.

    Devuelve:
        Objeto ResultadoFDTD con R, T, conservación R + T y correlación de forma en vacío.
        Usa unidades normalizadas (c = 1, ωp_max = 1, ε₀ = 1), fuente unidireccional
        TFSF, fronteras absorbentes de Mur de primer orden y flujo discreto exacto de Poynting.
    """
    if dz is None:
        dz = 0.25 if omega_norm < 1.0 else 0.003
    if sigma_t is None:
        sigma_t = 3.0 / omega_norm if omega_norm < 1.0 else 0.9

    z_capa_ini = 6.0
    z_max_capa = z_capa_ini + 3.5 * h_norm
    z_capa_fin = z_max_capa + 6.5 * h_norm
    longitud = z_capa_fin + 6.0
    n_celdas = int(round(longitud / dz))
    z = np.arange(n_celdas, dtype=float) * dz

    # Condición de estabilidad CFL del esquema Yee con corriente de plasma frío
    cfl_max = 0.995 / math.sqrt(1.0 + (0.5 * dz) ** 2)
    cfl = min(0.99, cfl_max) if omega_norm >= 1.0 else min(0.95, cfl_max)
    dt = cfl * dz

    if con_plasma:
        zeta = (z - z_max_capa) / h_norm
        wp2 = np.where(zeta > -6.0, np.exp(1.0 - zeta - np.exp(-np.maximum(zeta, -10.0))), 0.0)
        wp2[(z < z_capa_ini) | (z > z_capa_fin)] = 0.0
    else:
        wp2 = np.zeros(n_celdas, dtype=float)

    i_src = int(round(3.0 / dz))
    i_ref = int(round(1.5 / dz))
    i_trn = int(round((z_capa_fin + 3.0) / dz))

    t0 = 6.0 * sigma_t
    factor_recorrido = 2.5 if omega_norm < 1.0 else 1.5
    t_total = t0 + 6.0 * sigma_t + factor_recorrido * longitud
    n_pasos = int(math.ceil(t_total / dt))

    # Dispersión numérica exacta de Yee para la fuente TFSF unidireccional
    k_num = (2.0 / dz) * math.asin(min(0.9999999, math.sin(0.5 * omega_norm * dt) / cfl))
    z_num = math.cos(0.5 * omega_norm * dt) / math.cos(0.5 * k_num * dz)
    v_g = math.cos(0.5 * k_num * dz) / math.cos(0.5 * omega_norm * dt)

    n_arr = np.arange(n_pasos, dtype=float)
    t_e = n_arr * dt
    t_h = (n_arr + 0.5) * dt
    e_inc = np.exp(-0.5 * ((t_e - t0) / sigma_t) ** 2) * np.cos(omega_norm * (t_e - t0))
    t_h_env = t_h + 0.5 * dz / v_g
    h_inc = (np.exp(-0.5 * ((t_h_env - t0) / sigma_t) ** 2) / z_num) * np.cos(
        omega_norm * (t_h - t0) + 0.5 * k_num * dz
    )

    flujo_in = float(np.sum(e_inc[1:] * 0.5 * (h_inc[1:] + h_inc[:-1])) * dt)
    flujo_ref = 0.0
    flujo_trn = 0.0

    e_field = np.zeros(n_celdas, dtype=float)
    h_field = np.zeros(n_celdas, dtype=float)
    j_field = np.zeros(n_celdas, dtype=float)
    coef_mur = (cfl - 1.0) / (cfl + 1.0)
    wp2_dt = wp2 * dt

    serie_trn = np.empty(n_pasos, dtype=float)
    for n in range(n_pasos):
        e_izq_ant = e_field[1]
        e_der_ant = e_field[-2]
        h_ref_ant = h_field[i_ref]
        h_trn_ant = h_field[i_trn]

        h_field[:-1] -= cfl * (e_field[1:] - e_field[:-1])
        h_field[i_src - 1] += cfl * e_inc[n]

        flujo_ref += (-e_field[i_ref + 1] * 0.5 * (h_field[i_ref] + h_ref_ant)) * dt
        flujo_trn += (e_field[i_trn + 1] * 0.5 * (h_field[i_trn] + h_trn_ant)) * dt
        serie_trn[n] = e_field[i_trn + 1]

        j_field += wp2_dt * e_field
        e_field[1:-1] -= cfl * (h_field[1:-1] - h_field[:-2]) + dt * j_field[1:-1]
        e_field[i_src] += cfl * h_inc[n]

        e_field[0] = e_izq_ant + coef_mur * (e_field[1] - e_field[0])
        e_field[-1] = e_der_ant + coef_mur * (e_field[-2] - e_field[-1])

    r_med = flujo_ref / flujo_in
    t_med = flujo_trn / flujo_in

    # Correlación máxima alineando fase portadora dentro de un ciclo alrededor del retardo de grupo
    desfase_pasos = int(round((z[i_trn + 1] - z[i_src]) / (v_g * dt)))
    corr = 0.0
    if not con_plasma and desfase_pasos < n_pasos - 20:
        margen = max(2, int(math.ceil(math.pi / (omega_norm * dt))) + 2)
        corrs = []
        for shift in range(max(1, desfase_pasos - margen), min(n_pasos - 10, desfase_pasos + margen + 1)):
            a = e_inc[: n_pasos - shift]
            b = serie_trn[shift:]
            norma = float(np.linalg.norm(a) * np.linalg.norm(b))
            if norma > 0.0:
                corrs.append(float(np.dot(a, b) / norma))
        if corrs:
            corr = max(corrs)

    return ResultadoFDTD(
        omega_norm=float(omega_norm),
        con_plasma=bool(con_plasma),
        r_medido=float(r_med),
        t_medido=float(t_med),
        r_mas_t=float(r_med + t_med),
        correlacion_forma=corr,
        flujo_incidente=flujo_in,
        flujo_reflejado=float(flujo_ref),
        flujo_transmitido=float(flujo_trn),
        n_celdas=n_celdas,
        n_pasos=n_pasos,
        dz=float(dz),
        dt=float(dt),
    )


def _integrar_salto_snell(f_hz, theta0_deg, n_pasos):
    """Integra dx/dz = tan(theta) con desingularización z = z_turn - u² hasta el retorno."""
    w = 2.0 * math.pi * f_hz
    sin0 = math.sin(math.radians(theta0_deg))
    n2_max = 1.0 - (frecuencia_plasma_rad(N_MAX) ** 2) / (w ** 2)
    if n2_max > sin0 ** 2:
        # El rayo atraviesa la capa completa sin punto de retorno
        z_arr = np.linspace(0.0, Z_DOM_MAX, n_pasos)
        wp = frecuencia_plasma_rad(densidad_chapman(z_arr))
        n2 = np.maximum(1.0 - (wp ** 2) / (w ** 2), sin0 ** 2 + 1e-12)
        dx_dz = sin0 / np.sqrt(n2 - sin0 ** 2)
        dz = np.diff(z_arr)
        x_arr = np.concatenate([[0.0], np.cumsum(0.5 * (dx_dz[:-1] + dx_dz[1:]) * dz)])
        return None, None, x_arr, z_arr

    # Bisección para localizar el punto de retorno z_turn donde n(z)^2 = sin(theta0)^2
    lo, hi = 0.0, Z_MAX
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        wp_mid = frecuencia_plasma_rad(densidad_chapman(mid))
        n2_mid = 1.0 - (wp_mid ** 2) / (w ** 2)
        if n2_mid > sin0 ** 2:
            lo = mid
        else:
            hi = mid
    z_turn = 0.5 * (lo + hi)

    u = np.linspace(math.sqrt(z_turn), 0.0, n_pasos + 1)
    u_mid = 0.5 * (u[:-1] + u[1:])
    du = np.abs(np.diff(u))
    z_sub = z_turn - u_mid ** 2
    wp_sub = frecuencia_plasma_rad(densidad_chapman(z_sub))
    n2_sub = 1.0 - (wp_sub ** 2) / (w ** 2)
    dx_du = 2.0 * u_mid * sin0 / np.sqrt(np.maximum(n2_sub - sin0 ** 2, 1e-30))
    dx = dx_du * du

    x_sub = np.concatenate([[0.0], np.cumsum(dx)])
    z_sub_nodos = z_turn - u ** 2
    x_mitad = float(x_sub[-1])
    x_baj = x_mitad + (x_mitad - x_sub[-2::-1])
    z_baj = z_sub_nodos[-2::-1]
    x_traj = np.concatenate([x_sub, x_baj])
    z_traj = np.concatenate([z_sub_nodos, z_baj])
    return z_turn, 2.0 * x_mitad, x_traj, z_traj


def trazar_rayo_am(f_hz=F_AM, theta0_deg=THETA_RAYO_DEG, n_pasos=4000):
    """Calcula la trayectoria y distancia de salto (skip) de una onda AM por ley de Snell.

    Parámetros:
        f_hz: frecuencia de la onda en Hz (por defecto 1,0 MHz).
        theta0_deg: ángulo de incidencia respecto a la vertical en grados (por defecto 30°).
        n_pasos: número de pasos en la malla de integración desingularizada.

    Devuelve:
        Objeto ResultadoRayo con altitud de retorno, distancia de salto, trayectoria (x, z)
        y bandera de convergencia numérica verificada duplicando n_pasos.
    """
    z_turn, dist1, x_traj, z_traj = _integrar_salto_snell(f_hz, theta0_deg, n_pasos)
    _, dist2, _, _ = _integrar_salto_snell(f_hz, theta0_deg, 2 * n_pasos)
    if dist1 is None or dist2 is None:
        raise ValueError("La onda no se refleja en el perfil para los parámetros dados.")
    diff_rel = abs(dist2 - dist1) / max(abs(dist2), 1.0)
    convergencia_limpia = diff_rel < 1e-4
    return ResultadoRayo(
        f_hz=float(f_hz),
        theta0_deg=float(theta0_deg),
        z_turn_m=float(z_turn),
        distancia_salto_m=float(dist2),
        x_traj_m=x_traj,
        z_traj_m=z_traj,
        convergencia_limpia=convergencia_limpia,
        diff_rel_convergencia=float(diff_rel),
    )


def trazar_rayo_frecuencia(f_hz, theta0_deg=THETA_RAYO_DEG, n_pasos=400):
    """Devuelve la trayectoria (x, z) en metros para cualquier frecuencia (reflejada o transmitida).

    Parámetros:
        f_hz: frecuencia de la onda en Hz.
        theta0_deg: ángulo inicial respecto a la vertical en grados.
        n_pasos: resolución de puntos de la trayectoria.

    Devuelve:
        Tupla (reflejado, x_traj_m, z_traj_m) donde reflejado indica si hay retorno.
    """
    z_turn, _, x_traj, z_traj = _integrar_salto_snell(f_hz, theta0_deg, n_pasos)
    return (z_turn is not None), x_traj, z_traj


def simular():
    """Ejecuta los dos métodos numéricos (TMM + FDTD 1D) y el trazado de rayos AM.

    Parámetros:
        Ninguno.

    Devuelve:
        Objeto SimulacionPlasma con perfiles, curvas R(f)/T(f), resultados FDTD,
        trayectoria del rayo AM y diccionario `medidas` listo para exportar a JSON.
    """
    z_edges = np.linspace(Z_DOM_MIN, Z_DOM_MAX, N_CAPAS_TMM + 1)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    n_mid = densidad_chapman(z_mid)
    wp_mid = frecuencia_plasma_rad(n_mid)
    wp2_mid = wp_mid ** 2

    fp_max_hz = frecuencia_plasma_hz(N_MAX)
    wp_max_rad = frecuencia_plasma_rad(N_MAX)

    # Método 1: Matriz de transferencia en SI reales
    r_am_tmm, t_am_tmm = matriz_transferencia_rt(F_AM, z_edges, wp2_mid)
    r_sat_tmm, t_sat_tmm = matriz_transferencia_rt(F_SAT, z_edges, wp2_mid)
    fc_medida_hz, barrido_f, barrido_r, barrido_t = medir_frecuencia_critica(z_edges, wp2_mid)

    # Método 2: FDTD 1D en unidades normalizadas (c = 1, ωp_max = 1)
    omega_am_norm = (2.0 * math.pi * F_AM) / wp_max_rad
    omega_sat_norm = (2.0 * math.pi * F_SAT) / wp_max_rad

    fdtd_am = simular_fdtd_1d(omega_am_norm, con_plasma=True)
    fdtd_sat = simular_fdtd_1d(omega_sat_norm, con_plasma=True)
    fdtd_vacio_am = simular_fdtd_1d(omega_am_norm, con_plasma=False)
    fdtd_vacio_sat = simular_fdtd_1d(omega_sat_norm, con_plasma=False)

    # Método 3 (opcional si converge limpio): distancia de salto AM a 30°
    rayo_am = trazar_rayo_am(F_AM, THETA_RAYO_DEG)

    # Perfil fino para graficación y verificación
    z_perfil = np.linspace(50.0e3, 750.0e3, 701)
    n_perfil = densidad_chapman(z_perfil)
    fp_perfil = frecuencia_plasma_hz(n_perfil)

    medidas = {
        "e_C": E_CARGA,
        "m_e_kg": M_ELECTRON,
        "eps0_F_m": EPSILON_0,
        "c_m_s": C_LUZ,
        "n_max_m3": N_MAX,
        "z_max_km": Z_MAX / 1.0e3,
        "H_escala_km": H_ESCALA / 1.0e3,
        "fp_max_analitico_MHz": fp_max_hz / 1.0e6,
        "fc_medida_MHz": fc_medida_hz / 1.0e6,
        "fc_diferencia_rel_pct": abs(fc_medida_hz - fp_max_hz) / fp_max_hz * 100.0,
        "f_AM_MHz": F_AM / 1.0e6,
        "omega_AM_sobre_wp_max": omega_am_norm,
        "R_AM_tmm": r_am_tmm,
        "T_AM_tmm": t_am_tmm,
        "R_AM_fdtd": fdtd_am.r_medido,
        "T_AM_fdtd": fdtd_am.t_medido,
        "diff_R_AM_pct": abs(fdtd_am.r_medido - r_am_tmm) * 100.0,
        "f_sat_GHz": F_SAT / 1.0e9,
        "omega_sat_sobre_wp_max": omega_sat_norm,
        "R_sat_tmm": r_sat_tmm,
        "T_sat_tmm": t_sat_tmm,
        "R_sat_fdtd": fdtd_sat.r_medido,
        "T_sat_fdtd": fdtd_sat.t_medido,
        "diff_T_sat_pct": abs(fdtd_sat.t_medido - t_sat_tmm) * 100.0,
        "fdtd_vacio_AM_R_mas_T": fdtd_vacio_am.r_mas_t,
        "fdtd_vacio_AM_correlacion": fdtd_vacio_am.correlacion_forma,
        "fdtd_vacio_sat_R_mas_T": fdtd_vacio_sat.r_mas_t,
        "fdtd_vacio_sat_correlacion": fdtd_vacio_sat.correlacion_forma,
        "theta_rayo_AM_deg": THETA_RAYO_DEG,
        "z_retorno_AM_km": rayo_am.z_turn_m / 1.0e3,
        "distancia_salto_AM_km": rayo_am.distancia_salto_m / 1.0e3,
        "salto_convergencia_limpia": rayo_am.convergencia_limpia,
        "salto_diff_rel": rayo_am.diff_rel_convergencia,
        "eps_AM_en_zmax": permitividad_plasma(F_AM, wp_max_rad),
        "eps_sat_en_zmax": permitividad_plasma(F_SAT, wp_max_rad),
    }

    return SimulacionPlasma(
        z_perfil_m=z_perfil,
        n_perfil_m3=n_perfil,
        fp_perfil_hz=fp_perfil,
        barrido_f_hz=barrido_f,
        barrido_r=barrido_r,
        barrido_t=barrido_t,
        fdtd_am=fdtd_am,
        fdtd_sat=fdtd_sat,
        fdtd_vacio_am=fdtd_vacio_am,
        fdtd_vacio_sat=fdtd_vacio_sat,
        rayo_am=rayo_am,
        medidas=medidas,
    )


if __name__ == "__main__":
    import json

    sim = simular()
    print(json.dumps(sim.medidas, indent=2, ensure_ascii=False))
    print("Fragmento de código:")
    for linea in extraer_fragmento_codigo():
        print(" ", linea)
