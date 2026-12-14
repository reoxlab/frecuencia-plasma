# Frecuencia de plasma: por qué la radio AM rebota y el satélite pasa

Simulación en Python de la propagación de ondas electromagnéticas a través de la ionosfera terrestre (capa F con perfil de Chapman) que contrasta dos métodos numéricos independientes —matriz de dispersión/transferencia en unidades SI y FDTD 1D de Yee con corriente de plasma frío en unidades normalizadas— junto con trazado de rayos por la ley de Snell.

```text
ε(ω) = 1 − ωp² / ω²,     ωp(z) = √(n(z) · e² / (m_e · ε₀))
n(z) = n_max · exp(1 − ζ − exp(−ζ)),     ζ = (z − z_max) / H
```

## Parámetros físicos (SI)

| Magnitud | Valor |
|---|---:|
| Carga elemental `e` | `1,602176634×10⁻¹⁹ C` |
| Masa del electrón `m_e` | `9,1093837×10⁻³¹ kg` |
| Permitividad del vacío `ε₀` | `8,8541878128×10⁻¹² F/m` |
| Velocidad de la luz `c` | `299 792 458 m/s` |
| Densidad máxima `n_max` | `1,0×10¹² m⁻³` |
| Altitud del máximo `z_max` | `300,0 km` |
| Altura de escala `H` | `50,0 km` |
| Caso AM (`ω / ωp_max ≈ 0,1114`) | `1,0 MHz` |
| Caso satélite banda L (`ω / ωp_max ≈ 167,1`) | `1,5 GHz` |

## Aproximaciones del modelo

- Plasma frío sin colisiones (se omite la atenuación colisional en la capa D).
- Incidencia normal para los coeficientes de reflexión `R` y transmisión `T` (la incidencia oblicua de `30°` se utiliza únicamente en el trazado de rayos para la distancia de salto).
- Sin campo magnético terrestre (sin birrefringencia magnetoiónica ni rotación de Faraday).
- Perfil de densidad de Chapman idealizado y estacionario en 1D.

## Resultados medidos en la simulación

| Indicador medido | Resultado |
|---|---:|
| Frecuencia crítica medida `fc` (`T = 0,5`, matriz de transferencia) | `8,98 MHz` (`8,978663 MHz`) |
| Frecuencia de plasma analítica en el máximo `fp_max` | `8,98 MHz` (`8,978663 MHz`) |
| Radio AM (`1,0 MHz`) — Matriz de transferencia | `R = 1,0000` · `T = 0,0000` |
| Radio AM (`1,0 MHz`) — FDTD 1D (`∂J/∂t = ωp²·E`) | `R = 0,999997` · `T = 1,3×10⁻¹⁶` (`ΔR = 0,00035 %`) |
| Satélite (`1,5 GHz`) — Matriz de transferencia | `R = 3,0×10⁻²¹` · `T = 1,0000` |
| Satélite (`1,5 GHz`) — FDTD 1D | `R = 1,1×10⁻⁷` · `T = 1,000000` (`ΔT = 7,0×10⁻⁷ %`) |
| Conservación en vacío FDTD 1D (`R + T`) | `1,000000` (AM) · `1,0000001` (satélite) |
| Distancia de salto AM (`30°` vertical, altitud de retorno `197,8 km`) | `239,5 km` (`239,511 km`) |

## Reproducción y verificación

Requiere Python 3, NumPy, Pillow, fuentes DejaVu, `pytest` y FFmpeg con `libx264` y `aac`.

```sh
python3 render.py
python3 -m pytest -v test_frecuencia_plasma.py
```

El audio (`video/audio-cc0.wav`) se sintetiza íntegramente en `render.py` y se dedica al dominio público bajo [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode.es).
