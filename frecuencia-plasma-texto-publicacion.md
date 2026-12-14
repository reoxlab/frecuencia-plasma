# frecuencia-plasma — texto de publicación (mar 23 feb 2027 19:00 CST)

## Instagram

¿Por qué la radio AM rebota en el cielo y la señal de un satélite lo atraviesa sin problema?

La ionosfera es un plasma frío de electrones e iones cuya densidad máxima alcanza 10¹² m⁻³ a 300 km de altitud. Al calcular su frecuencia crítica medida mediante matriz de transferencia en 4 000 capas y contrastarla con FDTD 1D, obtenemos fc = 8,98 MHz.

A 1,0 MHz (radio AM), la onda queda por debajo de ese umbral (ω < ωp): su permitividad se vuelve negativa y se refleja por completo (R = 1,00; T = 0,00), regresando a tierra tras un salto de 239,5 km con ángulo inicial de 30°. A 1,5 GHz (enlace por satélite), supera ampliamente la frecuencia de plasma (ω > ωp) y atraviesa la capa intacta (T = 1,00; R = 0,00).

Simulado con Python (matriz de transferencia y malla Yee FDTD 1D). Código completo en @reoxlab.

#ReoxLab #CienciaSinHumo #Fisica #Plasma #Ionosfera #Radio #Python #cfd

## Threads

¿Por qué la radio AM rebota en la ionosfera y el satélite la atraviesa?

Simulando la capa F de Chapman con matriz de transferencia y FDTD 1D en Python, medimos la frecuencia crítica en fc = 8,98 MHz: a 1,0 MHz la AM se refleja (R = 1,00) y regresa a 239,5 km, mientras a 1,5 GHz el satélite pasa limpio (T = 1,00). #ReoxLab #cfd

## Facebook

¿Por qué una emisora de radio AM puede escucharse más allá del horizonte mientras la señal de un satélite atraviesa la misma atmósfera sin desviarse?

La respuesta está en la frecuencia de plasma de la ionosfera. En nuestra simulación en Python (sin aproximaciones forzadas a mano), modelamos la capa F ionosférica con un perfil de Chapman (densidad máxima de 1,0×10¹² m⁻³ a 300 km de altitud y escala de 50 km) mediante dos métodos independientes: matriz de dispersión en unidades SI reales sobre 4 000 capas y FDTD 1D de Yee con corriente de plasma frío en unidades normalizadas.

Resultados medidos:
- Frecuencia crítica medida (T = 0,5): fc = 8,98 MHz (8,978663 MHz).
- Radio AM a 1,0 MHz (ω < ωp): permitividad negativa en la capa densa, reflexión total medida con R = 1,00 y T = 0,00 tanto en matriz de transferencia como en FDTD 1D (acuerdo dentro del 0,0004 %). Con trazado de rayos por ley de Snell a 30° de la vertical, el rayo retorna desde 197,8 km de altitud y recorre una distancia de salto de 239,5 km.
- Enlace por satélite a 1,5 GHz (ω > ωp): permitividad positiva cercana a 1 en todo el perfil y transmisión total medida con T = 1,00 y R = 0,00 en ambos métodos.

Aproximaciones documentadas en el repositorio: plasma frío sin colisiones, incidencia normal para R y T, sin campo magnético terrestre y perfil de Chapman idealizado.

Código completo en frecuencia_plasma.py. Simulado con Python. Música original CC0 1.0.

#ReoxLab #CienciaSinHumo #Fisica #Plasma #Ionosfera #cfd

## YouTube

Título: Frecuencia de plasma: por qué la AM rebota y el satélite pasa

Descripción: Simulación física en Python que compara dos métodos independientes —matriz de transferencia en unidades SI (4 000 capas) y FDTD 1D de Yee con corriente de plasma frío— sobre una capa ionosférica de Chapman (n_max = 1,0×10¹² m⁻³ a 300 km, H = 50 km). La frecuencia crítica medida en el cruce T = 0,5 es fc = 8,98 MHz. A 1,0 MHz (radio AM, ω < ωp) la onda se refleja por completo (R = 1,00; T = 0,00) y en trazado de rayos a 30° alcanza una distancia de salto de 239,5 km retornando desde 197,8 km; a 1,5 GHz (enlace satelital, ω > ωp) atraviesa la ionosfera casi intacta (T = 1,00; R = 0,00). Ambos métodos numéricos coinciden dentro del 0,001 %. Código completo: frecuencia_plasma.py. Simulado con Python. Música original CC0 1.0. #ReoxLab #CienciaSinHumo #Fisica #Plasma #Ionosfera #cfd

## X

La ionosfera actúa como espejo o ventana según la frecuencia. En nuestra simulación en Python (TMM + FDTD 1D), medimos fc = 8,98 MHz: la AM a 1,0 MHz rebota (R = 1,00, salto 239,5 km) y el satélite a 1,5 GHz pasa (T = 1,00). #ReoxLab #cfd

## Fechas de publicación
- Mar 23 feb 2027 19:00 CST: Facebook, Instagram, Threads, YouTube, X.
