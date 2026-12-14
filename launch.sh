#!/bin/bash
# launch.sh — puerta con ESPERA + lanzamiento directo de agy para
# frecuencia-plasma v1.0.0. Detrás de cuadricula-17x17 en la cola Magi:
# espera a que el vídeo anterior exista, a que la carga baje de 4
# y a que no haya ningún agy construyendo; solo entonces lanza.
# No pelea por carga con el coordinador de re-render ni con los
# builds en curso en Magi.
# Espera hasta 6 horas (720 esperas de 30 s); si no se abre, sale
# sin lanzar y el agente principal lo relanza.
cd /home/rixuko/frecuencia-plasma || exit 1
_GATE_OPEN=0
for _i in $(seq 1 720); do
  _LOAD=$(awk '{print $1}' /proc/loadavg)
  _OK=$(awk -v l="$_LOAD" 'BEGIN{print (l < 4)}')
  if [ "$_OK" = "1" ] && ! pgrep -f 'agy[ ]--model' >/dev/null 2>&1 && [ -f /home/rixuko/cuadricula-17x17/video/cuadricula-17x17-9x16-v100.mp4 ]; then
    _GATE_OPEN=1
    break
  fi
  sleep 30
done
if [ "$_GATE_OPEN" != "1" ]; then
  echo "puerta no se abrio en 720 esperas, no se lanza" > agy-frecuencia-plasma.log
  exit 2
fi
export XDG_RUNTIME_DIR=/run/user/1001
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1001/bus
systemd-run --user --pipe --wait /home/rixuko/.local/bin/agy --model gemini-4-hydrogen-high --dangerously-skip-permissions --add-dir /home/rixuko/frecuencia-plasma -p 'Lee el archivo SPEC.md de este directorio y construye el proyecto v1.0.0 exactamente segun ese SPEC: codigo, tests, video y entrega. Al terminar, haz commit en dev y push a origin/dev, y escribe un informe con HEAD, tests, md5 del video y numeros medidos.' > agy-frecuencia-plasma.log 2>&1
echo "agy exit=$?" >> agy-frecuencia-plasma.log
