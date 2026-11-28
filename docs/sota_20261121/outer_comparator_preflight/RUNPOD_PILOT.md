# Paquete de código para el piloto Runpod

Este paquete prepara los dos pilotos de una época para **una RTX 4090**. Es sólo
código: no contiene datos, modelos, checkpoints, secretos, historial Git ni
credenciales. Tampoco crea ni inicia recursos cloud.

## Artefacto local y refresco

Desde la raíz del repositorio:

```powershell
py -3.11 scripts\runpod_pilot\build_code_bundle.py
Get-FileHash artifacts\runpod_code\phase_ttc_runpod_pilot_code.tar.gz -Algorithm SHA256
Get-Content artifacts\runpod_code\phase_ttc_runpod_pilot_code.tar.gz.sha256
```

El comando es repetible y debe ejecutarse otra vez después de cualquier cambio de
WP1, WP3 o WP5. Produce, en un directorio ignorado por Git:

- `artifacts/runpod_code/phase_ttc_runpod_pilot_code.tar.gz`;
- `artifacts/runpod_code/phase_ttc_runpod_pilot_code.tar.gz.sha256`;
- `artifacts/runpod_code/phase_ttc_runpod_pilot_code.tar.gz.receipt.json`.

Dentro del tar quedan `MANIFEST.sha256` por miembro y `BUNDLE_INDEX.json`. El
constructor usa una lista positiva de árboles Python/configs/receipts, rechaza
extensiones de datos, medios, modelos y nombres que puedan contener secretos, y
genera un tar determinista (mtime/uid/gid fijos).

## Entorno Linux fijado

- Linux x86_64, Python 3.11.
- `uv 0.10.10` o posterior compatible.
- `uv sync --frozen --no-dev --extra geometry` desde `pyproject.toml` + `uv.lock`.
- PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, CUDA runtime 12.8.
- Hardware decidido: una RTX 4090; ejecutar los pilotos secuencialmente.

El runtime histórico declarado por Garl-TTC (`Python >=3.8,<3.11`, PyTorch
`1.12.1+cu113`) se conserva sólo como referencia de procedencia. Ambos pilotos
se miden en el port moderno cu128; sus tiempos no se presentan como tiempos del
runtime histórico.

En Linux, tras extraer:

```bash
tar -xzf phase_ttc_runpod_pilot_code.tar.gz
cd phase_ttc_runpod_pilot_code
uv sync --frozen --no-dev --extra geometry
uv run bash scripts/runpod_pilot/preflight.sh "$PWD" \
  --require-final-entrypoints --garl-release-root /ruta/al/checkout_garl_fijado
```

El preflight verifica el manifiesto, Python, versiones bloqueadas e imports; no
consulta datos ni llama a CUDA.

## Interfaces de datos externas

WP4 no empaqueta datos. Los roots se preparan por sus propietarios y se pasan por
CLI:

- R_A5/WP5: bundle portable con `PATH_MAP_RECEIPT.json`, schema
  `p_rgb_linux_path_map_v1`. Resuelve por IDs `p_rows`, `query_index`,
  `rgb_cache_root` y `dino_root`; no reescribe los manifiestos científicos.
- Garl/WP3: root con `manifest.json`, schema
  `phase_ttc_garl_p_visual_cache_v1`, 53.890 filas P y shards
  `train/shard-*.npz`. No se incluye aquí.
- Garl upstream: checkout separado, sin historial innecesario, fijado al commit
  `256661242b8a7f5e56aa3c1c02348b30f6e89de6`; tampoco forma parte del bundle.

Ningún wrapper asume `/workspace`. Se pasan raíces explícitas y se exige que el
directorio de salida esté ausente o vacío.

## Batch único y recibo terminal

```bash
export PHASE_TTC_CODE_ROOT="$PWD"
export PHASE_TTC_DATA_BUNDLE_ROOT=/ruta/al/bundle_wp5
export PHASE_TTC_GARL_DATA_ROOT=/ruta/al/bundle_wp3
export PHASE_TTC_GARL_RELEASE_ROOT=/ruta/al/checkout_garl_fijado
export PHASE_TTC_RUN_ROOT=/ruta/nueva/runpod_pilot_run
# Opcional: disco local efímero del Pod GPU; nunca usar aquí el volumen /workspace.
export PHASE_TTC_NVME_ROOT=/ruta/al/nvme_efimero/phase_ttc_inputs

uv run bash scripts/runpod_pilot/run_batch.sh
```

Opcionales: `PHASE_TTC_PATH_MAP_RECEIPT` y `PHASE_TTC_TRAINING_PROTOCOL`
sobrescriben únicamente rutas por defecto dentro del bundle WP5. El batch ejecuta
preflight, R_A5 y Garl P en serie. Siempre intenta escribir
`RUNPOD_BATCH_RECEIPT.json`, incluso si falla un paso; no registra valores de
variables de entorno ni secretos.

Si se define `PHASE_TTC_NVME_ROOT`, el batch copia primero los bundles R_A5 y
Garl desde el volumen de red al NVMe local, calcula SHA-256 de cada archivo y
vuelve a verificar el destino. La copia es idempotente: reutiliza un destino sólo
si su receipt interno y todos sus hashes coinciden; si existe un destino ajeno,
falla sin mezclarlo. Los tiempos `stage_r_a5` y `stage_garl_p` quedan separados
del tiempo de entrenamiento en `RUNPOD_BATCH_RECEIPT.json`, y se guardan receipts
detallados bajo `$PHASE_TTC_RUN_ROOT/staging/`.

`PHASE_TTC_RUN_ROOT` debe permanecer en el volumen persistente (`/workspace` en
el Pod actual). Checkpoints, logs y receipts se escriben siempre allí; el NVMe
contiene sólo copias efímeras de inputs para evitar releer NPZ por red durante el
reloj. Antes de ejecutar, comprobar que el NVMe tenga capacidad para ambos trees
y el margen temporal del framework.

Al terminar, descargar el directorio completo de run, verificar sus hashes y
**parar el compute**. El script no detiene infraestructura porque este paquete no
posee credenciales ni autoridad de control plane.

### R_A5 standalone en la 4090

R_A5 no espera a Garl. En el Pod GPU, con el código/env/bundle persistentes ya
montados y un scratch local explícito:

```bash
export PHASE_TTC_CODE_ROOT=/workspace/phase-ttc-code
export PHASE_TTC_ENV_ROOT=/workspace/env/phase-ttc-py311
export PHASE_TTC_DATA_BUNDLE_ROOT=/workspace/r_a5_bundle
export PHASE_TTC_RUN_ROOT=/workspace/phase-ttc/runs/r_a5
export PHASE_TTC_NVME_ROOT=/ruta/real/al/scratch_local_del_pod
bash /workspace/phase-ttc-code/scripts/runpod_pilot/run_r_a5_standalone.sh
```

El orden es inmutable: `VERIFY_GATE` sobre el bundle persistente, `STAGE_NVME`
con copia y SHA en una sola lectura de red por archivo, y `TRAIN_EPOCH` desde el
scratch. Cada paso tiene stdout, stderr, código de salida y reloj separados. El
recibo terminal `R_A5_STANDALONE_RECEIPT.json` se intenta escribir incluso ante
fallo y añade SHA-256 de todos los outputs. Todo resultado vive bajo
`/workspace/phase-ttc/runs/r_a5`; el scratch no recibe checkpoints ni receipts.

### Garl standalone tras autorización

No ejecutar hasta que el manifest final indique `COMPLETE`, sus 211 shards estén
presentes y el merge de código quede congelado. Después de refrescar/reextraer el
bundle de código, usar un run root nuevo:

Antes de reservar GPU, ejecutar en el Pod CPU el gate de import y forward real:

```bash
PYTHONPATH=/workspace/garl-release:/workspace/phase-ttc-code:/workspace/phase-ttc-code/src \
  /workspace/env/phase-ttc-py311/bin/python \
  /workspace/phase-ttc-code/scripts/runpod_pilot/garl_cpu_preflight.py \
  --release-root /workspace/garl-release \
  --cache-manifest /workspace/phase-ttc/garl/manifest.json \
  --output /workspace/phase-ttc/runs/garl_cpu_preflight/GARL_CPU_FORWARD_PREFLIGHT.json \
  --rows 2
```

Este gate valida el manifest y los 211 shards antes de abrir dos filas mediante
`VisualPCache`, comprueba el commit upstream, importa `prepare_optimizer` y
`TTCNetwork`, y exige pérdidas CPU finitas. La config oficial se valida contra el
SHA-256 del blob LF `ff09557e8526c94b1a654d03e4291adb0dfa8e0e1877ff6709a56e6b45af12b4`;
un checkout CRLF sólo se admite si normaliza exactamente a esos bytes, y el
recibo conserva ambos datos de procedencia. Un manifest parcial o ausente es un
fallo cerrado y no autoriza encender GPU.

```bash
export PHASE_TTC_GARL_DATA_ROOT=/workspace/phase-ttc/garl
export PHASE_TTC_GARL_RELEASE_ROOT=/workspace/garl-release
export PHASE_TTC_RUN_ROOT=/workspace/phase-ttc/runs/garl_p
export PHASE_TTC_NVME_ROOT=/ruta/real/al/scratch_local_del_pod
bash /workspace/phase-ttc-code/scripts/runpod_pilot/run_garl_standalone.sh
```

El wrapper ejecuta preflight de commit/config/imports, copia sólo Garl al NVMe y
lanza `garl_p_epoch`; R_A5 no se vuelve a copiar ni ejecutar. Outputs y receipt
batch permanecen en `/workspace`.

Si el Pod se detiene, el container disk y `/tmp` pueden desaparecer; `/workspace`
conserva código, entorno y datos. Al reiniciar, esperar SSH y comprobar
`nvidia-smi`, `git --version` y el preflight. La imagen actual arranca como root y
su bootstrap instala `openssh-server rsync ca-certificates git libgomp1`; si se
recrea fuera de ese bootstrap, ejecutar primero:

```bash
apt-get update -qq
apt-get install -y -qq openssh-server rsync ca-certificates git libgomp1
```

No usar `sudo` dentro de esta imagen root. El extra Python `geometry` ya vive en
`/workspace/env/phase-ttc-py311` y debe sobrevivir al stop/start.

## Staging CPU y alcance del smoke local

Ruta acordada del Pod CPU: código en `/workspace/phase-ttc-code` y entorno en
`/workspace/env/phase-ttc-py311`; no usar `/workspace/phase-ttc/garl`. Si el
entorno ya existe, `uv sync --frozen --no-dev --extra geometry --python
/workspace/env/phase-ttc-py311/bin/python` debe reutilizarlo. La caché transitoria
creada para esa instalación se puede borrar después de comprobar imports; no se
borra ninguna caché preexistente.

WSL2 Ubuntu 24.04 está disponible, pero su sistema base es Python 3.12 y no tiene
el entorno CUDA cu128 bloqueado. Para evitar otra instalación de varios GiB, el
smoke WSL se limita a extracción, manifiesto, sintaxis/`compileall` Linux y
presencia de entrypoints. Los imports completos y versiones cu128 se validan en
el Pod CPU antes de abrir datos o iniciar entrenamiento. Ningún script depende de
una `.venv` hardcodeada; todos usan el Python/`uv run` del caller.
