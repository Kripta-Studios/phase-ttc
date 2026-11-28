# WP7 · Camino mínimo al primer control del detector aprendido

Auditoría de solo lectura posterior al control clásico. No se abrió ninguna de las ocho
secuencias reservadas y no se ejecutó GPU, que permanece asignada a WP1.

## Material realmente disponible

El árbol hermano `phase-ttc-detection-local` conserva un runtime label-free verificado y el
checkpoint piloto:

- `output/portable_experiments/pilot256_seed7_velocity_v1/checkpoint.pt`;
- 498.531.791 bytes;
- SHA-256 `dc0ce304ad1c8a791ef66395be85b09f22526bc11a834472dcb18ce16384e338`;
- runner `scripts/infer_monodgp_eap.py`;
- entorno `.venv-detector`, PyTorch/CUDA;
- pesos y fuentes congeladas junto al run.

La inferencia ya demostró carga estricta y paridad exacta sobre sus poblaciones históricas. El
modelo recibe RGB completo y calibración, no cajas GT, y emite cuboides monoculares que el
adaptador proyecta al plano de eventos.

## Exposición del checkpoint

El piloto aprendió sobre 256 imágenes de dos secuencias:

- `qGsgzl4Q8B`;
- `nRcwUlHyAd`.

La selección del run leyó etiquetas de 256 imágenes de:

- `JaGC4Q9pgU`;
- `2Y46OkK3ff`.

Las cuatro están en las 32 secuencias de desarrollo de WP7. Ninguna pertenece a las ocho
reservadas. El manifest candidato 24/8/8 sí enumera identidades de las 40 secuencias, pero el
piloto materializó medios y etiquetas solo de esas cuatro; calibration quedó sin leer.

Consecuencia: el checkpoint es compatible para un control técnico inmediato, pero **no es una
predicción fuera de pliegue para las 32 secuencias**. Una primera cifra descriptiva debe usar
las otras 28 secuencias de desarrollo y declarar la exclusión. Las cuatro expuestas pueden
usarse únicamente para paridad/smoke, no para el contraste primario.

## Camino más corto sin GPU ahora

1. Desde `PARTITION.json`, construir un manifest label-free de tokens para las 32 secuencias de
   desarrollo usando solo `sample_token`, `sequence_id`, relojes, miembros RGB y calibración.
   Fallar si aparece cualquiera de los ocho IDs reservados.
2. Marcar en ese manifest las cuatro secuencias expuestas y congelar dos poblaciones:
   `dev28_unseen_by_pilot` (control descriptivo inicial) y `dev4_exposed_smoke`.
3. Verificar antes de ejecutar las huellas del checkpoint, preregistro, fuentes congeladas,
   manifest de medios y entorno. No cargar anotaciones.
4. Cuando WP1 libere la GPU, ejecutar `scripts/infer_monodgp_eap.py --tokens-json ...` una
   secuencia cada vez, guardando predicciones y recibo por secuencia. El runner ya evita
   anotaciones mediante `EAPRGBInputs`.
5. Sellar las 28 predicciones antes de abrir cajas para puntuarlas con el contrato WP7:
   presupuesto máximo 32, IoU 0,5/0,3, cobertura, seguimiento, historia TTC y latencia.

Este recorrido reutiliza código, pesos y medios existentes; no necesita entrenamiento ni una
caché RGB nueva. Es el control aprendido más barato, pero solo responde si el piloto transfiere
a otras secuencias de desarrollo.

## Camino necesario para el resultado WP7 válido en las 32

Después del control dev28 hacen falta productores fuera de pliegue dentro de las 32:

1. definir cuatro pliegues de ocho secuencias completas, sin tocar la reserva;
2. entrenar o reajustar un detector por pliegue exclusivamente en las otras 24;
3. seleccionar checkpoints dentro de esas 24, nunca en las ocho puntuadas;
4. materializar cajas OOF para las 32 con hashes de secuencias vistas;
5. comparar esas cajas contra el control clásico y pasarlas a WP8.

El checkpoint piloto no sustituye estos cuatro ajustes. Tampoco debe concluirse que el detector
entrenado falla porque el control heurístico no superó su gate: son brazos y preguntas
distintos.

## Bloque reservado

Los IDs reservados siguen cerrados. El runtime piloto no consumió sus medios durante train o
selección, pero eso no autoriza inferencia exploratoria sobre ellos. Solo WP8 puede abrirlos tras
congelar detector, tracker, cabezas, configuración y scorer.
