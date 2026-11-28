# Recibo teacher exterior y consumer E_A5

## Resultado

El extractor teacher es admisible como privilegio de entrenamiento congelado: corresponde
a `facebook/dinov3-convnext-large-pretrain-lvd1689m`, revisión
`e959efa74c867491dcfe3ec3e4f97382e39025b3`, con pesos ordenados
`96ad081d5863ba14707d2e3bb734b7fa8dfbf3248cb67ddfcc74d86dd160d628`.
Los recibos fijan cero actualizaciones sobre TRAIN40 y ninguna lectura de targets TTC.

El consumer es exclusivamente **E_A5 de eventos con supervisión DINO relacional auxiliar**.
No es R_A5 RGB y no constituye evidencia del contraste PHASE_RGB_BOX ni de precisión exterior.

Outer-0 produce 72.312 claves train y excluye 16.432 claves de ocho secuencias. Los doce
shards físicos mixtos se resuelven leyendo primero `tokens`; solo después se indexan las
observaciones de eventos y los targets relacionales label-free. El hash de claves train
ordenadas es `c4cd872ebdc664b5f86546f84e420284fb155a198a5b514fb52cf2cb428a198f`.

La prueba CPU real consumió dos filas de un shard mixto, con cero filas exteriores, sin
leer `target_ttc`, sin GPU, sin entrenamiento y sin evaluar precisión. Los eventos tuvieron
shape `[2,3,12,128,128]` y los targets relacionales `[2,2,6,32,32]`.

Guardas validadas: hash de protocolo y configuración, fold y semilla en la clave del rol;
hashes de manifiesto, freeze, admission y pesos teacher; paridad exacta de `tokens` entre
los 2.774 pares de shards; exclusión por secuencia antes de arrays; conteo completo
72.312 + 16.432 = 88.744; y banderas negativas explícitas para TTC exterior, precisión,
GPU y entrenamiento.

El ingreso de datos de una época está técnicamente definido, pero un entrenamiento de época
no debe lanzarse todavía: falta conectar este consumer al loop E_A5 configurable, congelar
su contrato de optimizador/modelo y verificar checkpointing. `training_ready` permanece
falso en el recibo.

## Decisión de cierre

No se debe continuar gastando cómputo en E_A5 auxiliar. La siguiente acción primaria es
materializar el RGB que falta para las 16 secuencias no preparadas y ejecutar R_A5 y Garl
RGB con exactamente las mismas filas, cajas, historia causal, teacher privilege y rotación.
Solo esa ruta responde al contraste principal a información igual.

El protocolo requiere 225 ajustes: 5 folds exteriores × (4 interiores + 1 refit) × 3
semillas × 3 productores. La medición existente de la ruta RGB proyecta 4,36 h para construir
la caché de unas 71.000 filas y 1,87 h por pasada, explícitamente antes del cómputo del modelo.
No es una medida de época R_A5 o Garl y no se usa como si lo fuera. Como comprobación de
orden de magnitud únicamente:

- si la caché se construye una vez por cada uno de los 25 roles de split y se reutiliza entre
  semillas/productores, su componente sería 25 × 4,36 = **109 h**;
- si las 225 ejecuciones pagasen una pasada de datos independiente, esa sola pasada sumaría
  225 × 1,87 = **420,75 h**;
- multiplicar 1,87 h por las épocas sería especulativo: R_A5 y Garl tienen recetas distintas,
  la cifra excluye cómputo del modelo y todavía no existe una época equivalente medida.

Por tanto, estas cifras son estimaciones condicionadas de E/S/preparación, no un presupuesto
de entrenamiento ni una promesa de tiempo de finalización.

## Reproducción

```powershell
.venv\Scripts\python.exe -m operational.outer_comparator_preflight.outer_role_consumer `
  --event-root $env:PHASE_TTC_EVENT_INPUT_CACHE `
  --teacher-source-root $env:PHASE_TTC_TEACHER_SOURCE `
  --protocol docs\sota_20261121\matched_outer\PROTOCOL.json `
  --config docs\sota_20261121\outer_comparator_preflight\PREFLIGHT.json `
  --outer-fold 0 `
  --seed 7 `
  --max-rows 2 `
  --output-dir docs\sota_20261121\outer_comparator_preflight
```
