# Arrastre, RGB causal y concordancia TTC

## Datos y relojes

En la unidad E: se contrastó el tamaño de los archivos con el inventario público guardado en el repositorio. Coincidieron los 40 HDF5 y 136 TAR RGB de entrenamiento y los 12 HDF5 y 45 TAR RGB de test. La comprobación de test se limitó a nombres y tamaños. Los experimentos de esta campaña en eAP usaron los dos clips de desarrollo de veinte recorridos ya expuestos.

El instante de consulta de GarlTTC y el final del paquete de eventos están expresados en relojes distintos. El calendario congelado vincula ambas marcas por adquisición. El fotograma RGB que comienza en ese instante sigue en exposición. Al usar únicamente exposiciones terminadas, la edad mediana del RGB es de **98,79 ms** en el primer clip y **98,05 ms** en el segundo. El p95 es **99,00 ms** en ambos. El cálculo supone que el fotograma se puede leer inmediatamente al acabar la exposición. [Medición sin etiquetas](FRAME_AGE.json)

## Propuestas

De los 35 objetos sin localizar en el primer clip, 20 tenían una propuesta con IoU entre 0,3 y 0,5, y para 15 el mejor IoU era inferior a 0,3. La unión retrospectiva del arrastre con todas las propuestas del detector RGB histórico alcanzó 200/226 localizaciones con presupuesto ampliado. Esos fotogramas terminaban de exponerse después del corte. [Desglose y límites](../parallel_followup/CARRY_GAPS.md)

Reservar ocho de las 32 plazas para regiones de alta actividad de eventos produjo 190 localizaciones frente a 191 con arrastre en el primer clip, y 210 frente a 215 en el segundo. La mezcla recuperó seis objetos y desplazó siete en el primero. En el segundo desplazó cinco sin recuperar ninguno. [Predicciones selladas y resultados](../event_proposal_saliency/REPORT.md)

El refinador de coordenadas aprendido con datos del piloto alcanzó **194/226** y **219/264** con las mismas 32 cajas. Tras reiniciar el tracker al principio de cada clip, la cobertura TTC cambió de 161 a 167 y de 186 a 184. En los objetos con TTC válido en ambos brazos, los intervalos de la diferencia de MAE incluyen cero. [Ajuste de cajas y repetición del tracker](../learned_box_refiner/REPORT.md)

La combinación de hasta ocho detecciones RGB de SSDLite y 24 cajas del arrastre alcanzó **195/226** y **235/264**. La regla se aplicó a fotogramas cuya exposición ya había terminado. Se compararon cajas en la convención de píxeles del conjunto publicado, con alineamiento espacial aproximado. [Resultados de SSDLite](../event_proposal_ssdlite/REPORT.md)

En una segunda prueba, fijada después de conocer la localización, se repitieron el tracker y la cabeza TTC desde cero en los mismos ocho instantes de cada clip. Con SSDLite hubo **163 frente a 161 TTC válidos** en el primero y **199 frente a 186** en el segundo. En las observaciones válidas para ambos brazos, el cambio de MAE fue de −0,407 s (IC 95 % [−0,986, +0,156], n=152) y −0,228 s ([−0,735, +0,281], n=177). El aumento de cobertura sí se observa en ambos clips. Sigue abierta la magnitud de cualquier mejora de precisión. [Protocolo y reproducción](../event_proposal_ssdlite/REPRODUCTION.md)

## Transporte a otro sensor

En la secuencia suiza `thun_00_a` de DSEC-Detection, el detector de eventos entrenado en eAP localizó **43 de 610 cajas** a IoU ≥ 0,5 en 160 instantes. Los pesos permanecieron congelados. Tras conocer ese primer resultado, se aplicaron los dos brazos ya existentes al mismo calendario. El detector dual localizó **71/610** y el arrastre **67/610**. La ventaja de cobertura observada en eAP no se reprodujo en este recorrido. DSEC aporta anotaciones de detección y seguimiento para esta prueba, por lo que aquí sólo se evaluó localización. [Experimento, fuentes y metodología](../external_dsec_localization/REPORT.md)

## Reproducción de la combinación con concordancia

1. Recuperar la copia de los cinco checkpoints del ensayo natural y las emisiones en vivo de los dos clips. El repositorio conserva los calendarios, los hashes de las emisiones y los códigos de extracción y puntuación. Los medios de eAP se leen desde el disco del experimento. [Recuperación](../storage/EVIDENCE_20261129_RECOVERY.md) · [Entrenamiento de las cabezas](../dev32_outer/natural_concordance/RUNBOOK.md)
2. Preparar un manifiesto sin etiquetas para cada clip. Cada fila identifica un recorrido, instante y pista, sus dos imágenes RGB ya expuestas, el corte del stream y el checkpoint correspondiente al recorrido.
3. Emitir predicciones con la receta congelada de concordancia. Se mantiene el control RGB si los signos discrepan o la razón de magnitudes supera dos. En las filas concordantes se combinan los valores en el espacio de fase con pesos 0,75 y 0,25.
4. Verificar ambos sellos y sólo entonces unir a las referencias de desarrollo. La comparación alinea las cajas con asignación uno a uno, cuenta cobertura sobre todas las referencias y compara el error en el soporte válido común de cada par de métodos.

Desde PowerShell en la raíz del proyecto, con suficiente espacio en el directorio de destino:

```powershell
$runRoot = 'E:/PHASE_TTC_INTEGRATED_REPLAY_NEW'
foreach ($panel in '226','264') {
    $out = Join-Path $runRoot $panel
    .venv/Scripts/python -m operational.integrated_carry_concordance.live_emitter prepare --panel $panel --eap-root E:/eAP_dataset --output-dir $out
    if ($LASTEXITCODE) { throw "Falló la preparación del panel $panel" }
    .venv/Scripts/python -m operational.integrated_carry_concordance.live_emitter emit --panel $panel --eap-root E:/eAP_dataset --output-dir $out --device cuda
    if ($LASTEXITCODE) { throw "Falló la emisión del panel $panel" }
}
```

Tras verificar ambos sellos, el siguiente comando reproduce la puntuación de desarrollo en el directorio elegido. Las carpetas de tokens contienen los calendarios congelados. Las etiquetas se abren en este paso.

```powershell
$tokensRoot = 'artifacts/sota_20261121/detector'
$calendars = @{
    '226' = "$tokensRoot/track_followup_dev20/tokens.json"
    '264' = "$tokensRoot/track_followup_dev20_temporal/tokens.json"
}
foreach ($panel in '226','264') {
    $out = Join-Path $runRoot $panel
    $calendar = $calendars[$panel]
    .venv/Scripts/python -m operational.integrated_carry_concordance.development_score --predictions "$out/blind/PREDICTIONS.jsonl" --seal "$out/blind/SEAL.json" --manifest "$out/MANIFEST.json" --tokens $calendar --garl-root E:/GarlTTC_dataset --output "$out/DEVELOPMENT_RESULTS.json"
    if ($LASTEXITCODE) { throw "Falló la verificación o la puntuación del panel $panel" }
}
```

La unidad de remuestreo es el recorrido. Los pliegues evitan que la cabeza asignada a un recorrido lo use para su ajuste dentro de la campaña reducida. El desarrollo previo del proyecto y la reutilización de los veinte recorridos limitan la generalización de los resultados. La prueba DSEC tiene una sola secuencia y carece de referencias TTC en esta evaluación. La latencia end-to-end de la versión integrada queda sin verificar. [Protocolo de evaluación](PROTOCOL.md) · [Intentos de medición de latencia](RGB_BATCHED_TIMING_STATUS.md)

## Resultado de la concordancia sobre pistas del detector

El sistema integrado emitió TTC para **191/226** y **215/264** observaciones. En las mismas pistas, el control RGB y la concordancia obtuvieron respectivamente 238,90 y 233,06 MiD en el primer clip, y 262,87 y 261,79 en el segundo. El MAE pasó de 11,160 a 11,103 s y de 9,066 a 9,055 s. El método geométrico previo cubría 183 y 208 observaciones con MAE de 4,254 y 4,722 s en sus respectivos soportes. La diferencia de soporte impide comparar esos MAE como si correspondieran a las mismas observaciones. La puntuación oficial sigue en **23,47238**. El p95 del sistema integrado queda pendiente de medición fiable. [Panel 226](DEVELOPMENT_RESULTS_226.json) · [Panel 264](DEVELOPMENT_RESULTS_264.json) · [Índice de fusiones históricas](../../decisions/MERGE_BRANCHES_20261129.md)
