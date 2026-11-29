# Arrastre, RGB causal y concordancia TTC

## Datos y relojes

En la unidad E: se contrastó el tamaño de los archivos con el inventario público guardado en el repositorio. Coincidieron los 40 HDF5 y 136 TAR RGB de entrenamiento y los 12 HDF5 y 45 TAR RGB de test. La comprobación de test se limitó a nombres y tamaños. Los experimentos de esta campaña en eAP usaron los dos clips de desarrollo de veinte recorridos ya expuestos.

El instante de consulta de GarlTTC y el final del paquete de eventos están expresados en relojes distintos. El calendario congelado vincula ambas marcas por adquisición. El fotograma RGB que comienza en ese instante sigue en exposición. Al usar únicamente exposiciones terminadas, la edad mediana del RGB es de **98,79 ms** en el primer clip y **98,05 ms** en el segundo. El p95 es **99,00 ms** en ambos. El cálculo supone que el fotograma se puede leer inmediatamente al acabar la exposición. [Medición sin etiquetas](FRAME_AGE.json)

## Propuestas

De los 35 objetos sin localizar en el primer clip, 20 tenían una propuesta con IoU entre 0,3 y 0,5, y para 15 el mejor IoU era inferior a 0,3. La unión retrospectiva del arrastre con todas las propuestas del detector RGB histórico alcanzó 200/226 localizaciones con presupuesto ampliado. Esos fotogramas terminaban de exponerse después del corte. [Desglose y límites](../parallel_followup/CARRY_GAPS.md)

Reservar ocho de las 32 plazas para regiones de alta actividad de eventos produjo 190 localizaciones frente a 191 con arrastre en el primer clip, y 210 frente a 215 en el segundo. La mezcla recuperó seis objetos y desplazó siete en el primero. En el segundo desplazó cinco sin recuperar ninguno. [Predicciones selladas y resultados](../event_proposal_saliency/REPORT.md)

El refinador de coordenadas aprendido con datos del piloto alcanzó **194/226** y **219/264** con las mismas 32 cajas. Tras reiniciar el tracker al principio de cada clip, la cobertura TTC cambió de 161 a 167 y de 186 a 184. En los objetos con TTC válido en ambos brazos, los intervalos de la diferencia de MAE incluyen cero. [Ajuste de cajas y repetición del tracker](../learned_box_refiner/REPORT.md)

La combinación de hasta ocho detecciones RGB de SSDLite y 24 cajas del arrastre alcanzó **195/226** y **235/264**. La regla se aplicó a fotogramas cuya exposición ya había terminado. Se compararon cajas en la convención de píxeles del conjunto publicado, con alineamiento espacial aproximado. [Resultados de SSDLite](../event_proposal_ssdlite/REPORT.md)

## Transporte a otro sensor

En la secuencia suiza `thun_00_a` de DSEC-Detection, el detector de eventos entrenado en eAP localizó **43 de 610 cajas** a IoU ≥ 0,5 en 160 instantes. Los pesos permanecieron congelados. Tras conocer ese primer resultado, se aplicaron los dos brazos ya existentes al mismo calendario. El detector dual localizó **71/610** y el arrastre **67/610**. La ventaja de cobertura observada en eAP no se reprodujo en este recorrido. DSEC aporta anotaciones de detección y seguimiento para esta prueba, por lo que aquí sólo se evaluó localización. [Experimento, fuentes y metodología](../external_dsec_localization/REPORT.md)
