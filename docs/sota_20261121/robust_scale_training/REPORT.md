# Entrenamiento con perturbaciones de escala

El entrenamiento con ruido de escala del 5 % consiguió el objetivo de robustez sintética y sobrepasó la pérdida máxima admisible con cajas limpias. En limpio, el Overall MiD pasó de 45,65 a 50,12. El intervalo del contraste pareado fue de +3,31 a +5,65 y el margen era +3. Bajo ruido pasó de 138,23 a 106,51, con intervalo de −34,30 a −29,03. Los dos intervalos de cobertura también cruzaron el umbral inferior exigido. **Se conserva el control como configuración predeterminada.**

Los resultados combinan tres semillas y cinco pliegues por secuencia, sobre 69.448 consultas de 32 secuencias de desarrollo. Cuando hay predicciones inválidas, el contraste pareado usa el soporte común y el puntuador calcula las medias de cada brazo en su propio soporte válido. De ahí la pequeña diferencia entre restar los valores publicados y el contraste pareado.

**Alcance del acceso a datos.** El programa leyó contenedores Parquet completos para calcular sus SHA-256. Aplicó el filtro de desarrollo en las lecturas de columnas antes de materializar ejemplos o etiquetas para ajuste y evaluación. La verificación de integridad del archivo y la utilización de una observación en el modelo son operaciones distintas.

El directorio de trabajo completo de esta máquina es `E:/PHASE_TTC_ROBUST_SCALE_TRAINING`; contiene 30 estados de PyTorch, la caché, las predicciones por fila y el recibo de integridad. El archivo de predicciones tiene SHA-256 `ad76c25bc18df0d9be7a6f07bedf405dfc0f0b293a1c87457ec1badf659f9cb6`.

[Receta y márgenes congelados](PROTOCOL.md) · [Resultados, pliegues y hashes de los estados](RESULTS.json) · [Seguimiento con detecciones reales](../quality_routing/REPORT.md)
