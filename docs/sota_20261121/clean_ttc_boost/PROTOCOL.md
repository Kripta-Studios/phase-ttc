# Protocolo congelado · boosting causal de cajas

Estado: **congelado antes de calcular predicciones o métricas nuevas** el 29-11-2026.

La alternativa es HistGradientBoosting con pérdida L1 sobre la fase oficial, equivalente a una
mediana condicional del log-ratio de escala. Usa exclusivamente las diez variables causales
`geometry_g` derivadas de cajas suministradas. La salida se transforma de nuevo a TTC firmado.

El control es `GEO_LEARNED` reentrenado desde cero con las mismas filas y pesos. Ambos usan los
cinco bloques por secuencia ya fijados, filtrados a los 32 IDs de desarrollo. En cada fold los
pesos oficiales 0,5/0,3/0,1/0,1 se derivan sólo de las etiquetas del train del fold. No se abre
ninguna de las ocho secuencias selladas.

La condición primaria es limpia. La secundaria aplica jitter independiente lognormal de escala
5 % con semilla 20261129 a los historiales causales y recompone las variables geométricas; no se
reentrena. Se informa MiD oficial por banda y Overall, invalids, fallos y diferencia pareada
candidato menos control con 10.000 remuestreos de secuencias completas, semilla 20261129.

No se prueban hiperparámetros alternativos. El resultado se conserva aunque sea negativo. Esta
comparación es caja-con-caja y no demuestra mejora sobre el ganador RGB.
