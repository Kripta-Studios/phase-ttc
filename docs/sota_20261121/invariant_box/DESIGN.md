# Diseño congelado · señales de caja invariantes a escala

Este experimento exploratorio usa sólo dev32. Contrasta el boost limpio publicado, un boost
con exposición mixta limpia/jitter y el mismo boost mixto con nueve señales causales de
trayectoria del centro y aspecto. Centro y aspecto no cambian bajo una escala isotrópica sin
recorte; como el recorte contra la imagen rompe esa propiedad, el runner reconstruye las
cajas perturbadas y calcula las señales observadas en cada condición.

La definición completa, receta, semillas, folds, pesos, contrastes y gates quedó congelada en
`PROTOCOL.json` antes de ajustar modelos o calcular métricas. Las ocho secuencias reservadas
no se materializan. El resultado no es holdout.
