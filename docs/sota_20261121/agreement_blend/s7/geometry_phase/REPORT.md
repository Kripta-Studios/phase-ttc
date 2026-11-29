# Corrector geométrico de fase · dev32 anidado

La única receta congelada **NO PASA**. El blend fijo del estimador geométrico OOF con S7 da
Δ Overall MiD **−0,197**, IC95 **[−0,626, +0,241]**, y empeora MAE en **+0,1053 s**,
IC95 **[+0,0487, +0,1605]**. No produce fallos, pero no satisface ni el gate primario
`MiD upper < −0,5` y MAE no inferior, ni el gate histórico `MiD upper < −3`.

La comparación usa exactamente las mismas 69.448 filas. Para cada fold se ajustó un único
`HistGradientBoostingRegressor(loss="absolute_error")` con las diez medidas geométricas
causales de los otros cuatro folds y se predijo sólo el quinto. Hubo cobertura exactamente una
vez; no se usaron secuencias reservadas, RGB, eventos ni identidad de secuencia como feature.

No se probaron otras profundidades, iteraciones, pérdidas o pesos. No se prepara paquete ni se
abre Test12. El resultado es un proxy dev32 anidado, no una cifra de benchmark.

