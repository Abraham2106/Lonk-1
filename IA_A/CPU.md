# IA_A · Inferencia experimental en CPU
Lonk 1 (c) juniorguardia83-cloud. Modo optativo y desactivado por defecto; se conservan IA_B, pesos y tokenizadores.
Fusión SIMD W8AFP32 para GEMV, decoder incremental con KV cache y reutilización de proyecciones cruzadas.
Desde `IA_A/`: `cc -O3 -fopenmp-simd -fPIC -shared w8.c cpu.c -lm -o _lonk_w8.so`.
Activa con `IA_A_RAM=bajo IA_A_W8=1 IA_A_CPU=fused`; sin biblioteca o variables, se usa el fallback correspondiente.
Reproduce en Linux con `CPU=1 sh reproduce_cpu.sh` (ajusta el núcleo); el script genera los resultados en un directorio temporal.
CPU x86-64, 1 hilo, 12 repeticiones intercaladas, 8 tokens: NumPy 1207,90 ms / 7,48 tok/s; W8 724,73 ms / 11,00 tok/s; fusión+KV 329,16 ms / 36,81 tok/s.
Speedup p50 3,67× (IC 95 %: 3,20–4,20); hasta EOS 3,21×; TTFT +14,27 ms vs. W8 anterior.
Calidad exploratoria: fusión+KV 16/16 respuestas, error máx. de logits 9,54e-6; W8A8 (17,2× GEMV) rechazado por 13/16 respuestas.
Siete pruebas pasaron; corpus de 35 tokens objetivo; ARM64 compilado pero no ejecutado, sin garantía de calidad general ni speedup móvil.

## Decoder nativo opcional · experimento de 100 tokens/s

El modo `IA_A_CPU=native` requiere el nuevo decode.c. El resto del runtime sigue siendo optativo. Mantiene el encoder, las proyecciones cruzadas, RMSNorm final y el sampler. Mueve cada capa completa del decoder a C, con historial K/V contiguo por posición, GQA sin duplicar cabezas, RoPE en la posición absoluta y temporales en la pila. Usa cuatro acumuladores SIMD en AVX-512 y escala el producto FP32 una vez por canal. No cuantiza activaciones. La escala se aplica en otro orden y puede cambiar el redondeo. El camino genérico usa SIMD del compilador. Si faltan símbolos, la forma no coincide con IA_A 11.2 o se piden más de 64 posiciones, se conserva el decoder anterior.

Desde IA_A en Linux con GCC 14.2, Python 3.12.14, NumPy 2.3.5, OpenBLAS 0.3.30 y un hilo. Para Termux usar un núcleo permitido y compilar localmente. No se incluyen binarios.

```sh
cc -O3 -fopenmp-simd -fPIC -shared -Wall -Werror w8.c cpu.c decode.c -lm -o _lonk_w8.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 IA_A_RAM=bajo IA_A_W8=1 PYTHONHASHSEED=0
unset IA_A_CPU
taskset -c 1 python -m unittest -v test_cpu test_w8 test_native
taskset -c 1 python quality_cpu.py --native > /tmp/quality-native.jsonl
IA_A_CPU=native taskset -c 1 python check_decode.py
IA_A_CPU=native taskset -c 1 python bench_native.py > /tmp/native.jsonl
QUALITY_FILE=/tmp/quality-native.jsonl python summarize_native.py /tmp/native.jsonl
```

Para activar la ruta en la interfaz, exportar también IA_A_CPU=native antes de iniciarla. Para volver al decoder anterior usar IA_A_CPU=fused. El resumen lee la calidad guardada en results/quality-native.jsonl. Para validar una ejecución propia indicar la ruta de calidad con QUALITY_FILE.

### Medición en Xeon Platinum 8573C virtualizado x86-64

Se comparan dos rutas en el mismo proceso, pesos y prompt «mi amigo quiere aprender a tocar el piano», semilla 42, 11 tokens de entrada, temperatura 0,85, top-k 10. Dos calentamientos y 12 pares alternados hasta EOS sin acortar la generación. Las 16 selecciones visibles y EOS fueron idénticas. Se cronometra un candidato neuronal después de cargar el modelo. No incluye interfaz, enrutamiento, recuperación ni reranking de cuatro candidatos. El texto generado sobre la superficie de la Tierra no responde bien al prompt en ninguno de los modos.

| Modo | Decode tok/s | Total tok/s | TTFT p50 ms | TPOT p50 ms | Total p50/p95 ms |
|---|---:|---:|---:|---:|---:|
| Fused previo | 56,78 | 44,15 | 76,46 | 17,56 | 362,91 / 385,93 |
| Native | 182,49 | 104,83 | 65,90 | 5,48 | 151,24 / 164,05 |

Decode divide 15 intervalos por el tiempo de selección entre el primero y el último token visible, agregados sobre las 12 peticiones. IC 95 % bootstrap por petición de 174,47–190,96 tok/s para native. Total incluye corrección, tokenización, encoder, preparación de caché, decoder, sampling, EOS y conversión a texto. Divide 192 tokens visibles por el tiempo total de 12 peticiones. Nueve de doce alcanzaron 100 tok/s incluyendo prefill. Es una media de este workload. El resultado no establece un mínimo. Pico RSS compartido de 556,6 MiB.

results/native.jsonl contiene el primer ensayo (179,76 decode y 105,01 total). results/native-final.jsonl corresponde a la repetición tras corregir el import del fallback y la inicialización. Para reproducir el resumen de ambos usar `python summarize_native.py results/native.jsonl results/native-final.jsonl`. El benchmark exige que se active el decoder solicitado. La VM no proporciona control térmico. Solo se verificó compilación cruzada de decode.c para ARM64.

Frente a NumPy se mantuvieron 16/16 textos con greedy y sampling, máximo error de logits 2,73e-5 y PPL 27326,459 frente a 27326,467 en 35 tokens objetivo. Es una evaluación pequeña. La prueba de secuencia también comparó los 64 pasos sobre una entrada de 32 tokens con el decoder fused. Nueve pruebas pasaron y la selección entre cuatro candidatos coincidió al compartir o regenerar el encoder. Persisten dos avisos de ficheros JSON sin cerrar en el cargador original.
