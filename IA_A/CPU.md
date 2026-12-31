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
