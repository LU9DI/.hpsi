# Feature 035 — native batch=1 additive lookup (research)

Flags: `-O3 -march=native`; trials=15 (median); batch=1; synthetic codes/centers, kernel timing only, shared VM. D-15 G0 segue NÃO aprovado.

| Shape | Stages | NumPy lookup | Native C | Speedup | FP16 denso | INT | max err vs NumPy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 512x2048 | 2 | 3.822 ms | 0.515 ms | 7.43x | 7.194 ms | 4.231 ms | 7.15e-07 |
| 512x2048 | 4 | 7.492 ms | 1.076 ms | 6.96x | 6.975 ms | 3.700 ms | 1.25e-06 |
| 2048x512 | 4 | 2.783 ms | 0.522 ms | 5.33x | 6.736 ms | 3.785 ms | 5.36e-07 |
| 4096x4096 | 4 | 32.955 ms | 6.943 ms | 4.75x | 342.571 ms | 102.895 ms | 3.93e-06 |

Baselines FP16/INT são os kernels de produção como estão (FP16 converte o denso p/ fp32 a cada chamada; INT desquantiza em blocos) — comparação principal é Native vs NumPy lookup na mesma representação. Memória extra nativa além de entradas/saída: tabela K floats + 1 estágio de centros fp32 (independente de m*n; denso nunca materializado). OpenMP medido mais lento nesta VM e descartado. Sem claim de qualidade de modelo nem de inferência completa.
