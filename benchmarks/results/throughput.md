# Self-play throughput

2048 rounds of greedy self-play with `ppo_r7_000` (v2_big), second of two runs timed. Host: Intel64 Family 6 Model 197 Stepping 2, GenuineIntel, 16 torch threads, torch 2.13.0+xpu.

| environment | device | seconds | rounds/s |
|---|---|---:|---:|
| Python engine, batched nets | cpu | 44.1 | 46 |
| torch tensor env | cpu | 43.3 | 47 |
| torch tensor env | xpu | 20.4 | 100 |
| JAX env | cpu | 115.9 | 18 |
