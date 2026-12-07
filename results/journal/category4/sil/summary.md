# SIL campaign (flight runner + SimLink, wall clock, 4 runs in parallel)

Measured while the machine carried an unrelated load of ~15 busy processes on 12 cores (load average 15): solve times and deadline misses are pessimistic. The SIL depends on wall-clock time and is not bit-reproducible; repeat on an idle machine before quoting timings.

| level | docked / give-up / timeout | unsafe (alpha<1 or contact) | deadline misses | solve ms mean / max | t [s] (docked) | port error [cm] (docked) |
|---|---|---|---|---|---|---|
| deadline 70 ms, budget 56 ms | 9 / 0 / 1 | 0 | 1.1 % | 44.4 / 81.1 | 9.98 | 3.4 |
| deadline 70 ms, no budget | 1 / 9 / 0 | 0 | 34.9 % | 49.0 / 86.9 | 17.67 | 2.9 |
| deadline 50 ms, budget 40 ms | 9 / 0 / 1 | 0 | 1.2 % | 32.1 / 46.3 | 9.81 | 3.3 |
| deadline 30 ms, budget 24 ms | 3 / 2 / 5 | 0 | 16.8 % | 24.0 / 106.3 | 14.77 | 4.2 |
| deadline 30 ms, no budget | 0 / 4 / 6 | 0 | 78.1 % | 29.6 / 48.0 | nan | nan |
