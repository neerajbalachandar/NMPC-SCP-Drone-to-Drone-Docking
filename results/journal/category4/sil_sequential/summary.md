# SIL campaign (flight runner + SimLink, wall clock, 1 runs in parallel)

Measured while the machine carried an unrelated load of ~15 busy processes on 12 cores (load average 15): solve times and deadline misses are pessimistic. The SIL depends on wall-clock time and is not bit-reproducible; repeat on an idle machine before quoting timings.

| level | docked / give-up / timeout | unsafe (alpha<1 or contact) | deadline misses | solve ms mean / max | t [s] (docked) | port error [cm] (docked) |
|---|---|---|---|---|---|---|
| deadline 70 ms, budget 56 ms | 4 / 0 / 6 | 0 | 1.0 % | 44.6 / 81.1 | 12.22 | 3.9 |
| deadline 70 ms, no budget | 0 / 10 / 0 | 0 | 57.5 % | 64.1 / 126.1 | nan | nan |
