CIRCUIT-USAGE TEST — space01_quantum_hardware   (seed 0: direction only)

Question: does the trained quantum predictor actually use its quantum circuit?

                                    10-step error  circuit = average    change  verdict
  Classical Chain-Mamba (reference)         0.1563                  —         —
  Quantum                                  0.1608             0.1660    +3.25%  USED A LITTLE
  Quantum, practising with noise           0.1555             0.1615    +3.82%  USED A LITTLE
  (chained-prediction error after 10 steps, normalised units; smaller is better)

What this means:
  • Below +0.5%: the circuit hardly matters, so its hardware defects cannot matter
    either -> a 'defects do not hurt' result would be a null result, not robustness.
  • Above +5.0%: the circuit carries real information -> if defects still do not hurt
    control, that is genuine robustness.
