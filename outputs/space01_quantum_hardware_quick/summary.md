RESULT — space01_quantum_hardware   (1 seed: direction only)   QUICK MODE: code check only

Question: When the quantum part of the spacecraft's predictor has realistic hardware defects, does the spacecraft lose accuracy or control, and do practising with noise plus a running correction bring it back to the level of the classical predictor on perfect hardware?

                                                  At rest  Lost  Tracking cost  vs reference
  True equations (knows the inertia)                   0%     0         5180.3        -53.7%
  Classical Chain-Mamba                                0%     4        11641.8         +4.1%
  Classical Chain-Mamba + running correction           0%     4        11185.2         +0.0%
  Quantum, no fix                                      0%     4        11641.1         +4.1%
  Quantum, no fix, combined defects                    0%     4        11640.2         +4.1%
  Quantum, practising with noise only                  0%     4        11641.5         +4.1%
  Quantum, practising with noise only, combined defects       0%     4        11639.7         +4.1%
  Quantum, running correction only                     0%     4        11186.9         +0.0%
  Quantum, running correction only, combined defects       0%     4        11186.5         +0.0%
  Quantum, both fixes                                  0%     4        11187.2         +0.0%
  Quantum, both fixes, combined defects                0%     4        11185.9         +0.0%
  (tracking cost: sum of squared pointing error in degrees over the run; smaller is better)

1. Is the problem real? (quantum, no fix, against itself on perfect hardware)
   combined_realistic       cost    -0.0%  at rest    0%  lost  4  -> HURTS
   => Problem: REAL

2. Do both fixes work? (quantum with both fixes, against the reference on perfect hardware)
   perfect                  cost    +0.0%  at rest    0%  lost  4  -> FAIL
   combined_realistic       cost    +0.0%  at rest    0%  lost  4  -> FAIL
   => Fixes: PARTLY

3. Which fix matters? (tracking cost against the reference, %; lost-control count in brackets)
   condition                               no_fix      noise_aware_only      offset_free_only            both_fixes
   perfect                              +4.1% (4)             +4.1% (4)             +0.0% (4)             +0.0% (4)
   combined_realistic                   +4.1% (4)             +4.1% (4)             +0.0% (4)             +0.0% (4)

4. Is pure measurement noise negligible? (quantum, no fix, against itself on perfect hardware)

What this means:
  • Classical Chain-Mamba vs the true equations while the mass changes: +124.7% tracking cost -> clearly worse (on this seed) (smaller is better).
  • Quantum vs classical predictor, both on perfect hardware, no fixes: -0.0% -> about the same.

Math predicted: quantum_no_fix: at rest in most starts on perfect hardware; offsets under readout bias, drift and sun/shadow switching; possible loss of control under severe gate errors. quantum_offset_free_only: offsets removed, but any loss of control remains. quantum_both_fixes: inside the margin in most conditions; severe gate errors are the most likely failure.
(Compare by hand: did the correction remove the offsets, and did it fail to stop any loss of control?)

Decision: problem REAL; fixes PARTLY. One seed only: direction, not proof.
