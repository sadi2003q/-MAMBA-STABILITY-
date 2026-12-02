RESULT — space01_quantum_hardware   (1 seed: direction only)

Question: When the quantum part of the spacecraft's predictor has realistic hardware defects, does the spacecraft lose accuracy or control, and do practising with noise plus a running correction bring it back to the level of the classical predictor on perfect hardware?

                                                                At rest  Lost  Tracking cost  vs reference
  True equations (knows the inertia)                                94%     1         4514.3         +7.3%
  Classical Chain-Mamba                                             78%     1         3371.4        -19.8%
  Classical Chain-Mamba + running correction                        94%     2         4205.4         +0.0%
  Quantum, no fix                                                   97%     0         2753.9        -34.5%
  Quantum, no fix, combined defects                                 84%     0         2742.3        -34.8%
  Quantum, practising with noise only                               97%     0         2710.9        -35.5%
  Quantum, practising with noise only, combined defects             81%     0         2693.2        -36.0%
  Quantum, running correction only                                 100%     0         2708.6        -35.6%
  Quantum, running correction only, combined defects               100%     0         2702.9        -35.7%
  Quantum, both fixes                                               97%     0         2687.3        -36.1%
  Quantum, both fixes, combined defects                            100%     0         2668.3        -36.6%
  (tracking cost: sum of squared pointing error in degrees over the run; smaller is better)

1. Is the problem real? (quantum, no fix, against itself on perfect hardware)
   gate_errors_moderate     cost    -0.1%  at rest   94%  lost  0  -> ok
   gate_errors_severe       cost    -0.7%  at rest   88%  lost  0  -> ok
   readout_bias_moderate    cost    -0.3%  at rest   97%  lost  0  -> ok
   readout_bias_severe      cost    -0.5%  at rest   97%  lost  0  -> ok
   drift_during_run         cost    -0.1%  at rest   97%  lost  0  -> ok
   sun_shadow_switching     cost    -0.6%  at rest   94%  lost  0  -> ok
   combined_realistic       cost    -0.4%  at rest   84%  lost  0  -> HURTS
   => Problem: REAL

2. Do both fixes work? (quantum with both fixes, against the reference on perfect hardware)
   perfect                  cost   -36.1%  at rest   97%  lost  0  -> PASS
   measurement_100_shots    cost   -36.1%  at rest  100%  lost  0  -> PASS
   measurement_10_shots     cost   -36.1%  at rest   84%  lost  0  -> FAIL
   gate_errors_moderate     cost   -36.3%  at rest  100%  lost  0  -> PASS
   gate_errors_severe       cost   -36.4%  at rest   97%  lost  0  -> PASS
   readout_bias_moderate    cost   -36.2%  at rest  100%  lost  0  -> PASS
   readout_bias_severe      cost   -36.4%  at rest  100%  lost  0  -> PASS
   drift_during_run         cost   -36.3%  at rest   97%  lost  0  -> PASS
   sun_shadow_switching    **** cost   -36.4%  at rest   94%  lost  0  -> PASS
   combined_realistic       cost   -36.6%  at rest  100%  lost  0  -> PASS
   => Fixes: PARTLY
   
3. Which fix matters? (tracking cost against the reference, %; lost-control count in brackets)
   condition                               no_fix      noise_aware_only      offset_free_only            both_fixes
   perfect                             -34.5% (0)            -35.5% (0)            -35.6% (0)            -36.1% (0)
   measurement_100_shots               -34.5% (0)            -35.4% (0)            -35.7% (0)            -36.1% (0)
   measurement_10_shots                -34.4% (0)            -35.4% (0)            -35.3% (0)            -36.1% (0)
   gate_errors_moderate                -34.6% (0)            -35.8% (0)            -35.6% (0)            -36.3% (0)
   gate_errors_severe                  -35.0% (0)            -36.0% (0)            -35.8% (0)            -36.4% (0)
   readout_bias_moderate               -34.7% (0)            -35.8% (0)            -35.7% (0)            -36.2% (0)
   readout_bias_severe                 -34.9% (0)            -35.7% (0)            -35.8% (0)            -36.4% (0)
   drift_during_run                    -34.6% (0)            -35.8% (0)            -35.7% (0)            -36.3% (0)
   sun_shadow_switching                -34.9% (0)            -35.7% (0)            -35.8% (0)            -36.4% (0)
   combined_realistic                  -34.8% (0)            -36.0% (0)            -35.7% (0)            -36.6% (0)

4. Is pure measurement noise negligible? (quantum, no fix, against itself on perfect hardware)
   measurement_100_shots    cost   -0.0%  lost 0  -> NEGLIGIBLE
   measurement_10_shots     cost   +0.2%  lost 0  -> NEGLIGIBLE

What this means:
  • Classical Chain-Mamba vs the true equations while the mass changes: -25.3% tracking cost -> clearly better (on this seed) (smaller is better).
  • Quantum vs classical predictor, both on perfect hardware, no fixes: -18.3% -> slightly better.
  • Severe readout bias, final pointing error (median): no fix 0.76 degrees, with the running correction 0.21 degrees.

Math predicted: quantum_no_fix: at rest in most starts on perfect hardware; offsets under readout bias, drift and sun/shadow switching; possible loss of control under severe gate errors. quantum_offset_free_only: offsets removed, but any loss of control remains. quantum_both_fixes: inside the margin in most conditions; severe gate errors are the most likely failure.
(Compare by hand: did the correction remove the offsets, and did it fail to stop any loss of control?)

Decision: problem REAL; fixes PARTLY. One seed only: direction, not proof.
****