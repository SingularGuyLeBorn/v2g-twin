# Highlights (for Energy submission)

- A PINN SOH observer is integrated into a V2G closed loop and reaches
  1.042% MAPE on six held-out XJTU cells.
- A backward-reachable health envelope replaces the constant-efficiency box;
  MPC earns 54 yuan/day more and loses 0.09 fewer SOH points over 30 days.
- Replacing the binned damage price by one linear price removes most of the
  envelope gain, isolating the mechanism.
- A 60-episode SAC agent improves on the rule but does not reliably exploit
  the health state; model-based MPC does.
- A 4 s AGC replay gives 0.38 normalized RMS error, so the 15-minute reserve
  declaration is not presented as frequency regulation.
