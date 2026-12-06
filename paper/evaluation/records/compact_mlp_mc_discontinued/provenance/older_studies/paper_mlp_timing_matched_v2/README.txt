MATCHED NATIVE32 MLP PREDICTOR REPLACEMENT

Historical KCF/SI code, cases, settings and measurements are preserved.
MLP uses KCF's native candidate batching and committed-prefix approach,
shared costs/iCEM, and the original full recursive MLP predictor.
Validation must pass before any measured trial. See validation.json.

USER STOP RULE: stop after a completed case if MLP's mean worker time
is lower than its historical matched KCF trial mean. Report STOP_REPORT.json.
A stopped diagnostic is not a completed Monte Carlo paper result.
Original independently tuned SI used two iterations; KCF and MLP use three.
