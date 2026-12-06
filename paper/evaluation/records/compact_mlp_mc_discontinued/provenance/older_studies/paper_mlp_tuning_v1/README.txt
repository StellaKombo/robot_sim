MLP CONTROLLER TUNING

All eight candidate profiles and seeds are declared in manifest.json. Frozen checkpoint and native32 predictor. All trials use the existing asynchronous simulator, costs/iCEM implementation and timing boundaries. Stage1 screens search settings and cost weights on three new cases. Stage2 validates one selected profile against the inherited settings on eight new held-out cases. This study is separate from the paper Monte Carlo benchmark. See progress.json, results.csv, summary.json and selection.json.

ACCURACY AMENDMENT: four higher-budget profiles added after 16 tuning trials at the user's request. Runtime above 20ms is allowed; retain and report deadline misses. Choose by tracking performance, then validate on new cases. Use tune_mlp_accuracy.py to resume.
