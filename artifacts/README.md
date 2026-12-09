# Shiremoot Finance — artifacts/

Reproducible per-regime champion-vs-challenger results from
`empirical_runner.EmpiricalRunner.run()`.

## Expected files (gitignored, local-only)

| File | Produced by |
|---|---|
| `empirical_results_synthetic.json` | CI pipeline on synthetic benchmark |
| `empirical_results_busn9860.json`  | Local real-data run on Taiwanese Kaggle BUSN9860 |
| `empirical_results_polish.json`    | Robustness secondary on Polish Companies Bankruptcy (UCI) |

## .gitignore

Add to repo `.gitignore` (append to existing Slice 9 entries):

```
# Slice 10 — empirical run artifacts stay local
artifacts/*.json
```

## How runs are produced

```python
from shiremoot_finance.data_loader_polish_patch import load_dataset_by_name
from shiremoot_finance.regime_splitter import RegimeSplitter, RegimeSplitMode
from shiremoot_finance.empirical_runner import EmpiricalRunner, write_run_result
from pathlib import Path

X, y, meta = load_dataset_by_name("busn9860")    # or "polish" or "synthetic"
splitter = RegimeSplitter(RegimeSplitMode.BY_TIME_INDEX)
runner = EmpiricalRunner(
    champion_factory=lambda: <your champion>,
    challenger_factory=lambda: <your challenger>,
    splitter=splitter,
)
import numpy as np
result = runner.run(X, y, meta, time_index=np.arange(len(y)))
write_run_result(result, Path("artifacts/empirical_results_busn9860.json"))
```
