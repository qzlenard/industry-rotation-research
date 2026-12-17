# Code map

[Home](../README.md) · [Study design](../experiments/style_noise_controls/README.md) · [Data](DATA.md)

The package has one public command, `rotation`. Run orchestration is separate from the reusable numerical implementations. Every path below is relative to [the package](../src/general_quant/).

| Component | Role |
| --- | --- |
| [cli/rotation.py](../src/general_quant/cli/rotation.py) | Arguments, process limits and command dispatch |
| [pipelines/rotation.py](../src/general_quant/pipelines/rotation.py) | Fresh output directory, code and data hashes, completion and failure status |
| [data/rotation_demo.py](../src/general_quant/data/rotation_demo.py) | Synthetic OHLCV, label-free discovery and fixed candidate banks |
| [data/rotation_panel.py](../src/general_quant/data/rotation_panel.py) | Input, label clocks and cross-sectional constraints |
| [factors/genetic_mining/paired_proposals.py](../src/general_quant/factors/genetic_mining/paired_proposals.py) | Shared initial population, typed offspring and matched random search |
| [models/style_information.py](../src/general_quant/models/style_information.py) | Matched direct and style-mediated fits |
| [models/style_noise_controls.py](../src/general_quant/models/style_noise_controls.py) | Gaussian, random rank and persistence controls, Newton solver |
| [pipelines/rotation_fit.py](../src/general_quant/pipelines/rotation_fit.py) | Frozen training slice, scoring and exposure-matching jobs |
| [risk/style_budget.py](../src/general_quant/risk/style_budget.py) | Covariance using completed holdings only |
| [portfolio/style_noise_controls.py](../src/general_quant/portfolio/style_noise_controls.py) | Five-industry search and active Beta constraint |
| [attribution/rotation_accounts.py](../src/general_quant/attribution/rotation_accounts.py) | Holdings, account tables and matched contrasts |
| [pipelines/rotation_verify.py](../src/general_quant/pipelines/rotation_verify.py) | File integrity, model checks and independent account arithmetic |

## Other reusable kernels

The additional study code is provided for reading, testing and new research. Its original private orchestrators are deliberately absent. The CLI only runs the protocol documented above.

| Topic | Starting points in the package |
| --- | --- |
| Loss and delay comparisons | models/style_losses.py, models/style_family_losses.py, models/style_delay.py |
| Beta bases, hidden weights and orthogonalization | models/style_beta_axes.py, models/style_beta_coupling.py, models/style_full_orthogonal.py |
| Admission, width and GP bank composition | models/style_admission_roster.py, models/style_gp_scale.py, models/style_gp_sources.py |
| Window and policy design | models/style_window_w0_w7.py, models/style_mh_combination.py |
| Account and signal diagnostics | attribution/style_noise_audit.py, attribution/style_beta_matching.py, backtest/style_sleeves.py |

The public service layer contains only the exception needed by the covariance estimator. Commercial risk model code, provider clients, private data loaders and historical run resolvers are outside the package.
