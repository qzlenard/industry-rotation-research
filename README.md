# Industry Rotation Research

**Can genetic programming improve a five-industry portfolio through style timing?**

This repository turns that question into a controlled experiment. It compares evolved and random expressions at equal evaluation budgets, fits direct and style-mediated rankers at matched effective degrees of freedom, and reselects five industries under matched ex-ante risk and market beta.

The default experiment runs offline on a generated panel of **30 synthetic industries**. It contains no historical price observations, private factor bank, broker interface or provider account. Its results check the implementation. They cannot establish a trading advantage in real markets.

**中文导读**　[研究路线和原研究判断](docs/RESEARCH.md) · [方法与会计口径](docs/METHODS.md) · [自有数据接口](docs/DATA.md) · [实验矩阵](experiments/style_noise_controls/README.md) · [代码索引](docs/CODE_MAP.md) · [发布范围与验证](docs/RELEASE.md)

## Reproduce the example

Start in the extracted repository. Use a fresh 64-bit **CPython 3.12** environment. The lock covers Windows x86-64 and recent glibc Linux x86-64. Only installation requires package access. Do not install any other package providing the `general_quant` namespace in this environment.

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
& $python -m pip install --no-build-isolation --no-deps .
& $python -m pip check
& $python -I -m pytest -q
& $python -I -m general_quant.cli.rotation demo --workers 4 --output outputs/demo
& $python -I -m general_quant.cli.rotation verify outputs/demo --expected experiments/style_noise_controls/expected.json
~~~

**Linux**

~~~bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
python -m pip install --no-build-isolation --no-deps .
python -m pip check
python -I -m pytest -q
rotation demo --workers 4 --output outputs/demo
rotation verify outputs/demo --expected experiments/style_noise_controls/expected.json
~~~

Each execution needs a **new output directory**. Use another name for the second run. The CLI accepts 1–24 worker processes and limits BLAS to one thread per worker. For smaller machines use one or two workers. Python assertions must be enabled.

## What to open first

| File under the output directory | What it answers |
| --- | --- |
| `contrasts.csv` | Does G beat R before and after matching beta? Filter `pair` to `J7-R`, then compare `free` and `midpoint` within account and loss. |
| `summary.csv` | How much does each path earn after costs? Check `annual`, `dd`, `rank_ic`, `excess_bp` and `te`. Each row is a separate account path. |
| `monthly.csv` | Which five slots were held, how much was in the active sleeve, and what did turnover cost? Join on `account` and `path`. |
| `budget.csv` | When was each covariance input available? How much active risk was allocated? |
| `fit.csv` | How similar was the fitted model complexity? |
| `search.csv`, `formulas.csv` | Which typed expressions were evaluated and selected? Produced in demo mode. |
| `manifest.json` | Which parameters, input and code fingerprints, package versions and output hashes belong to this run? |

The demo also creates `synthetic_panel.npz`. Re-enter the pipeline at the precomputed signal-bank boundary without repeating the search.

~~~bash
rotation panel --input outputs/demo/synthetic_panel.npz --output outputs/replay --workers 1
rotation verify outputs/replay
~~~

The common five CSV files should agree in a fixed environment. The synthetic reference checks twelve annual returns with an absolute tolerance of one millionth. Cross-platform numerical variation can change a near tie at the fifth position. Examine holdings and solver diagnostics before changing any reference.

## Scope

This is a focused research release. The executable example covers one signal bank per source, one draw per placebo and 64 test months. The original study used many pools and seeds. The smaller example preserves the core numerical algorithms and the ordering of information. It does not repeat the full historical sampling or inference. No default run retrieves data over the network, and no API key is needed.

Read [the release notes](docs/RELEASE.md) before contributing inputs or sharing output. No public redistribution license has been selected.
