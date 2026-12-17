# Industry Rotation Research

**Can a model pick five of the next month's winning industries?** Each month the model ranks 30 Chinese equity industries, selects five and builds a portfolio of stocks within them. Across 76 decisions, **104 of 380 picks** finished in the next period's top five.

[中文回测说明](docs/HISTORICAL.md) · [研究谱系图册 · 14 页 PDF](docs/figures/research-atlas.pdf) · [Mermaid 详图](docs/figures/research-tree.png) · [Run the synthetic experiment](#run-the-synthetic-experiment)

## How did the portfolio perform?

The stock portfolio compounded at **31.86%** a year after fees. Holding the same five industries at equal weights returned **25.47%** a year. The equally weighted 30-industry benchmark returned **8.23%**.

> **Historical simulation with hindsight selection.** We selected the highest net stock return among 12 portfolios with the same 76 holding periods and 10 basis points per side. Some stock-selection parameters had already been evaluated on 2022–2023 data. Both choices limit what these results can tell us about future returns. The [public demo](#run-the-synthetic-experiment) uses synthetic inputs and cannot reproduce the historical curves.

![Growth of one yuan and drawdowns at holding-period ends for stocks, their five parent industries and all 30 industries](docs/figures/performance.png)

| After costs | Stocks | Five industries | All 30 |
| :--- | ---: | ---: | ---: |
| Total return | +476.29% | +320.79% | +65.01% |
| Annualized return | 31.86% | 25.47% | 8.23% |
| Annualized volatility | 25.88% | 22.05% | 21.47% |
| Sharpe ratio | **1.20** | 1.14 | 0.47 |
| Max drawdown at period ends | −20.55% | −13.86% | −30.64% |
| Positive periods | 59.21% | 60.53% | 52.63% |

Decisions ran from January 2020 through April 2026. The portfolio ran from 3 February 2020 to 1 June 2026. Sharpe uses the arithmetic mean and sample standard deviation of monthly net returns, annualized with a zero risk-free rate. Daily closing values show a deeper stock drawdown of **−22.08%**.

**How much did stock selection add?** Stocks beat their five parent industries in 38 of 76 periods. The average monthly gap was +49.25 basis points. Excluding decisions made in 2025 reduces it to +7.76 basis points. This comparison includes the effects of execution and cash.

**Risk coverage.** The stock replay lacked complete risk data for 16 of 2,395 non-cash positions counted by month, industry and stock. It did not pass the full holdings coverage check.

## How often did the model pick winners?

The model forecasts ten style returns and uses each industry's exposures to rank it. Across 24 samples of formulas and three ranking objectives, each of 72 rankings nominated five industries. The final portfolio took the five with the most votes, breaking ties by average rank. We evaluated those picks against the next holding period's actual top five.

| Industry selection | Result |
| :--- | ---: |
| Top-five precision | **27.37%** (104 of 380 slots) |
| Expected precision from uniform random picks | 16.67% (5 of 30) |
| Correct picks per month | 1.37 of 5 |
| Months with at least one correct pick | 55 of 76 (72.37%) |

![Monthly correlation of votes with industry returns, cumulative Pearson and rank correlations, and trailing 12-month top-five precision](docs/figures/selection.png)

| Across all 30 industries | Pearson IC | Rank IC |
| :--- | ---: | ---: |
| Monthly mean | **0.1301** | **0.1337** |
| Monthly ICIR | 0.4531 | 0.3830 |
| Cumulative IC | 9.8857 | 10.1611 |
| Months with positive IC | 48 of 76 | 50 of 76 |

The information coefficient (IC) measures how vote counts relate to subsequent industry returns. Rank IC compares the complete tie-broken ordering with realized ranks. Monthly ICIR divides the mean by the sample standard deviation. Cumulative IC sums the monthly correlations. These measures evaluate the industry decision before stock selection.

[回测口径、命中分布与风险覆盖缺口](docs/HISTORICAL.md) · [研究设计与结论](docs/RESEARCH.md)

## Research map

The project started with industry signals and moved to forecasting style returns. The last experiments asked whether evolving formulas added information beyond random expressions, and how much of the apparent gain survived matching market beta. The historical advantage narrowed after matching. The tests did not establish a reliable gain from genetic search.

**研究谱系**　[分章图册 · 目录可跳转](docs/figures/research-atlas.pdf) · [172 节点长图](docs/figures/research-tree.png) · [Mermaid 源码](docs/figures/research-tree.mmd) · [章节导读](docs/RESEARCH.md#研究谱系怎么读)

<details>
<summary>展开 17 阶段速览 · Open the overview</summary>

![从行业轮动、遗传搜索到风险因子择时、股票回放和噪声检验的研究路线](docs/figures/lineage.png)

[Overview Mermaid source](docs/figures/lineage.mmd)

</details>

## Run the synthetic experiment

The offline example compares evolved and random expressions under the same search budget. It fits direct industry rankings and style forecasts at matched effective degrees of freedom, then tests what changes when the portfolios share an active risk budget and comparable market beta. It covers 30 simulated industries and 64 evaluation months.

[方法与会计口径](docs/METHODS.md) · [自有数据接口](docs/DATA.md) · [实验对照表](experiments/style_noise_controls/README.md) · [代码索引](docs/CODE_MAP.md) · [发布范围与验证](docs/RELEASE.md)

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

### Reading the demo output

| File under the output directory | What it answers |
| --- | --- |
| `contrasts.csv` | Do evolved expressions beat random search before and after matching beta? Filter `pair` to `J7-R`, then compare `free` and `midpoint` within account and loss. |
| `summary.csv` | How much does each path earn after costs? Check `annual`, `dd`, `rank_ic`, `excess_bp` and `te`. Each row is a separate account path. |
| `monthly.csv` | Which five slots were held, how many finished in the top five (`hits`), and what did turnover cost? Divide `hits` by five for precision. Join on `account` and `path`. |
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

### Reproduction limits

This is a focused research release. The executable example covers one signal bank per source, one draw per placebo and 64 test months. The original study used many pools and seeds. The smaller example preserves the core numerical algorithms and the ordering of information. It does not repeat the full historical sampling or inference. No default run retrieves data over the network, and no API key is needed.

Read [the release notes](docs/RELEASE.md) before contributing inputs or sharing output. No public redistribution license has been selected.
