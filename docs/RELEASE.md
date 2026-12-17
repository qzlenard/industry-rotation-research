# Reproducibility and publication scope

[Home](../README.md) · [Input contract](DATA.md) · [Implementation map](CODE_MAP.md)

## Included

This is an independent source release with a new history. It packages selected numerical code, a synthetic study, a local panel adapter, a frozen protocol, an example regression reference, tests and documentation. The demonstration does not use any original observations or identifiers. The reference JSON contains synthetic output only.

The public experiment begins with generated daily inputs. It exercises the typed GP search, no-lookahead monthly fit, five-industry construction, matched risk and Beta controls, transaction costs and paired comparisons. The panel command starts with already formed input banks.

## Validation scope

Selected numerical kernels were compared locally with previously saved scores. On the first pool of each of C, D, E, G and R, direct and style-mediated scores and the fitted style paths matched. The first draws of J1–J4 and J8 also matched. These limited checks concern numeric implementation. The private comparison data, historical parameter dumps and complete Monte Carlo experiment are outside this release.

The demonstration uses one bank and one placebo draw. Its manifest identifies the numerical environment, protocol, array fingerprint, source digest and file hashes. An identical digest does not establish causal identification or valid source timestamps. The repository's Python tests cover selected kernel behavior and input boundaries. The verify command additionally checks generated files, including effective degrees of freedom, graded exposure constraints, turnover costs and monthly-to-annual arithmetic.

## Before contributing

- Keep licensed inputs, generated panels, run directories, notebooks with output, account settings, signed URLs and local credentials outside the public tree. Use synthetic fixtures for tests.
- Use a clean environment for this package. A different installed project with the same import namespace can accidentally mask a dependency.
- Run `python scripts/check_release.py` to check the staged Git snapshot. Run `python scripts/check_release.py --history` to check reachable commits. Both require a Git checkout. They do not transmit file contents.
- Inspect the diff and the Git author and committer metadata before pushing. Use a privacy-preserving Git identity if appropriate. The automated tests and rules cover common patterns, not every possible personal identifier or licensing restriction.
- A changed data contract, training window, algorithm or portfolio definition requires a new protocol review. Do not update the reference just to make a test pass.
- The dependency hashes cover binary wheels on the documented platforms. The optional CI workflow uses the synthetic study only. A local execution does not establish that hosted CI has run.

No redistribution license is granted by this release. The owner can add a license after reviewing rights to the code and any future material. Do not add vendor data to a public fork.
