# Experiment status

The release covers the ordered and exception solvers, mixture certificates, financial and channel benchmarks, HotpotQA scoring and table reconstruction. It follows the five-seed protocols and uses fixed test origins.

## Verification

The five protocol tests, neural likelihood and gradient checks, ordered solver checks, certificate checks and finite boundary tests passed locally. The financial data audit passed with the original benchmark files. Using the archived experiment records, all 96 cells of Tables 2 and 3 matched the manuscript.

## Remaining verification

The full training pipeline and upstream download have not been rerun in a clean public checkout. To validate a new environment, follow README.md, retain the input hashes and compare the regenerated tables and timing measurements.
