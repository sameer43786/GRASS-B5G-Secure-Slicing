# GRASS | Generative Risk-Adaptive Secure Slicing

Research code for *GRASS: Generative Risk-Adaptive Secure Slicing with ML-Guided Resource Allocation under Collusion Attacks in B5G Networks*, Sameer Ali, Helena Rifà-Pous and Halim Yanikomeroglu. Manuscript under preparation.

GRASS preserves all eligible current requests. For each slice and resource, it limits how much demand enters the next forecast. The policy separates the current grant decision from the history retained for future forecasts. A conditional flow model generates possible request counts.

![Grant limits during laboratory attacks and genuine bursts](reference/Fig1.png)

## What the archive establishes

The default run checks 144,672 policy records across 13,152 distinct inputs, verifies 530 paired differences and intervals, redraws both figures and reproduces both tables. During seconds 12–19, GRASS reduced attack success by 2.90 percentage points in UCC and 2.83 in the laboratory relative to Flow95. Fixed5 served more legitimate demand and allowed fewer malicious grants than GRASS during attacks. During legitimate bursts GRASS served 430 more units than Fixed5 and 600 fewer than Fixed6.

The empirical pooled predictor achieved lower raw quantile loss than the learned model in all three laboratory scenarios. The policy comparison supports limiting request history. Forecast accuracy is a separate question.

## Run locally

Work in a writable checkout. Open a terminal in the folder containing reproduce.py. Use Python 3.12. The commands below use the same terminal for installation and reproduction. Internet access is needed for the initial package installation unless the dependencies are already cached.

### Windows PowerShell

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -u reproduce.py

### Linux or macOS

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -u reproduce.py

The default run checks SHA-256 hashes, allocation records, bootstrap contrasts, 432 first-pair limits from six selected replays and all 351 forecast episodes. It reports forecast progress every 30 seconds. The final message starts with PASS. For a faster audit, append --quick to the last command to read archived Table II statistics. Append --all-history for extra history checks over all 351 episodes. The full history option is separate from the forecast diagnostic. No GPU or optimization license is required. Running again replaces the generated outputs. Preserve the inputs folder and the source files unmodified for the checksum check.

## Reading the outputs

- table1.csv gives percentages. attack denotes UCC attack, base denotes locally scaled laboratory attack, burst denotes legitimate laboratory surge. ASR measures malicious requests granted. Slegit measures legitimate demand served. The primary interval is seconds 12 through 19 inclusive.
- table2.csv gives mean 95th-percentile pinball loss in request units. Smaller is better. forecast_by_episode.csv and forecast_summary.csv give the detailed forecast comparisons and the empirical fraction of observations at or below each raw estimate. These fractions do not constitute a formal coverage guarantee.
- Fig1 and Fig2 are generated in PDF, SVG and 600 dpi PNG. Fonts depend on the machine. v1.png and v2.png are small previews. The figures use the laboratory archive.
- totals.csv gives raw counts. crossovers.csv gives the attack share in percent at equal loss to GRASS. The blank GRASS entry represents a comparison with itself. These raw sums use a different weighting from the family averages in Table I.
- The reference folder contains outputs of a tested default run, including the console log. It is not read by the analysis.

## Inputs and audit trail

- inputs/policies.csv contains 13,152 unique input keys with 11 policies each. hits and targets count granted and requested malicious resource units. legit and demand count served and requested legitimate units. flagged counts users at the threshold. gap is the reported relative solver gap. The column cluster identifies a UCC recording date or a group of similar laboratory configurations. Time fields ending in _s use seconds.
- inputs/summary.csv and inputs/contrasts.csv are archived estimates for verification. The program rebuilds them from decisions, taking ratios by date for UCC or by recording then by configuration family for the laboratory. It resamples paired groups 10,000 times with seed 42. A contrast is GRASS minus the named comparator in percentage points.
- inputs/lab.csv is the earlier six-policy laboratory log with first-pair limits and timings. Fixed95 in that archive is Fixed4. inputs/split.csv lists the 20 UCC evaluation recordings. inputs/windows.csv stores the 39 laboratory windows, rates in kbit/s and normalization factors. Only x_secondary enters the added forecast comparison.
- inputs/model.npz and inputs/config.json provide the frozen weights, scale and calibration offset. inputs/expected_forecasts.csv records the reference diagnostic scores. The default run recomputes them before comparison.
- risk_adaptive_secure_slicing.mod is the earlier allocator. pilot_C14.mod adds the all-user pair limit. history.py implements the forecast and history updates. forecast.py uses the request generator in generate_experiment.py and replaces its default synthetic risks with the observed request-overlap scores before evaluation. No attacker label is an input to the forecast. plots.py regenerates both figures.
- The original allocation runs used Linux 6.8.0-101-generic, ten QEMU virtual CPUs, 196 GiB RAM, Python 3.12.3, NumPy 2.5.2, AMPL and one CPLEX thread with relative gap tolerance 0.0001. The statistical replay and added post hoc diagnostic were tested with Python 3.12.16 and the package versions in requirements.txt.

## Comparisons

The NoC14 baseline retains the earlier flagged-user rule with revised risk inputs. Fixed3 through Fixed8 cap all grants per pair per second at the indicated value. Pooled95 uses the 571st sorted count from 600 preceding pair counts. Flow95 retains the full count. Bound0 (GRASS) retains up to its grant limit. Bound1 retains up to one more. Pair95 appears only in Table II and uses the largest of the preceding eight counts on each pair under the higher-rank quantile convention.

The forecast test compares raw estimates before calibration, rounding and minimum grant limits. Each scenario contributes 39 windows times three seeds times eight seconds times 75 pairs, or 70,200 observations per predictor. CFM uses the previous normalized rate in addition to the counts. The diagnostic evaluates the implemented predictors and does not isolate architecture effects. The overlap of observations within runs precludes interpreting them as independent trials.

## Public sources

- D. Raca, D. Leahy, C. J. Sreenan and J. J. Quinlan, ACM MMSys 2020, https://doi.org/10.1145/3339825.3394938. UCC 5G measurements at https://github.com/uccmisl/5Gdataset.
- A. Yaghoubian, BubbleRAN, RAN KPI & Configuration Dataset, v1.0, 2025. https://github.com/bubbleran/open-telco-datasets/tree/fa4e3333855d64474e710bc5bebf11a9ec075e0b/datasets/ran-kpi-configuration. Source attribution, original documentation and license are in inputs/BubbleRAN_* . Derived windows include unit conversion, selection, deduplication and normalization. These data remain under CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/.

## Training and independent campaign runs

Algorithm 1 is implemented in `train.py` and `history.py`. Algorithm 2 uses `forecast.episode`, `history.budgets` and `campaign.solve`. All random seeds and time windows come from the original experiment. Counts are integers and each time step represents one second. The first eight observations initialize history. The primary comparison uses event seconds 12–19 and the late comparison uses seconds 20–23. The UCC recordings informed an earlier design iteration, so their comparison is exploratory.

For UCC, place the [original UCC CSV archive](https://github.com/uccmisl/5Gdataset) in `data/UCC.zip` or set the UCC_ZIP environment variable. The script selects the named recordings by filename stem, averages duplicate timestamps and carries forward the previous rate for gaps up to two seconds. It uses 49 training recordings and 12 calibration recordings, excludes the two pilot recordings and reserves 20 recordings for the test. The training code checks all 400 updates, final weights and calibration against the original checkpoint. It writes new files under work and preserves the checkpoint for comparable campaign results.

For an independent laboratory preprocessing check, create `data/BubbleRAN.zip` with the 41 original CSV files rooted at `data/raw/` as listed in `inputs/data_audit.csv`, preserving directory names. The archive is optional. The derived 39 windows are already supplied. The pulse of legitimate requests differs from a coordinated attack in user attribution and dispersed traffic. The traces supply measured rates only. User identities, requests and attacks are simulated.

In a Linux terminal with the analysis environment active, run the following commands separately. Each writes under work.

```bash
python prepare_lab.py
python train.py
python campaign.py --dataset Lab --episodes 1
nohup python -u campaign.py --dataset Lab > lab.log 2>&1 < /dev/null &
watch -n 30 'tail -6 lab.log'
```

The last command monitors the background process. Ctrl+C ends monitoring. Switch Lab to UCC for the 120 UCC episodes. Lab has 936 episodes. Replay checks observed demand, flagged counts, target totals, first-pair requests and six archived first-pair limits. The optional solve path runs all eleven policies for each evaluated second. Use a licensed AMPL and CPLEX on PATH and a Linux checkout path without spaces.

```bash
python campaign.py --dataset Lab --episodes 1 --solve
nohup python -u campaign.py --dataset Lab --solve > lab_solve.log 2>&1 < /dev/null &
watch -n 30 'tail -6 lab_solve.log'
```

A complete new solve across both datasets comprises 144,672 distinct input and policy combinations. The original Stage 12 calculation repeated Fixed4 and Fixed5 as additional controls. Each new job creates a separate working directory and retains the input, grants and logs. Allow substantial disk space and time. The solver checks feasibility and compares the objective and grant totals against the archive. A different solver or tie break sometimes changes counts. Investigate discrepancies before reporting a replication.

The training and optional solver paths require external inputs. Default analysis does not retrain the model or run the licensed optimization. The original logs contain the reported timing measurements. The Stage 4 pilot, Stage 5 initial experiment and Stage 6 integrity check are supporting records. The Stage 7 and 9 controls and Stage 12 comparisons form the final tables.

## Citation and permissions

See [CITATION.cff](CITATION.cff) for citation metadata and [NOTICE.md](NOTICE.md) for attribution and reuse terms.
