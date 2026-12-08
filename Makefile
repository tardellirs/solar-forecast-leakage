# Reproduce the results of the paper. Run `python3 -I scripts/get_data.py` first.
# Heavy steps (nets-lead, decomp, nets-decomp) are meant for a many-core machine; set WORKERS accordingly.
PY      ?= python3 -I
FIGPY   ?= $(PY)
WORKERS ?= 6

.PHONY: all test data lead checks reserve-dryrun figures decomp nets-lead nets-decomp sensitivity clean-figures

all: test lead checks figures

data:
	$(PY) scripts/get_data.py

test:
	$(PY) -m pytest -q tests

# effective lead (Sect. 3.1) and operational references (Sect. 3.3); lead_refs and swpc_ref read results/lead_nets.*
lead:
	$(PY) scripts/lead_curve.py
	$(PY) scripts/lead_curve_f107.py > results/lead_curve_f107.txt
	$(PY) scripts/lead_refs.py > results/lead_refs.txt
	$(PY) scripts/ml_composite.py > results/ml_composite.txt   # D26: McNish-Lincoln completed with the observed months
	$(PY) scripts/swpc_ref.py > results/swpc_ref.txt
	$(PY) scripts/swpc_intervals.py > results/swpc_intervals.txt

nets-lead:
	$(PY) scripts/lead_nets.py --workers $(WORKERS)

# decomposition matrix, linear models (Sect. 3.2); writes results/decomp_* and results/decomp_pred/
decomp:
	$(PY) scripts/decomp_matrix.py --workers $(WORKERS) --extras
	$(PY) scripts/decomp_summary.py results/decomp_records.csv.gz > results/decomp_summary.txt
	$(PY) scripts/inference.py results/decomp_pred > results/decomp_inference.txt

# decomposition matrix, networks; resumable (re-run the same command after an interruption)
nets-decomp:
	$(PY) scripts/decomp_nets.py --workers $(WORKERS) --out results/decomp_nets
	for m in LSTM DLinear; do \
	  $(PY) scripts/inference.py results/decomp_nets_pred/$$m --out results/decomp_nets_$$m > results/decomp_nets_$${m}_inference.txt; \
	  $(PY) scripts/inference.py results/decomp_nets_pred/$$m --base results/decomp_pred --out results/decomp_nets_$${m}_vs_ridge \
	    > results/decomp_nets_$${m}_vs_ridge_inference.txt; done

# mechanism and exploratory checks (D16, D18); jeon_metrics needs results/decomp_pred/
checks:
	$(PY) scripts/filter_weights.py
	$(PY) scripts/closing_checks.py > results/closing_checks.txt
	$(PY) scripts/vmd_periods.py > results/vmd_periods.txt
	$(PY) scripts/jeon_metrics.py > results/jeon_metrics.txt
	{ for a in 1000 5000; do echo "=== separate_block_spectra.py $$a"; $(PY) scripts/separate_block_spectra.py $$a; \
	    echo "=== separate_block_counterfactual.py $$a 12"; $(PY) scripts/separate_block_counterfactual.py $$a 12; done; \
	  echo "=== separate_block_f107.py 1000"; $(PY) scripts/separate_block_f107.py 1000; } > results/separate_block_check.txt

# dry run of the single reserve evaluation (D24): Cycle 24 in place of the reserve, about 1 min. The final run,
# scripts/reserve_eval.py --final, was made once on 2026-12-08 and refuses to run again (results/reserve/LOCK).
reserve-dryrun:
	$(PY) scripts/reserve_eval.py --dry-run
	$(PY) scripts/reserve_dryrun_check.py > results/reserve_dryrun/check.txt

figures:
	$(FIGPY) scripts/fig_modes_data.py
	$(FIGPY) scripts/figures_v2.py

# protocol sensitivity analyses (D20): sunspot record from 1849, adjusted F10.7 (decomposition: about 45 min on 7 cores)
sensitivity:
	SOLAR_SENS=ssn1849 $(PY) scripts/lead_curve.py
	SOLAR_SENS=f107adj $(PY) scripts/lead_curve_f107.py > results/lead_curve_f107_adj.txt
	SOLAR_SENS=ssn1849 $(PY) scripts/closing_checks.py --only-ar > results/closing_checks_ssn1849.txt
	for s in ssn1849:ssn f107adj:f107; do n=$${s%%:*}; o=$${s##*:}; \
	  SOLAR_SENS=$$n $(PY) scripts/decomp_matrix.py --workers $(WORKERS) --only $$o --out results/decomp_$$n --cache cache_sens_$$n; \
	  SOLAR_SENS=$$n $(PY) scripts/decomp_summary.py results/decomp_$${n}_records.csv.gz > results/decomp_$${n}_summary.txt; \
	  SOLAR_SENS=$$n $(PY) scripts/inference.py results/decomp_$${n}_pred --out results/decomp_$$n > results/decomp_$${n}_inference.txt; done
	# number of VMD modes (D22): ridge matrix for the sunspot number with K = 8 (about 40 min on 7 cores)
	SOLAR_K=8 $(PY) scripts/decomp_matrix.py --workers $(WORKERS) --only ssn --out results/decomp_k8 --cache cache_k8
	SOLAR_K=8 $(PY) scripts/decomp_summary.py results/decomp_k8_records.csv.gz > results/decomp_k8_summary.txt
	SOLAR_K=8 $(PY) scripts/inference.py results/decomp_k8_pred --out results/decomp_k8 > results/decomp_k8_inference.txt
	# decomposition method (D23): MODWT and CEEMDAN in place of VMD (CEEMDAN needs requirements-alt.txt; about 15 min)
	for m in modwt ceemdan; do \
	  SOLAR_METHOD=$$m $(PY) scripts/decomp_matrix.py --workers $(WORKERS) --only ssn --out results/decomp_$$m --cache cache_alt; \
	  SOLAR_METHOD=$$m $(PY) scripts/decomp_summary.py results/decomp_$${m}_records.csv.gz > results/decomp_$${m}_summary.txt; \
	  SOLAR_METHOD=$$m $(PY) scripts/inference.py results/decomp_$${m}_pred --out results/decomp_$$m > results/decomp_$${m}_inference.txt; done
	# boundary-corrected MODWT coefficients for the causal regimes (D25; about 1 min)
	SOLAR_METHOD=modwt_bc $(PY) scripts/decomp_matrix.py --workers $(WORKERS) --only ssn --out results/decomp_modwtbc --cache cache_alt
	SOLAR_METHOD=modwt_bc $(PY) scripts/decomp_summary.py results/decomp_modwtbc_records.csv.gz > results/decomp_modwtbc_summary.txt
	SOLAR_METHOD=modwt_bc $(PY) scripts/inference.py results/decomp_modwtbc_pred --out results/decomp_modwtbc > results/decomp_modwtbc_inference.txt
