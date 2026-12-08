"""Reference forecasts are causal: replacing every value not yet known at the forecast origin (including the
publication delay of the smoothed series) changes no forecast, with all parameters refitted."""
import numpy as np

from conftest import needs_data


@needs_data
def test_references_use_only_known_values():
    from baselines import References
    from lead_curve import MINS, RAW, SM
    rng = np.random.default_rng(2)
    for x, delay in ((SM, 6), (RAW, 0)):
        for L in (1, 12):
            for c in (14, 24):
                taus = np.arange(MINS[c], MINS[c + 1])
                taus = taus[np.isfinite(x[taus])]
                for tau in rng.choice(taus, 2, replace=False).tolist():
                    ta, cyc = np.array([tau]), np.full(1, c)

                    def f(R):
                        return np.array([R.mcnish_lincoln(ta, L, cyc)[0], R.mcnish_lincoln_phase(ta, L)[0],
                                         R.analog(ta, L, cyc)[0], R.climatology(ta, L)[0], R.persistence(ta, L)[0]])
                    ref = f(References(x, MINS, 1, delay=delay))
                    x2 = x.copy()
                    unknown = np.arange(tau - L - delay + 1, len(x))
                    x2[unknown] = np.where(np.isfinite(x[unknown]), rng.uniform(0, 400, len(unknown)), np.nan)
                    new = f(References(x2, MINS, 1, delay=delay))
                    assert np.isfinite(ref).all()
                    assert np.max(np.abs(new - ref)) < 1e-9, (L, c, tau)
