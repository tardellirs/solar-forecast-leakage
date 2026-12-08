"""Reference forecasts for protocol section 8 (corrected after an internal code review, docs/desvios.md D14; the first version is kept as class ReferencesV1) (skill), all causal: a forecast for tau issued at the
origin t = tau - h uses only x[:t + 1] and the minima recognised by t (12 months after they occur).

  persistence       x[t]
  climatology       mean of x at the same phase (months/days since the last recognised minimum) after
                    every earlier minimum, values observed by t only
  mcnish_lincoln    McNish & Lincoln (1949): climatology(tau) + C(h) * [x[t] - climatology profile at t];
                    C(h) is the regression slope of the departure h steps ahead on the departure now,
                    fitted on the departures before the test cycle (train + validation, as the models)
  analog            nearest neighbours of the last W values among past windows whose h-step future was
                    already observed at t; forecast = mean future of the k nearest; W and k chosen on the
                    validation cycles of each test cycle (monthly series only)
  recurrence27      x[tau - 27] (daily series, h <= 27: the value one solar rotation earlier)
  recurrence27x3    mean of x[tau - 27], x[tau - 54], x[tau - 81]

delay: x[i] becomes known at time i + delay (0 for the raw series; 6 for the 13-month smoothed SSN,
whose value at month i needs raw data up to i + 6). With a delay the origin is the time t, the last
usable value is x[t - delay] and every rule above uses only values known at t.

The profile of every departure excludes the current cycle, so x[t] never enters its own reference.
McNish-Lincoln is usually applied to the 13-month smoothed SSN; here it is applied to the series
being forecast (the raw monthly SSN of the decomposition experiment, or daily F10.7).
"""
import numpy as np

ROTATION = 27
ANALOG_W = (12, 24, 48)
ANALOG_K = (3, 5, 10)


class ReferencesV1:
    def __init__(self, x, mins, step, delay=0):
        self.x, self.step, self.delay = x, step, delay
        self.ms = np.array(sorted(mins.values()))
        self.mins = mins
        self.recog = round(12 * step)
        self._dep = None
        self._C = {}
        self._analog = {}

    # ------------------------------------------------------------ climatology machinery
    def last_min(self, t):
        known = self.ms[self.ms + self.recog <= t]
        return known.max() if len(known) else None

    def profile(self, m_last, phase, t):
        """Mean of x at `phase` after every minimum before m_last, observed by t."""
        idx = self.ms[self.ms < m_last] + phase
        idx = idx[(idx >= 0) & (idx <= t)]
        return float(self.x[idx].mean()) if len(idx) else np.nan

    def climatology(self, tau, h):
        out = np.full(len(tau), np.nan)
        for i, tt in enumerate(np.asarray(tau).tolist()):
            m = self.last_min(tt - h)
            if m is not None:
                out[i] = self.profile(m, tt - m, tt - h - self.delay)
        return out

    def departures(self):
        """d[s] = x[s] - profile at s (origin s); NaN before the second recognised minimum."""
        if self._dep is None:
            d = np.full(len(self.x), np.nan)
            for s in range(len(self.x)):
                m = self.last_min(s + self.delay)  # x[s] is known at s + delay
                if m is not None:
                    d[s] = self.x[s] - self.profile(m, s - m, s)
            self._dep = d
        return self._dep

    # ------------------------------------------------------------ references
    def persistence(self, tau, h):
        return self.x[np.asarray(tau) - h - self.delay]

    def mcnish_lincoln(self, tau, h, cyc):
        d = self.departures()
        clim = self.climatology(tau, h)
        out = np.full(len(tau), np.nan)
        for c in np.unique(cyc):
            key = (int(c), h)
            if key not in self._C:
                end = self.mins[int(c)]  # fit on departure pairs known before the test cycle starts
                g = h + self.delay       # distance between the last usable value and the target
                s = np.arange(max(0, end - g - self.delay))
                a, b = d[s], d[s + g]
                ok = np.isfinite(a) & np.isfinite(b)
                self._C[key] = float(a[ok] @ b[ok] / (a[ok] @ a[ok]))
            sel = cyc == c
            out[sel] = clim[sel] + self._C[key] * d[np.asarray(tau)[sel] - h - self.delay]
        return out

    def _analog_predict(self, origins, h, W, k):
        x = self.x
        # origins = index of the last usable value; h = steps from it to the target
        ends = np.arange(W - 1, len(x) - h)                      # window x[e-W+1 : e+1], future x[e+h]
        win = np.lib.stride_tricks.sliding_window_view(x, W)
        lib, q = win[ends - W + 1], win[origins - W + 1]
        dist = (q**2).sum(1)[:, None] + (lib**2).sum(1)[None, :] - 2 * q @ lib.T
        dist[~np.isfinite(dist)] = np.inf
        dist[ends[None, :] + h > origins[:, None]] = np.inf      # future not yet known at the origin
        nn = np.argpartition(dist, k, axis=1)[:, :k]
        valid = np.isfinite(np.take_along_axis(dist, nn, 1)).all(1)
        pred = x[ends[nn] + h].mean(1)
        pred[~valid] = np.nan
        return pred

    def analog(self, tau, h, cyc, n_val=2):
        tau = np.asarray(tau)
        out = np.full(len(tau), np.nan)
        for c in np.unique(cyc):
            key = (int(c), h)
            if key not in self._analog:
                va = np.arange(self.mins[int(c) - n_val], self.mins[int(c)] - self.delay)  # known before the test cycle
                g = h + self.delay
                best = None
                for W in ANALOG_W:
                    for k in ANALOG_K:
                        p = self._analog_predict(va - g, g, W, k)
                        r = np.sqrt(np.nanmean((p - self.x[va]) ** 2))
                        if best is None or r < best[0]:
                            best = (r, W, k)
                self._analog[key] = best[1:]
            W, k = self._analog[key]
            sel = cyc == c
            out[sel] = self._analog_predict(tau[sel] - h - self.delay, h + self.delay, W, k)
        return out

    def recurrence(self, tau, h, rotations=1):
        tau = np.asarray(tau)
        if h > ROTATION:
            return np.full(len(tau), np.nan)
        return np.mean([self.x[tau - ROTATION * r] for r in range(1, rotations + 1)], 0)

    def all(self, series, tau, h, cyc):
        """Name -> forecast for the references that apply to this series."""
        refs = {"persistence": self.persistence(tau, h), "climatology": self.climatology(tau, h),
                "mcnish_lincoln": self.mcnish_lincoln(tau, h, cyc)}
        if series == "ssn":
            refs["analog"] = self.analog(tau, h, cyc)
        if series == "f107":
            refs["recurrence27"] = self.recurrence(tau, h, 1)
            refs["recurrence27x3"] = self.recurrence(tau, h, 3)
        return refs


# ---------------------------------------------------------------- corrected version (docs/desvios.md, D14)
class References(ReferencesV1):
    def __init__(self, x, mins, step, delay=0):
        super().__init__(x, mins, step, delay)
        self._fdep = {}

    # ------------------------------------------------------------ B2, B3
    def forecast_departures(self, h):
        """fd[s] = x[s + g] - climatology(s + g | origin s + delay), g = h + delay: what C must predict from d[s]."""
        if h not in self._fdep:
            g = h + self.delay
            tt = np.arange(g, len(self.x))
            fd = np.full(len(self.x), np.nan)
            fd[tt - g] = self.x[tt] - self.climatology(tt, h)
            self._fdep[h] = fd
        return self._fdep[h]

    def mcnish_lincoln(self, tau, h, cyc):
        d, fd = self.departures(), self.forecast_departures(h)
        clim = self.climatology(tau, h)
        g = h + self.delay
        out = np.full(len(tau), np.nan)
        for c in np.unique(cyc):
            key = (int(c), h)
            if key not in self._C:
                # B3: the target x[s + g] is known at s + g + delay <= minimum - h (the earliest origin)
                s = np.arange(max(0, self.mins[int(c)] - h - self.delay - g + 1))
                a, b = d[s], fd[s]
                ok = np.isfinite(a) & np.isfinite(b)
                self._C[key] = float(a[ok] @ b[ok] / (a[ok] @ a[ok]))
            sel = cyc == c
            out[sel] = clim[sel] + self._C[key] * d[np.asarray(tau)[sel] - g]
        return out

    # ------------------------------------------------------------ B1
    def mcnish_lincoln_phase(self, tau, h, half=0):
        """McNish-Lincoln with one coefficient per (phase of the last usable value, phase of the target): the form
        NOAA ran operationally (Stewart & Ostrow 1970; reconstructed by Clette, Jain & Podladchikova 2024, Sol. Phys.
        299:22). The 1947/1949 original used one coefficient per cycle year on annual means. Named
        "mcnish_lincoln_1949" in the outputs for continuity; cite it as the NOAA per-phase form."""
        x, out = self.x, np.full(len(tau), np.nan)
        for i, tt in enumerate(np.asarray(tau).tolist()):
            t = tt - h
            u = t - self.delay                       # last usable value
            m = self.last_min(t)
            if m is None:
                continue
            mp, mq = self.profile(m, u - m, u), self.profile(m, tt - m, u)
            if not np.isfinite(mp + mq):
                continue
            prev = self.ms[self.ms < m]
            P, Q = [], []
            for j in range(-half, half + 1):
                ip, iq = prev + (u - m) + j, prev + (tt - m) + j
                ok = (ip >= 0) & (iq <= u)           # both values observed by u
                ok[ok] &= np.isfinite(x[ip[ok]]) & np.isfinite(x[iq[ok]])
                P.append(x[ip[ok]])
                Q.append(x[iq[ok]])
            P, Q = np.concatenate(P), np.concatenate(Q)
            k = 1.0                                  # fewer than 4 pairs: carry the departure unchanged
            if len(P) >= 4:
                dp, dq = P - P.mean(), Q - Q.mean()
                k = float(dp @ dq / (dp @ dp)) if dp @ dp > 0 else 0.0
            out[i] = mq + k * (x[u] - mp)
        return out

    # ------------------------------------------------------------ B3
    def analog(self, tau, h, cyc, n_val=2):
        tau = np.asarray(tau)
        out = np.full(len(tau), np.nan)
        g = h + self.delay
        for c in np.unique(cyc):
            key = (int(c), h)
            if key not in self._analog:
                va = np.arange(self.mins[int(c) - n_val], self.mins[int(c)] - h - self.delay + 1)  # B3
                best = None
                for W in ANALOG_W:
                    for k in ANALOG_K:
                        p = self._analog_predict(va - g, g, W, k)
                        r = np.sqrt(np.nanmean((p - self.x[va]) ** 2))
                        if best is None or r < best[0]:
                            best = (r, W, k)
                self._analog[key] = best[1:]
            W, k = self._analog[key]
            sel = cyc == c
            out[sel] = self._analog_predict(tau[sel] - g, g, W, k)
        return out

    # ------------------------------------------------------------ B4
    def recurrence(self, tau, h, rotations=1):
        assert self.delay == 0, "recurrence is defined for series without publication delay"
        return super().recurrence(tau, h, rotations)

    def all(self, series, tau, h, cyc):
        refs = super().all(series, tau, h, cyc)
        if series == "ssn":
            refs["mcnish_lincoln_1949"] = self.mcnish_lincoln_phase(tau, h)
        return refs

    def best_on_validation(self, series, tau, h, cyc, n_val):
        """Protocol 8: the reference with the lowest MSE on the validation cycles of each test cycle (only
        months whose value is known by the earliest origin of the test cycle), then its test forecast."""
        tau, cyc = np.asarray(tau), np.asarray(cyc)
        out, names = np.full(len(tau), np.nan), {}
        for c in np.unique(cyc):
            c = int(c)
            va = np.arange(self.mins[c - n_val], self.mins[c] - h - self.delay + 1)
            rv = self.all(series, va, h, np.full(len(va), c))
            mse = {k: float(np.mean((v - self.x[va]) ** 2)) for k, v in rv.items() if np.isfinite(v).all()}
            best = min(mse, key=mse.get)
            names[c] = best
            sel = cyc == c
            out[sel] = self.all(series, tau[sel], h, cyc[sel])[best]
        return out, names
