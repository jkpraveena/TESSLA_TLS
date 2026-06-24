import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightkurve as lk

from scipy.signal import savgol_filter
from scipy.optimize import least_squares
from astropy.io import fits

# TLS
from transitleastsquares import transitleastsquares

class TLSDetector:
    def __init__(
        self,
        TIC_ID,
        lc_flat,
        df,
        Plot=True,
        save_fits=True,
        base_dir=".",
        min_period=0.5,
        max_period=50,
        oversampling_factor=5,
        window_length=401,
        polyorder=2,
        n_bins=2001,
        smooth_window=51,
        smooth_polyorder=2,
        verbose=True
    ):
        self.tic_id = int(TIC_ID)
        self.lc_flat_initial = lc_flat
        self.df = df.copy()

        self.Plot = Plot
        self.save_fits = save_fits
        self.base_dir = base_dir

        self.plot_dir = os.path.join(
            base_dir,
            "plots",
            "lc_plots"
        )

        self.processed_dir = os.path.join(
            base_dir,
            "processed_fits"
        )

        # TLS settings
        self.min_period = min_period
        self.max_period = max_period
        self.oversampling_factor = oversampling_factor

        # Flattening settings
        self.window_length = window_length
        self.polyorder = polyorder

        # Phase curve settings
        self.n_bins = n_bins
        self.smooth_window = smooth_window
        self.smooth_polyorder = smooth_polyorder

        self.verbose = verbose

        # TLS results
        self.tls_results = None

        self.period = None
        self.t0 = None
        self.duration = None
        self.depth = None
        self.sde = None
        self.transit_mask = None

        # Light curves
        self.lc_flat = None
        self.trend = None

        self.folded_lc = None
        self.binned_lc = None
        self.smooth_lc = None

        # Phase-folded arrays
        self.phase = None
        self.flux = None

        self.phase_bins = None
        self.flux_binned = None
        self.flux_smooth = None

        # Outputs
        self.estimated_params = {}
        self.accuracy = {}

        self._run()
        
    @staticmethod
    def _value(x):
        return x.value if hasattr(x, "value") else x

    @staticmethod
    def _safe_float(x):
        try:
            x = TLSDetector._value(x)
            return float(x)
        except Exception:
            return np.nan

    @staticmethod
    def _accuracy_percent(estimated, catalog):
        estimated = TLSDetector._safe_float(estimated)
        catalog = TLSDetector._safe_float(catalog)

        if not np.isfinite(estimated) or not np.isfinite(catalog) or catalog == 0:
            return np.nan

        rel_error = abs(estimated - catalog) / abs(catalog)
        return float(np.clip(100 * (1 - rel_error), 0, 100))
    def _valid_odd_window(self, n):
        if n < 5:
            raise ValueError(f"Too few points to flatten TIC {self.tic_id}")

        window = min(self.window_length, n - 1)

        if window % 2 == 0:
            window -= 1

        if window < 5:
            window = 5

        if window >= n:
            window = n - 1 if (n - 1) % 2 == 1 else n - 2

        return max(window, 5)

    def _valid_savgol_window(self, n):
        window = min(self.smooth_window, n - 1)

        if window % 2 == 0:
            window -= 1

        min_window = self.smooth_polyorder + 3

        if min_window % 2 == 0:
            min_window += 1

        if window < min_window:
            window = min_window

        if window >= n:
            window = n - 1 if (n - 1) % 2 == 1 else n - 2

        return max(window, min_window)
    def _save_plot(self, filename):
        os.makedirs(self.plot_dir, exist_ok=True)
        path = os.path.join(self.plot_dir, filename)

        plt.tight_layout()
        plt.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()

        if self.verbose:
            print("Saved plot:", path)
        
    def _validate_tls_period_range(self):
        time = np.asarray(
            self.lc_flat_initial.time.value,
            dtype=float
        )

        time = time[np.isfinite(time)]

        if len(time) < 10:
            raise ValueError(
                f"Not enough valid time points for TIC {self.tic_id}"
            )

        time_span = np.nanmax(time) - np.nanmin(time)

        max_period = min(
            self.max_period,
            time_span / 2
        )

        if max_period <= self.min_period:
            raise ValueError(
                f"Observation baseline is too short for TLS search. "
                f"time_span={time_span:.3f} days, "
                f"min_period={self.min_period}, "
                f"max_period={max_period:.3f}"
            )

        return max_period

    def _run_tls(self):

        max_period = self._validate_tls_period_range()

        time = np.asarray(
            self.lc_flat_initial.time.value,
            dtype=float
        )

        flux = np.asarray(
            self.lc_flat_initial.flux.value,
            dtype=float
        )

        valid = np.isfinite(time) & np.isfinite(flux)

        time = time[valid]
        flux = flux[valid]

        if len(time) < 10:
            raise ValueError(
                f"Not enough valid points for TLS search: TIC {self.tic_id}"
            )

        model = transitleastsquares(
            time,
            flux
        )

        self.tls_results = model.power(
            period_min=self.min_period,
            period_max=max_period,
            oversampling_factor=self.oversampling_factor,
            use_threads=1
        )

        self.period = float(self.tls_results.period)

        self.t0 = float(self.tls_results.T0)

        self.duration = float(self.tls_results.duration)

        self.depth = self._safe_float(
            getattr(self.tls_results, "depth", np.nan)
        )

        self.sde = float(self.tls_results.SDE)
        
        self.estimated_params.update({
            "period_days": self._safe_float(self.period),
            "t0": self._safe_float(self.t0),

            "duration_days": self._safe_float(self.duration),
            "duration_hours": self._safe_float(self.duration) * 24,

            "tls_depth_fraction": self._safe_float(self.depth),
            "tls_depth_ppm": self._safe_float(self.depth) * 1e6,
            "tls_depth_percent": self._safe_float(self.depth) * 100,

            "tls_sde": self._safe_float(self.sde),
            "tls_snr": self._safe_float(
                getattr(self.tls_results, "snr", np.nan)
            ),

            "odd_even_mismatch": self._safe_float(
                getattr(self.tls_results, "odd_even_mismatch", np.nan)
            )
        })

        # Build transit mask manually
        time = np.asarray(
            self.lc_flat_initial.time.value,
            dtype=float
        )

        phase = (
            (
                time
                - self.period / 2
                - self.t0
            )
            % self.period
        ) - self.period / 2

        self.transit_mask = (
            np.abs(phase)
            < self.duration / 2
        )

        self.transit_mask = np.asarray(
            self.transit_mask,
            dtype=bool
        )

        if self.verbose:
            print("Best TLS period:", self.period)
            print("Best transit time:", self.t0)
            print("Best duration:", self.duration)
            print("TLS depth ppm:",
                self.estimated_params["tls_depth_ppm"])
            print("TLS SDE:",
                self.estimated_params["tls_sde"])
            
    def _refine_flattening_with_mask(self):
        window = self._valid_odd_window(len(self.lc_flat_initial))

        self.lc_flat, self.trend = self.lc_flat_initial.flatten(
            window_length=window,
            polyorder=self.polyorder,
            mask=self.transit_mask,
            return_trend=True
        )

        self.lc_flat = (
            self.lc_flat
            .remove_nans()
            .normalize(unit="unscaled")
        )

        self.estimated_params["final_flatten_window"] = window
        
    def _fold_lightcurve(self):
        self.folded_lc = self.lc_flat.fold(
            period=self.period,
            epoch_time=self.t0,
            normalize_phase=True
        ).remove_nans()

        self.phase = np.asarray(self.folded_lc.time.value, dtype=float)
        self.flux = np.asarray(self.folded_lc.flux.value, dtype=float)

        valid = np.isfinite(self.phase) & np.isfinite(self.flux)
        self.phase = self.phase[valid]
        self.flux = self.flux[valid]

        order = np.argsort(self.phase)
        self.phase = self.phase[order]
        self.flux = self.flux[order]
    def _bin_folded_lightcurve(self):
        bin_edges = np.linspace(-0.5, 0.5, self.n_bins + 1)
        self.phase_bins = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        flux_binned = np.full(self.n_bins, np.nan)
        bin_idx = np.digitize(self.phase, bin_edges) - 1

        for i in range(self.n_bins):
            mask = bin_idx == i
            if np.any(mask):
                flux_binned[i] = np.nanmedian(self.flux[mask])

        finite = np.isfinite(flux_binned)

        if finite.sum() < 2:
            raise ValueError(f"Not enough valid folded bins for TIC {self.tic_id}")

        self.flux_binned = np.interp(
            self.phase_bins,
            self.phase_bins[finite],
            flux_binned[finite]
        )

        self.binned_lc = lk.LightCurve(
            time=self.phase_bins,
            flux=self.flux_binned
        )
    def _smooth_binned_lightcurve(self):
        window = self._valid_savgol_window(len(self.flux_binned))

        self.flux_smooth = savgol_filter(
            self.flux_binned,
            window_length=window,
            polyorder=self.smooth_polyorder,
            mode="interp"
        )

        self.smooth_lc = lk.LightCurve(
            time=self.phase_bins,
            flux=self.flux_smooth
        )

        self.smooth_lc.meta["TICID"] = self.tic_id
        self.smooth_lc.meta["PERIOD"] = self.estimated_params["period_days"]
        self.smooth_lc.meta["T0"] = self.estimated_params["t0"]
        self.smooth_lc.meta["DURDAYS"] = self.estimated_params["duration_days"]

        self.estimated_params["smooth_window"] = window
        self.estimated_params["smooth_polyorder"] = self.smooth_polyorder

    @staticmethod
    def trapezoid_transit_model(t, baseline, depth, t_center, t_tot, ingress_fraction):
        t_in = ingress_fraction * t_tot
        half_total = 0.5 * t_tot
        half_flat = half_total - t_in

        x = np.abs(t - t_center)
        model = np.full_like(t, baseline, dtype=float)

        flat = x <= half_flat
        model[flat] = baseline - depth

        ramp = (x > half_flat) & (x < half_total)

        if t_in > 0 and np.any(ramp):
            ramp_depth = depth * (half_total - x[ramp]) / t_in
            model[ramp] = baseline - ramp_depth

        return model
    def _fit_trapezoid_to_smooth_curve(
        self,
        window_multiplier=5,
        min_points=30
    ):
        phase = np.asarray(self.phase_bins, dtype=float)
        flux = np.asarray(self.flux_smooth, dtype=float)

        valid = np.isfinite(phase) & np.isfinite(flux)
        phase = phase[valid]
        flux = flux[valid]

        period_days = self.estimated_params["period_days"]
        duration_days = self.estimated_params["duration_days"]

        t_days = phase * period_days

        fit_window_days = min(
            0.45 * period_days,
            max(window_multiplier * duration_days, 0.25)
        )

        fit_mask = np.abs(t_days) < fit_window_days

        t_fit = t_days[fit_mask]
        f_fit = flux[fit_mask]

        if len(t_fit) < min_points:
            raise ValueError(
                f"Not enough points for trapezoid fit. Found {len(t_fit)}."
            )

        order = np.argsort(t_fit)
        t_fit = t_fit[order]
        f_fit = f_fit[order]

        oot_mask = np.abs(t_fit) > 1.5 * duration_days

        if oot_mask.sum() >= 10:
            baseline0 = np.nanmedian(f_fit[oot_mask])
        else:
            baseline0 = np.nanmedian(f_fit)

        central_mask = np.abs(t_fit) < 0.5 * duration_days

        if central_mask.sum() >= 5:
            bottom0 = np.nanpercentile(f_fit[central_mask], 10)
        else:
            bottom0 = np.nanpercentile(f_fit, 5)

        depth0 = baseline0 - bottom0

        if not np.isfinite(depth0) or depth0 <= 0:
            depth0 = max(np.nanstd(f_fit), 1e-5)

        scatter = 1.4826 * np.nanmedian(
            np.abs(f_fit - np.nanmedian(f_fit))
        )

        if not np.isfinite(scatter) or scatter <= 0:
            scatter = np.nanstd(f_fit)

        if not np.isfinite(scatter) or scatter <= 0:
            scatter = 1e-4

        cadence_days = np.nanmedian(np.diff(np.sort(t_days)))

        if not np.isfinite(cadence_days) or cadence_days <= 0:
            cadence_days = duration_days / 20

        min_t_tot = max(2 * cadence_days, 0.1 * duration_days)
        max_t_tot = min(0.8 * period_days, 5.0 * duration_days)
        lower = np.array([
            baseline0 - 10 * scatter,
            0.0,
            -0.5 * duration_days,
            min_t_tot,
            0.01
        ])

        upper = np.array([
            baseline0 + 10 * scatter,
            max(0.5, 20 * depth0),
            0.5 * duration_days,
            max_t_tot,
            0.49
        ])

        p0 = np.array([
            baseline0,
            depth0,
            0.0,
            np.clip(duration_days, min_t_tot * 1.01, max_t_tot * 0.99),
            0.15
        ])

        p0 = np.maximum(p0, lower + 1e-12)
        p0 = np.minimum(p0, upper - 1e-12)
        def residuals(p):
            model = self.trapezoid_transit_model(t_fit, *p)
            return (f_fit - model) / scatter

        result = least_squares(
            residuals,
            p0,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=20000
        )

        baseline, depth, t_center, t_tot, ingress_fraction = result.x

        t_ingress = ingress_fraction * t_tot
        t_flat = t_tot - 2 * t_ingress
        flat_bottom_flux = baseline - depth

        depth_fraction = depth / baseline if baseline != 0 else np.nan
        depth_ppm = depth_fraction * 1e6

        self.estimated_params.update({
            "period_days": float(period_days),
            "t0": self.estimated_params["t0"],
            "duration_days": float(t_tot),
            "duration_hours": float(t_tot * 24),
            "transit_depth_flux": float(depth),
            "transit_depth_fraction": float(depth_fraction),
            "transit_depth_ppm": float(depth_ppm),
            "baseline_flux": float(baseline),
            "flat_bottom_flux": float(flat_bottom_flux),
            "T_ingress_days": float(t_ingress),
            "T_ingress_hours": float(t_ingress * 24),
            "T_flat_days": float(t_flat),
            "T_flat_hours": float(t_flat * 24),
            "transit_center_offset_days": float(t_center),
            "transit_center_offset_hours": float(t_center * 24),
            "fit_success": bool(result.success),
            "fit_cost": float(result.cost),
            "fit_message": str(result.message),
            "n_fit_points": int(len(t_fit))
        })

        self.fit_result = result
        self.fit_t = t_fit
        self.fit_flux = f_fit
        
    def _compute_accuracy(self):
        required = ["TIC ID", "Period (days)", "Duration (hours)", "Depth (ppm)"]

        missing = [col for col in required if col not in self.df.columns]

        if missing:
            self.accuracy = {
                "matched": False,
                "reason": f"Missing catalog columns: {missing}"
            }
            return

        df = self.df.copy()
        df["TIC ID"] = pd.to_numeric(df["TIC ID"], errors="coerce")

        rows = (
            df.loc[df["TIC ID"] == self.tic_id]
            .sort_values(["TIC ID", "Planet Num"] if "Planet Num" in df.columns else ["TIC ID"])
            .copy()
        )

        if len(rows) == 0:
            self.accuracy = {
                "matched": False,
                "reason": f"No catalog row found for TIC {self.tic_id}"
            }
            return

        est_period = self.estimated_params["period_days"]

        rows["_period_error"] = np.abs(
            pd.to_numeric(rows["Period (days)"], errors="coerce") - est_period
        )

        matched = rows.sort_values("_period_error").iloc[0]

        catalog_period = self._safe_float(matched["Period (days)"])
        catalog_duration = self._safe_float(matched["Duration (hours)"])
        catalog_depth = self._safe_float(matched["Depth (ppm)"])

        estimated_period = self.estimated_params["period_days"]
        estimated_duration = self.estimated_params["duration_hours"]
        estimated_depth = self.estimated_params["transit_depth_ppm"]

        self.accuracy = {
            "matched": True,
            "tic_id": self.tic_id,
            "matched_planet_num": matched.get("Planet Num", np.nan),
            "catalog_period_days": catalog_period,
            "estimated_period_days": estimated_period,
            "period_accuracy_percent": self._accuracy_percent(
                estimated_period,
                catalog_period
            ),
            "catalog_duration_hours": catalog_duration,
            "estimated_duration_hours": estimated_duration,
            "duration_accuracy_percent": self._accuracy_percent(
                estimated_duration,
                catalog_duration
            ),
            "catalog_depth_ppm": catalog_depth,
            "estimated_depth_ppm": estimated_depth,
            "depth_accuracy_percent": self._accuracy_percent(
                estimated_depth,
                catalog_depth
            )
        }
    def _save_processed_fits(self):
        os.makedirs(self.processed_dir, exist_ok=True)

        path = os.path.join(
            self.processed_dir,
            f"TIC_{self.tic_id}_smooth_lc.fits"
        )

        header = fits.Header()
        header["TICID"] = (self.tic_id, "TIC ID")
        header["PERIOD"] = (self.estimated_params["period_days"], "Period [days]")
        header["T0"] = (self.estimated_params["t0"], "Transit epoch")
        header["DURDAYS"] = (self.estimated_params["duration_days"], "Duration [days]")
        header["DURHRS"] = (self.estimated_params["duration_hours"], "Duration [hours]")
        header["DEPTH"] = (self.estimated_params["transit_depth_fraction"], "Transit depth fraction")
        header["DPPM"] = (self.estimated_params["transit_depth_ppm"], "Transit depth ppm")
        header["BASE"] = (self.estimated_params["baseline_flux"], "Baseline flux")
        header["FLATFLX"] = (self.estimated_params["flat_bottom_flux"], "Flat-bottom flux")
        header["TINGD"] = (self.estimated_params["T_ingress_days"], "Ingress duration [days]")
        header["TINGHR"] = (self.estimated_params["T_ingress_hours"], "Ingress duration [hours]")
        header["TFLATD"] = (self.estimated_params["T_flat_days"], "Flat-bottom duration [days]")
        header["TFLATH"] = (self.estimated_params["T_flat_hours"], "Flat-bottom duration [hours]")
        header["TLSSDE"] = (self.estimated_params["tls_sde"], "TLS SDE")
        header["TLSSNR"] = (self.estimated_params["tls_snr"], "TLS Signal-to-Noise Ratio")
        header["TLSDPPM"] = (self.estimated_params["tls_depth_ppm"], "TLS depth [ppm]")

        primary_hdu = fits.PrimaryHDU(header=header)

        table_hdu = fits.BinTableHDU.from_columns([
            fits.Column(
                name="PHASE",
                format="E",
                array=np.asarray(self.phase_bins, dtype="float32")
            ),
            fits.Column(
                name="FLUX_BIN",
                format="E",
                array=np.asarray(self.flux_binned, dtype="float32")
            ),
            fits.Column(
                name="FLUX_SMOOTH",
                format="E",
                array=np.asarray(self.flux_smooth, dtype="float32")
            )
        ])

        hdul = fits.HDUList([primary_hdu, table_hdu])
        hdul.writeto(path, overwrite=True)

        self.estimated_params["processed_fits_path"] = path

        if self.verbose:
            print("Saved processed FITS:", path)
            
    def _plot_all(self):
        period_days = self.estimated_params["period_days"]
        duration_days = self.estimated_params["duration_days"]
        duration_phase = duration_days / period_days
        zoom_width = min(0.5, max(0.05, 3 * duration_phase))

        # 1. TLS periodogram
        plt.figure(figsize=(10, 4))

        plt.plot(
            self.tls_results.periods,
            self.tls_results.power
        )

        plt.axvline(
            period_days,
            linestyle="--",
            color="red",
            label=f"Best period = {period_days:.5f} d"
        )

        plt.xlabel("Period [days]")
        plt.ylabel("TLS Power")
        plt.title(f"TIC {self.tic_id} TLS Periodogram")
        plt.legend()
        plt.grid(alpha=0.3)

        self._save_plot(
            f"TIC_{self.tic_id}_tls_periodogram.png"
        )

        # 2. Final flattened light curve with transit mask
        plt.figure(figsize=(12, 4))
        plt.scatter(
            self.lc_flat.time.value,
            self.lc_flat.flux.value,
            s=2,
            alpha=0.8,
            label="Final flattened LC"
        )

        if len(self.transit_mask) == len(self.lc_flat_initial.time.value):
            plt.scatter(
                self.lc_flat_initial.time.value[self.transit_mask],
                self.lc_flat_initial.flux.value[self.transit_mask],
                s=8,
                label="Detected transit mask"
            )

        plt.xlabel("Time")
        plt.ylabel("Flattened flux")
        plt.title(f"TIC {self.tic_id} flattened LC with detected transit regions")
        plt.legend()
        plt.grid(alpha=0.3)
        self._save_plot(f"TIC_{self.tic_id}_flattened_with_transit_mask.png")

        # 3. Folded light curve
        plt.figure(figsize=(8, 5))
        plt.scatter(
            self.folded_lc.time.value,
            self.folded_lc.flux.value,
            s=4,
            alpha=0.4
        )
        plt.xlabel("Phase")
        plt.ylabel("Normalized flux")
        plt.title(f"TIC {self.tic_id} folded LC | Period = {period_days:.5f} days")
        plt.grid(alpha=0.3)
        self._save_plot(f"TIC_{self.tic_id}_folded_lc.png")

        # 4. Zoomed transit
        zoom_mask_raw = np.abs(self.phase) < zoom_width

        plt.figure(figsize=(8, 5))
        plt.scatter(
            self.phase[zoom_mask_raw],
            self.flux[zoom_mask_raw],
            s=6,
            alpha=0.5
        )
        plt.xlabel("Phase")
        plt.ylabel("Normalized flux")
        plt.title(f"TIC {self.tic_id} zoomed transit candidate")
        plt.grid(alpha=0.3)
        self._save_plot(f"TIC_{self.tic_id}_zoomed_transit.png")

        # 5. Binned and smoothed full phase curve
        plt.figure(figsize=(9, 5))
        plt.scatter(
            self.phase,
            self.flux,
            s=3,
            alpha=0.15,
            label="Folded raw points"
        )
        plt.plot(
            self.phase_bins,
            self.flux_binned,
            linewidth=1,color="red",
            label="Median-binned"
        )
        plt.plot(
            self.phase_bins,
            self.flux_smooth,
            linewidth=2,color="orange",
            label="Smoothed"
        )
        plt.xlabel("Phase")
        plt.ylabel("Normalized flux")
        plt.title(f"TIC {self.tic_id} phase-folded LC: binned and smoothed")
        plt.legend()
        plt.grid(alpha=0.3)
        self._save_plot(f"TIC_{self.tic_id}_binned_smoothed_phase_curve.png")

        # 6. Zoomed denoised transit region
        zoom_mask_bins = np.abs(self.phase_bins) < zoom_width

        plt.figure(figsize=(8, 5))
        plt.plot(
            self.phase_bins[zoom_mask_bins],
            self.flux_binned[zoom_mask_bins],
            linewidth=1,color="red",
            label="Median-binned"
        )
        plt.plot(
            self.phase_bins[zoom_mask_bins],
            self.flux_smooth[zoom_mask_bins],
            linewidth=2,color="orange",
            label="Smoothed"
        )
        plt.xlabel("Phase")
        plt.ylabel("Normalized flux")
        plt.title(f"TIC {self.tic_id} denoised transit region")
        plt.legend()
        plt.grid(alpha=0.3)
        self._save_plot(f"TIC_{self.tic_id}_denoised_transit_region.png")

        # 7. Trapezoid fit
        if hasattr(self, "fit_result"):
            dense_t = np.linspace(self.fit_t.min(), self.fit_t.max(), 2000)
            dense_model = self.trapezoid_transit_model(
                dense_t,
                *self.fit_result.x
            )

            plt.figure(figsize=(10, 5))
            plt.scatter(
                self.fit_t * 24,
                self.fit_flux,
                s=10,
                alpha=0.5,
                label="Smoothed fit data"
            )
            plt.plot(
                dense_t * 24,
                dense_model,
                linewidth=2,color="green",
                label="Trapezoid fit"
            )
            plt.axhline(
                self.estimated_params["baseline_flux"],
                linestyle="--",
                linewidth=1,
                color="black",
                label="Baseline"
            )
            plt.axhline(
                self.estimated_params["flat_bottom_flux"],
                linestyle="--",
                linewidth=1,
                color="black",
                label="Flat bottom"
            )
            plt.xlabel("Time from transit center [hours]")
            plt.ylabel("Normalized flux")
            plt.title(f"TIC {self.tic_id} trapezoid fit")
            plt.legend()
            plt.grid(alpha=0.3)
            self._save_plot(f"TIC_{self.tic_id}_trapezoid_fit.png")

    # ------------------------------------------------------------
    # Main runner
    # ------------------------------------------------------------

    def _run(self):
        self._run_tls()

        self._refine_flattening_with_mask()

        self._fold_lightcurve()

        self._bin_folded_lightcurve()

        self._smooth_binned_lightcurve()

        self._fit_trapezoid_to_smooth_curve()

        self._compute_accuracy()

        if self.save_fits:
            self._save_processed_fits()

        if self.Plot:
            self._plot_all()

    def get_outputs(self):
        return self.smooth_lc, self.accuracy