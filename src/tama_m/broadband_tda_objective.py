from copy import copy
import gc
import time
from typing import TYPE_CHECKING, Callable, Optional, Sequence, Tuple, Union

import meep as mp
import numpy as np
from scipy.fft import fft, ifft, irfft, next_fast_len, rfft
from scipy.signal import firwin2

if TYPE_CHECKING:
    from meep.adjoint import DesignRegion

from .objectives import (
    _component_fields,
    _component_field_pullback,
    _objective_value_and_grad,
    _adjoint_source_time,
    _adjoint_indexed_profile_sources,
    _adjoint_point_sources,
    _electric_components,
    _is_cartesian_2d_simulation,
    _is_cylindrical_simulation,
    _field_component_fom,
    _sample_time_from_simulation,
    _simulation_time_step,
    _shift_tabulated_cubic_source,
    _tabulated_cubic_sources,
    _validate_cylindrical_axis_target,
    _validate_cylindrical_target_position,
    _warn_if_target_in_pml,
    _validate_indexed_monitor_support,
)
from .sampling_grid import (
    FastEigenmodeOverlapMonitor,
    FastFieldGrid,
    FastPointMonitor,
    _validate_meep_symmetries,
    history_storage_dtype,
    _prepare_native_material,
)
from .design_collection import (
    _apply_design_update,
    _DesignCollection,
    _resolve_designs,
    _collection_components as _native_design_components,
    _collection_gradient_scale as _native_design_gradient_scale,
    _collection_requires_all_material_components as _requires_all_material_components,
)
from .native_design import (
    _make_history_memmap,
    _NativeDesignAccumulator,
    _NativeDesignHistorySet,
    _run_native_adjoint_loop,
    _run_native_forward_loop,
    _native_forward_step_count,
)
from .specs import (
    EigenmodeCoefficientTarget,
    FieldTarget,
    FluxTarget,
    Near2FarTarget,
    SimulationSpec,
    _resolve_target_region,
    _can_restart_forward,
    _refresh_layout_spec,
    _spec_for_factory,
    _validate_field_components,
)
from .flux import (
    _validate_cylindrical_surface,
    power_history,
    power_history_pullback,
)
from .eigenmode import (
    _coefficient_history_from_overlaps,
    _coefficient_overlap_pullback,
    _coefficient_projection_weights,
    coefficient_history,
    coefficient_history_pullback,
    sample_reference_mode,
)
from .adaptive_chunking import AdaptiveAdjointChunkBalancer
from .nyquist import (
    _aligned_run_until,
    _monitor_history_stop,
    _positive_finite_float,
    _validate_reconstruction_settings,
    nyquist_sampling_interval,
)

_DEFAULT_KERNEL_LENGTH = 2001

_NEAR2FAR_SAMPLING_ATTRIBUTES = (
    "t_final",
    "dt",
    "resolution",
    "_fallback_courant",
    "sampling_interval",
    "max_frequency",
    "history_dtype",
    "reconstruction_window",
    "reconstruction_window_params",
    "reconstruction_half_width",
)


def _validate_wavelength_bands(wavelength_bands) -> tuple[tuple[float, float], ...]:
    bands = tuple(wavelength_bands)
    validated = []
    for band_index, band in enumerate(bands):
        try:
            lambda_min, lambda_max = band
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "each wavelength band must contain exactly two values"
            ) from exc
        lambda_min = _positive_finite_float(
            lambda_min,
            f"wavelength_bands[{band_index}][0]",
        )
        lambda_max = _positive_finite_float(
            lambda_max,
            f"wavelength_bands[{band_index}][1]",
        )
        if lambda_min >= lambda_max:
            raise ValueError(
                "each wavelength band must satisfy lambda_min < lambda_max"
            )
        validated.append((lambda_min, lambda_max))
    return tuple(validated)


def _numpy_window(window, length: int, window_params=None) -> np.ndarray:
    """Return a supported NumPy window by public TAMA window name."""
    if window_params is None:
        window_params = {}
    if window is None:
        window = "rectangular"
    if not isinstance(window, str):
        raise TypeError("window must be a string or None")

    name = window.lower()
    if name in ("rectangular", "boxcar", "none"):
        if window_params:
            raise ValueError("rectangular window does not accept parameters")
        return np.ones(length)
    if name == "hamming":
        if window_params:
            raise ValueError("hamming window does not accept parameters")
        return np.hamming(length)
    if name in ("hann", "hanning"):
        if window_params:
            raise ValueError("hann window does not accept parameters")
        return np.hanning(length)
    if name == "blackman":
        if window_params:
            raise ValueError("blackman window does not accept parameters")
        return np.blackman(length)
    if name == "bartlett":
        if window_params:
            raise ValueError("bartlett window does not accept parameters")
        return np.bartlett(length)
    if name == "kaiser":
        unknown = set(window_params) - {"beta"}
        if unknown:
            raise ValueError("kaiser window only accepts beta")
        if "beta" not in window_params:
            raise ValueError("kaiser window requires window_params={'beta': ...}")
        beta = float(window_params["beta"])
        if not np.isfinite(beta):
            raise ValueError("kaiser beta must be finite")
        return np.kaiser(length, beta)
    raise ValueError(
        "window must be one of: rectangular, hamming, hann, blackman, bartlett, kaiser"
    )


def bandpass_kernel(
    f_low: float,
    f_high: float,
    dt: float,
    length: int = _DEFAULT_KERNEL_LENGTH,
    *,
    window: Optional[str] = "hamming",
    window_params=None,
) -> np.ndarray:
    """Return a windowed ideal bandpass kernel normalized at band center.

    Args:
        f_low: Lower band edge in Meep frequency units.
        f_high: Upper band edge in Meep frequency units.
        dt: Time step of the sampled signal.
        length: Number of samples in the finite impulse response kernel (default 2001).
        window: NumPy window used to taper the finite impulse response.
            Supported values are `rectangular`/`None`, `hamming`, `hann`,
            `blackman`, `bartlett`, and `kaiser`. The names `none`, `boxcar`, and
            `hanning` are accepted aliases.
        window_params: Optional window parameters. Only
            `window="kaiser"` uses this, with `{"beta": value}`.

    Returns:
        Real-valued 1D kernel. The response magnitude is normalized to one at
        the band-center frequency when the center response is nonzero.
    """
    f_low = _positive_finite_float(f_low, "f_low")
    f_high = _positive_finite_float(f_high, "f_high")
    dt = _positive_finite_float(dt, "dt")
    if f_low >= f_high:
        raise ValueError("bandpass frequencies must satisfy f_low < f_high")
    if f_high >= 0.5 / dt:
        raise ValueError("f_high must be below the temporal Nyquist frequency 0.5 / dt")
    if (
        isinstance(length, (bool, np.bool_))
        or not isinstance(length, (int, np.integer))
        or length < 1
    ):
        raise ValueError("length must be a positive integer")
    length = int(length)

    n = np.arange(length)
    tau = (n - (length - 1) / 2) * dt
    kernel = 2 * f_high * np.sinc(2 * f_high * tau) - 2 * f_low * np.sinc(
        2 * f_low * tau
    )
    kernel *= _numpy_window(window, kernel.size, window_params)
    # NumPy's two Blackman endpoints can retain floating-point roundoff.
    if not np.any(kernel) or (
        length == 2 and window is not None and window.lower() == "blackman"
    ):
        raise ValueError(
            f"The {window} window gives a zero {length}-tap FIR kernel. "
            "Use more taps or a different window."
        )

    f_center = 0.5 * (f_low + f_high)
    response = np.sum(kernel * np.exp(-2j * np.pi * f_center * tau)) * dt
    gain = np.abs(response)
    if gain > 0:
        kernel /= gain
    return kernel


def _bands_are_contiguous(bands: Sequence[tuple[float, float]]) -> bool:
    return all(
        np.isclose(left[1], right[0], rtol=1.0e-12, atol=0.0)
        for left, right in zip(bands, bands[1:])
    )


def _power_complementary_kernels(
    wavelength_bands: Sequence[tuple[float, float]],
    dt: float,
    length: int,
    transition_width: Optional[float],
    *,
    automatic: bool,
) -> tuple[list[np.ndarray], float]:
    """Return an approximately power-complementary linear-phase FIR bank."""
    sample_frequency = 1.0 / dt
    nyquist_frequency = 0.5 * sample_frequency
    frequency_bands = tuple(
        (1.0 / lambda_max, 1.0 / lambda_min)
        for lambda_min, lambda_max in wavelength_bands
    )
    outer_low = frequency_bands[-1][0]
    outer_high = frequency_bands[0][1]
    minimum_bandwidth = min(f_high - f_low for f_low, f_high in frequency_bands)
    width_clamped = False
    if transition_width is None:
        transition_width = 2.0 / (length * dt)
        limit = min(minimum_bandwidth, outer_low, nyquist_frequency - outer_high)
        if automatic and 0.0 < limit <= transition_width:
            transition_width = 0.5 * limit
            width_clamped = True
    half_transition = 0.5 * transition_width
    if outer_low - transition_width <= 0.0:
        raise ValueError("transition_width extends below zero frequency")
    if outer_high + transition_width >= nyquist_frequency:
        raise ValueError(
            "transition_width extends to or above the temporal Nyquist frequency"
        )
    if transition_width >= minimum_bandwidth:
        raise ValueError("transition_width must be smaller than every band width")

    design_point_count = 1 << int(np.ceil(np.log2(max(512, 2 * length))))
    design_frequencies = np.linspace(
        0.0,
        nyquist_frequency,
        design_point_count + 1,
    )
    target_power = np.zeros(
        (len(frequency_bands), design_frequencies.size),
        dtype=float,
    )
    for band_index, (f_low, f_high) in enumerate(frequency_bands):
        inside = (design_frequencies >= f_low) & (design_frequencies <= f_high)
        target_power[band_index, inside] = 1.0

    for band_index in range(len(frequency_bands) - 1):
        boundary = frequency_bands[band_index][0]
        crossover = (design_frequencies >= boundary - half_transition) & (
            design_frequencies <= boundary + half_transition
        )
        coordinate = (
            design_frequencies[crossover] - (boundary - half_transition)
        ) / transition_width
        target_power[band_index, crossover] = np.sin(0.5 * np.pi * coordinate) ** 2
        target_power[band_index + 1, crossover] = np.cos(0.5 * np.pi * coordinate) ** 2

    lower_taper = (design_frequencies >= outer_low - transition_width) & (
        design_frequencies < outer_low
    )
    lower_coordinate = (
        design_frequencies[lower_taper] - (outer_low - transition_width)
    ) / transition_width
    target_power[-1, lower_taper] = np.sin(0.5 * np.pi * lower_coordinate) ** 2

    upper_taper = (design_frequencies > outer_high) & (
        design_frequencies <= outer_high + transition_width
    )
    upper_coordinate = (design_frequencies[upper_taper] - outer_high) / transition_width
    target_power[0, upper_taper] = np.cos(0.5 * np.pi * upper_coordinate) ** 2

    if width_clamped and np.any(target_power.max(axis=1) <= np.finfo(float).eps):
        raise ValueError(
            "A wavelength band is unresolved on the power-complementary FIR "
            "design grid. Increase kernel_length"
        )

    kernels = [
        firwin2(
            length,
            design_frequencies,
            np.sqrt(power),
            nfreqs=design_point_count + 1,
            window=None,
            fs=sample_frequency,
        )
        / dt
        for power in target_power
    ]
    return kernels, transition_width


def temporal_convolve_signal(
    signal: np.ndarray,
    kernel: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Return the full linear convolution of a time signal and temporal kernel.

    Args:
        signal: Time-domain signal. Convolution is applied along axis 0.
        kernel: 1D temporal convolution kernel.
        dt: Time step used to scale the discrete convolution as a Riemann sum.

    Returns:
        All N + K - 1 output samples, preserving the remaining signal axes.
        The time axis must be nonempty. Integer and boolean signals are promoted
        to floating point.
    """
    signal = np.asarray(signal)
    kernel = np.asarray(kernel)
    if signal.ndim == 0 or signal.shape[0] == 0:
        raise ValueError("full convolution requires a nonempty time axis")
    return (
        _temporal_fft_convolve(
            signal,
            kernel,
            output_start=0,
            output_length=signal.shape[0] + kernel.size - 1,
        )
        * dt
    )


def _temporal_fft_convolve(
    signal: np.ndarray,
    kernel: np.ndarray,
    *,
    output_start: int,
    output_length: int,
) -> np.ndarray:
    """Apply bounded-workspace linear convolution and retain a selected interval."""
    signal = np.asarray(signal)
    kernel = np.asarray(kernel)
    if kernel.ndim != 1:
        raise ValueError("kernel must be one-dimensional")
    if kernel.size == 0:
        raise ValueError("kernel must not be empty")
    if signal.ndim == 0:
        raise ValueError("signal must have a time axis")

    sample_count = signal.shape[0]
    output_dtype = (
        signal.dtype
        if np.issubdtype(signal.dtype, np.inexact)
        else np.result_type(signal.dtype, kernel.dtype, np.float64)
    )
    if np.iscomplexobj(kernel) and not np.iscomplexobj(signal):
        output_dtype = np.result_type(output_dtype, np.complex64)
    output = np.empty((output_length,) + signal.shape[1:], dtype=output_dtype)
    if sample_count == 0 or signal.size == 0:
        return output

    full_length = sample_count + kernel.size - 1
    fft_length = next_fast_len(full_length)
    flat_signal = signal.reshape(sample_count, -1)
    flat_output = output.reshape(output_length, -1)

    real_itemsize = np.empty((), dtype=output.dtype).real.dtype.itemsize
    complex_dtype = np.complex64 if real_itemsize <= 4 else np.complex128
    use_real_fft = not np.iscomplexobj(signal) and not np.iscomplexobj(kernel)
    if use_real_fft:
        real_dtype = np.float32 if real_itemsize <= 4 else np.float64
        kernel_spectrum = rfft(
            kernel.astype(real_dtype, copy=False),
            n=fft_length,
        )
    else:
        kernel_spectrum = fft(
            kernel.astype(complex_dtype, copy=False),
            n=fft_length,
        )

    # Bound the padded transform workspace while retaining batched FFTs. For
    # the real path, one half-spectrum plus one real inverse-transform output
    # has the same combined byte count as one full complex spectrum.
    workspace_bytes = 16 * 1024**2
    columns_per_block = max(
        1,
        workspace_bytes // (fft_length * np.dtype(complex_dtype).itemsize),
    )
    stop = output_start + output_length
    for first_column in range(0, flat_signal.shape[1], columns_per_block):
        last_column = min(
            first_column + columns_per_block,
            flat_signal.shape[1],
        )
        transform = rfft if use_real_fft else fft
        spectrum = transform(
            flat_signal[:, first_column:last_column],
            n=fft_length,
            axis=0,
        )
        spectrum *= kernel_spectrum[:, np.newaxis]
        if use_real_fft:
            filtered = irfft(
                spectrum,
                n=fft_length,
                axis=0,
                overwrite_x=True,
            )[output_start:stop]
        else:
            filtered = ifft(
                spectrum,
                axis=0,
                overwrite_x=True,
            )[output_start:stop]
        if not np.issubdtype(output.dtype, np.complexfloating):
            filtered = filtered.real
        flat_output[:, first_column:last_column] = filtered
    return output


def temporal_convolve_signal_transpose(
    signal: np.ndarray,
    kernel: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Apply the exact Hermitian adjoint of `temporal_convolve_signal()`.

    Args:
        signal: Array on the forward convolution's output grid. Axis zero
            contains time samples and must be at least as long as the kernel.
        kernel: Nonempty one-dimensional array used for the forward convolution.
        dt: Time step used to scale the forward convolution.

    Returns:
        Valid convolution with the conjugate-reversed kernel. Its time axis
        has signal.shape[0] - kernel.size + 1 samples. Remaining axes keep
        their original shape. Integer and boolean inputs produce floating-point
        or complex output.
    """
    signal = np.asarray(signal)
    kernel = np.asarray(kernel)
    if kernel.ndim != 1:
        raise ValueError("kernel must be one-dimensional")
    if signal.ndim == 0 or signal.shape[0] == 0 or signal.shape[0] < kernel.size:
        raise ValueError("full transpose requires at least kernel.size time samples")
    return (
        _temporal_fft_convolve(
            signal,
            np.conjugate(kernel[::-1]),
            output_start=kernel.size - 1,
            output_length=signal.shape[0] - kernel.size + 1,
        )
        * dt
    )


class _TemporalFilterCache:
    """Reuse raw-channel FFTs within one evaluation, with a fixed byte budget.

    Args:
        signals: Time samples along the first axis and target channels along the second.
        kernel_length: Number of taps per filter.
        max_cache_bytes: Maximum storage for cached transforms, in bytes.
    """

    def __init__(self, signals, kernel_length, *, max_cache_bytes=64 * 1024**2):
        self.signals = np.asarray(signals)
        self.kernel_length = kernel_length
        self.fft_length = next_fast_len(self.signals.shape[0] + kernel_length - 1)
        self.max_cache_bytes = max_cache_bytes
        self.cache_bytes = 0
        self._signals = {}
        self._kernels = {}

    def convolve(self, kernel, dt, columns=None):
        """Apply a temporal filter to the selected channels.

        Args:
            kernel: One-dimensional array of filter coefficients.
            dt: Time interval between samples, used to scale the convolution.
            columns: Channel indices or slice. The default selects all channels.
        """
        kernel = np.asarray(kernel)
        columns = slice(None) if columns is None else columns
        selected_columns = np.atleast_1d(np.arange(self.signals.shape[1])[columns])
        if (
            kernel.ndim != 1
            or kernel.size != self.kernel_length
            or not self.signals.shape[0]
            or not selected_columns.size
        ):
            return temporal_convolve_signal(
                self.signals[:, selected_columns], kernel, dt
            )
        output_dtype = (
            self.signals.dtype
            if np.issubdtype(self.signals.dtype, np.inexact)
            else np.result_type(self.signals.dtype, kernel.dtype, np.float64)
        )
        if np.iscomplexobj(kernel) and not np.iscomplexobj(self.signals):
            output_dtype = np.result_type(output_dtype, np.complex64)
        real_itemsize = np.empty((), dtype=output_dtype).real.dtype.itemsize
        complex_dtype = np.dtype(np.complex64 if real_itemsize <= 4 else np.complex128)
        use_real = not np.iscomplexobj(self.signals) and not np.iscomplexobj(kernel)
        signal_key = (use_real, complex_dtype.str)
        transform = rfft if use_real else fft
        if signal_key not in self._signals:
            rows = self.fft_length // 2 + 1 if use_real else self.fft_length
            spectrum_dtype = np.result_type(output_dtype, np.complex64)
            required = rows * self.signals.shape[1] * spectrum_dtype.itemsize
            if required > self.max_cache_bytes - self.cache_bytes:
                return temporal_convolve_signal(
                    self.signals[:, selected_columns], kernel, dt
                )
            spectrum = transform(self.signals, n=self.fft_length, axis=0)
            self._signals[signal_key] = spectrum
            self.cache_bytes += spectrum.nbytes
        kernel_bytes = kernel.tobytes()
        kernel_key = (signal_key, kernel.dtype.str, kernel_bytes)
        kernel_spectrum = self._kernels.get(kernel_key)
        if kernel_spectrum is None:
            kernel_dtype = (
                (np.float32 if real_itemsize <= 4 else np.float64)
                if use_real
                else complex_dtype
            )
            kernel_spectrum = transform(
                kernel.astype(kernel_dtype, copy=False), n=self.fft_length
            )
            required = kernel_spectrum.nbytes + len(kernel_bytes)
            if required <= self.max_cache_bytes - self.cache_bytes:
                self._kernels[kernel_key] = kernel_spectrum
                self.cache_bytes += required
        cached_spectrum = self._signals[signal_key]
        columns_per_block = max(
            1, (16 * 1024**2) // (self.fft_length * cached_spectrum.dtype.itemsize)
        )
        output_length = self.signals.shape[0] + kernel.size - 1
        output = np.empty((output_length, selected_columns.size), dtype=output_dtype)
        for first in range(0, selected_columns.size, columns_per_block):
            last = min(first + columns_per_block, selected_columns.size)
            # Advanced indexing copies the cached FFT before in-place multiplication.
            spectrum = cached_spectrum[:, selected_columns[first:last]]
            spectrum *= kernel_spectrum[:, None]
            if use_real:
                filtered = irfft(spectrum, n=self.fft_length, axis=0, overwrite_x=True)
            else:
                filtered = ifft(spectrum, axis=0, overwrite_x=True)
            output[:, first:last] = (
                np.asarray(filtered[:output_length], dtype=output_dtype) * dt
            )
        return output


_Target = Union[FieldTarget, FluxTarget, EigenmodeCoefficientTarget, Near2FarTarget]


def _expand_band_targets(targets, bands):
    """Flatten shared targets or per-band groups in callback order."""
    if isinstance(targets, _Target):
        count = (
            1 if bands is None or isinstance(targets, Near2FarTarget) else len(bands)
        )
        return (targets,) * count, bands
    targets = tuple(targets)
    if not any(isinstance(group, (tuple, list)) for group in targets):
        return targets, bands
    if bands is None or len(bands) == 0 or len(targets) not in (1, len(bands)):
        raise ValueError(
            "Supply one shared target group or one group per wavelength band"
        )
    groups = targets * len(bands) if len(targets) == 1 else targets
    observations, intervals = [], []
    for group, band in zip(groups, bands):
        if not isinstance(group, (tuple, list)) or not group:
            raise ValueError("Each target group must be a nonempty list or tuple")
        if any(isinstance(target, Near2FarTarget) for target in group):
            raise ValueError(
                "Near2FarTarget uses explicit frequencies. Supply it in a flat target list"
            )
        observations.extend(group)
        intervals.extend([band] * len(group))
    return tuple(observations), intervals


class BroadbandTDAObjective:
    """Multi-band time-domain adjoint objective using temporal convolution.

    A single broadband run records the target fields. A joint objective can use
    all filtered target observations to compute one real scalar and its gradient.
    """

    def __init__(
        self,
        *,
        update_design: Optional[Callable[[np.ndarray], None]] = None,
        sim_factory: Optional[Callable[..., mp.Simulation]] = None,
        t_final: Optional[float] = None,
        wavelength_bands: Optional[Sequence[Optional[tuple[float, float]]]] = None,
        kernel_length: Optional[int] = None,
        kernel_window: Optional[str] = "hamming",
        kernel_window_params=None,
        filter_bank: str = "auto",
        transition_width: Optional[float] = None,
        dt: Optional[float] = None,
        resolution: Optional[float] = None,
        objective: Optional[Callable[[tuple, float], object]] = None,
        history_dtype=np.complex128,
        target_history_block_size: Optional[int] = None,
        design: Optional[Union[mp.Block, "DesignRegion"]] = None,
        designs: Optional[Sequence[Union[mp.Block, "DesignRegion"]]] = None,
        simulation: Optional[SimulationSpec] = None,
        targets: Union[_Target, Sequence[_Target], Sequence[Sequence[_Target]]],
        chunk_balancer: Union[
            str,
            AdaptiveAdjointChunkBalancer,
            None,
        ] = "auto",
        sampling_interval: int = 1,
        max_frequency: Optional[float] = None,
        reconstruction_window: Optional[str] = "kaiser",
        reconstruction_window_params=None,
        reconstruction_half_width: int = 64,
    ) -> None:
        """Create a multi-band temporal-convolution adjoint problem.

        Args:
            update_design: Function that writes the flat design vector `x` into
                the Meep design object, usually a `MaterialGrid`.
            sim_factory: Function returning a Meep `Simulation`. It is called
                with no arguments for the forward run and with a source list for
                the adjoint run. Arbitrary factories use ordinary Cartesian
                `mp.Source` injection and do not support cylindrical gradient
                evaluation.
            t_final: Positive finite physical forward recording duration, in
                units of a/c. No filter tail is added to the FDTD run. The
                duration must independently capture the physical response.
                Sparse-history alignment may extend it to the next stored time
                step.
            wavelength_bands: Wavelength intervals `(lambda_min, lambda_max)`,
                in units of a. Each interval defines one bandpass
                temporal-convolution kernel. Mixed target lists require one
                entry per target, with `None` for each `Near2FarTarget`.
            kernel_length: FIR length K, the positive integer number of time
                samples in each bandpass kernel. The default is 2001.
            kernel_window: NumPy window used to taper each temporal-convolution
                bandpass kernel. Supported values are `rectangular`/`None`,
                `hamming`, `hann`, `blackman`, `bartlett`, and `kaiser`.
                The names `none`, `boxcar`, and `hanning` are accepted aliases. This
                setting applies only to `filter_bank="independent"`.
            kernel_window_params: Optional parameters for `kernel_window`.
                Only `kaiser` uses this, with
                `{"beta": value}`. This setting applies only to
                `filter_bank="independent"`.
            filter_bank: The default `"auto"` chooses a power-complementary bank
                for at least two contiguous distinct bands, an odd kernel length
                greater than one and the default window settings. Other inputs use
                independent per-band windowed-sinc filters. `"independent"`
                explicitly selects those filters.
                `"power_complementary"` constructs coordinated complementary
                target responses and fits each FIR on a shared frequency grid
                for ordered, contiguous bands.
            transition_width: Total frequency width of each crossover in a
                power-complementary bank, in units of c/a. The outer tapers use
                the same width outside the requested band union. `None` selects
                `2 / (kernel_length * dt)`. If that width does not fit with
                `filter_bank="auto"`, half the smallest band width, DC clearance,
                or Nyquist clearance is used. If the FIR design grid then cannot
                resolve a band, an error asks for a larger `kernel_length`.
                Independent filters reject this setting.
            dt: Optional expected time step. The created simulation's
                `fields.dt` is authoritative. When supplied, `dt` must
                match it.
            resolution: Meep resolution used with the simulation's Courant
                factor to infer a fallback time step when `dt` is omitted and
                the created simulation does not expose `fields.dt`.
            objective: Optional function `objective(observations, dt)` returning one
                scalar. A complex scalar contributes its real part to the value
                and gradient. A nonzero imaginary part triggers one warning.
                A multi-component field target contributes a tuple of arrays in
                component order.
                Each temporal observation is computed from the N recorded monitor
                samples after full convolution with a K-sample FIR kernel. Field
                targets with only electric or only magnetic components have
                N + K - 1 time samples. Flux, eigenmode-coefficient, and mixed
                E/H field targets center H onto the E time grid and have
                N + K - 2.
                Use autograd.numpy for differentiable operations. By default
                the built-in target objectives are summed.
            history_dtype: Real or complex floating dtype requested for
                temporary field histories. Its real counterpart is used
                automatically when Meep initializes real forward fields.
                Complex forward fields require a complex dtype.
            target_history_block_size: Optional positive spatial-column block
                size for the MPI-distributed built-in target-history path. The
                path applies only to direct `SimulationSpec` runs of Cartesian
                simulations without symmetries, with the default objective and
                only single-component regional targets or only flux targets.
                Each rank then stores its local monitor channels. Chunk-boundary
                channels and mixed-owner flux channels are replicated. Other
                temporal-target configurations ignore the setting and store full
                monitor-channel histories, except that direct `SimulationSpec`
                runs whose temporal targets are all eigenmode-coefficient
                targets store two E/H projection histories per target.
                `last_target_history_mode` reports `"distributed"` or
                `"full_history"`. Near-to-far-only target lists reject the
                setting.
            design: A Meep `Block` or adjoint `DesignRegion` backed by a
                `MaterialGrid`. It supplies the default weight update and is
                required for a single-region gradient.
            designs: Independent design regions, in the order of the concatenated
                design vector. Supply either design or designs.
            simulation: Optional `SimulationSpec` bundle. When supplied, it
                fills `sim_factory` and `resolution` unless those are
                explicitly supplied. The built-in `make` reuses the forward
                simulation for the adjoint when all geometry materials are
                Meep `Medium` or `MaterialGrid` objects. Custom factories create
                separate simulations. Near-to-far gradients use the built-in
                builder's fixed forward mesh, including spatial material functions.
                The direct `make` path uses exact indexed injection for
                field samples. It is required for cylindrical gradients and supplies
                the one forward angular mode `m` shared by all wavelength
                bands.
            targets: One temporal target shared by all wavelength bands, or
                a sequence assigning one target to each band. Use `(ports,)`
                to observe one group of ports in every band or supply a group
                per band. Each target defines its positions and field components.
                Callback entries follow band order, then target order.
                `Near2FarTarget` entries may be interleaved. Their callbacks
                receive complex fields shaped `(points, frequencies, components)`
                in the requested order, with all six components by default.
                Regional target histories use time as the first axis and the
                configured `sample_shape` as the remaining axes. Flux
                targets expose a real signed-power history with one fewer time
                sample because magnetic fields are centered onto the
                electric-field time grid. Flux gradients combine electric and
                Yee-aligned magnetic sources in one adjoint run.
                Eigenmode targets expose a complex time-domain coefficient
                obtained from a fixed, power-normalized reference mode and use
                the same combined-adjoint structure.
            chunk_balancer: `"auto"` enables source-safe Meep-native adaptive
                balancing for a direct `SimulationSpec` whose `chunk_layout`
                is unset. `None` opts out, and an
                `AdaptiveAdjointChunkBalancer` supplies custom settings.
                Mirrors and near-to-far targets disable automatic balancing
                and reject explicit adaptive balancing.
                Calibration uses three to eight gradient evaluations and retains
                the best measured layout.
            sampling_interval: Sampling stride M, the number of Meep time steps
                between stored design-grid forward-field samples. Point monitors,
                temporal filters, and adjoint gradient accumulation remain
                full rate.
                Values above one may extend the forward run by less than one
                sparse interval to align its closing sample.
            max_frequency: Upper frequency bound (c/a) covering significant
                design-region field content. It must cover the highest band
                frequency and every near-to-far target frequency. Sets the stride
                by the Nyquist criterion and cannot be combined with
                `sampling_interval > 1`.
            reconstruction_window: Window applied to the finite sinc used to
                reconstruct sparse forward fields. Supported values are
                `rectangular`/`None`, `hamming`, `hann`, `blackman`,
                `bartlett`, and `kaiser`. The names `none`, `boxcar`, and `hanning` are
                accepted aliases.
            reconstruction_window_params: Optional reconstruction-window
                parameters. Only `kaiser` accepts `{"beta": value}`. The default beta is 6.
            reconstruction_half_width: Reconstruction half-width L, the number of
                sparse samples on each side of the reconstructed time step.
                Default is 64.
        """
        if objective is not None and not callable(objective):
            raise TypeError("objective must be callable")
        self.objective = objective
        self._warned_complex_objective = False
        self._warned_pml_target = False
        self._near2far_objective = None
        self._near2far_targets = ()
        if wavelength_bands is not None:
            wavelength_bands = tuple(wavelength_bands)
            if not wavelength_bands:
                raise ValueError("wavelength_bands must not be empty")
        targets, wavelength_bands = _expand_band_targets(targets, wavelength_bands)
        if not targets:
            raise ValueError("targets must not be empty")
        simulation = _spec_for_factory(simulation, sim_factory)
        region_simulation = (
            simulation
            if simulation is not None
            else getattr(sim_factory, "__self__", None)
        )
        resolved = {}
        for target in targets:
            if id(target) not in resolved:
                resolved[id(target)] = _resolve_target_region(
                    target, region_simulation, resolution
                )
        targets = tuple(resolved[id(target)] for target in targets)
        if all(isinstance(target, Near2FarTarget) for target in targets):
            if any(
                value is not None
                for value in (
                    wavelength_bands,
                    kernel_length,
                    transition_width,
                    kernel_window_params,
                    target_history_block_size,
                )
            ) or (
                filter_bank not in ("auto", "independent") or kernel_window != "hamming"
            ):
                raise ValueError(
                    "Near2FarTarget-only objectives use discrete frequencies. "
                    "The options wavelength_bands, FIR filter settings, and "
                    "target_history_block_size do not apply"
                )
            from .tda_objective import TDAObjective

            core = TDAObjective(
                update_design=update_design,
                sim_factory=sim_factory,
                t_final=t_final,
                design=design,
                designs=designs,
                simulation=simulation,
                target=targets[0],
                dt=dt,
                resolution=resolution,
                history_dtype=history_dtype,
                chunk_balancer=chunk_balancer,
                sampling_interval=sampling_interval,
                max_frequency=max_frequency,
                reconstruction_window=reconstruction_window,
                reconstruction_window_params=reconstruction_window_params,
                reconstruction_half_width=reconstruction_half_width,
            )
            self._near2far_objective = core
            self.targets = targets
            self.target_spatial_weights = (None,) * len(targets)
            self._design = core._design
            self.design, self.designs = core.design, core.designs
            self.gradient_components = core.gradient_components
            self.chunk_balancer = core.chunk_balancer
            self._simulation_spec = simulation
            self.update_design = core.update_design
            self._explicit_dt = None if dt is None else float(dt)
            for name in _NEAR2FAR_SAMPLING_ATTRIBUTES:
                setattr(self, name, getattr(core, name))
            self.last_far_fields = None
            self.last_total_fom = None
            self.last_sampling_interval = None
            self.last_actual_time = None
            return

        if any(isinstance(target, Near2FarTarget) for target in targets):
            self.targets = targets
            self._near2far_indices = tuple(
                i
                for i, target in enumerate(targets)
                if isinstance(target, Near2FarTarget)
            )
            self._temporal_indices = tuple(
                i
                for i, target in enumerate(targets)
                if not isinstance(target, Near2FarTarget)
            )
            self._near2far_targets = tuple(targets[i] for i in self._near2far_indices)
            if not isinstance(simulation, SimulationSpec) or (
                sim_factory is not None and sim_factory != simulation.make
            ):
                raise ValueError(
                    "Near2FarTarget requires direct simulation=SimulationSpec(...)"
                )
            if chunk_balancer == "auto":
                chunk_balancer = None
            if chunk_balancer is not None:
                raise ValueError(
                    "Near2FarTarget does not support adaptive chunk balancing"
                )
            if (
                wavelength_bands is None
                or len(wavelength_bands) != len(targets)
                or any(wavelength_bands[i] is not None for i in self._near2far_indices)
            ):
                raise ValueError(
                    "mixed wavelength_bands must match targets with None for Near2FarTarget"
                )
            wavelength_bands = [wavelength_bands[i] for i in self._temporal_indices]
            targets = tuple(targets[i] for i in self._temporal_indices)
            self.last_far_fields = None
            self.last_actual_time = None

        uses_simulation_spec = simulation is not None and (
            sim_factory is None or sim_factory == simulation.make
        )
        uses_concrete_simulation_spec = uses_simulation_spec and isinstance(
            simulation,
            SimulationSpec,
        )
        resolved_designs = _resolve_designs(design, designs, simulation, sim_factory)
        design = (
            _DesignCollection(resolved_designs)
            if len(resolved_designs) > 1
            else next(iter(resolved_designs), None)
        )
        if design is not None and update_design is None:
            update_design = design.update_weights
        if simulation is not None:
            sim_factory = sim_factory if sim_factory is not None else simulation.make
            resolution = resolution if resolution is not None else simulation.resolution
        if dt is not None:
            dt = _positive_finite_float(dt, "dt")
        if resolution is not None:
            resolution = _positive_finite_float(resolution, "resolution")
        is_cylindrical = (
            _is_cylindrical_simulation(simulation)
            if simulation is not None
            else bool(getattr(design, "is_cylindrical", False))
        )
        has_coordinate_system_metadata = simulation is not None or design is not None
        if wavelength_bands is not None:
            wavelength_bands = _validate_wavelength_bands(wavelength_bands)
            if len(targets) != len(wavelength_bands):
                raise ValueError("targets must match the number of wavelength bands")
        if any(
            not isinstance(
                target, (FieldTarget, FluxTarget, EigenmodeCoefficientTarget)
            )
            for target in targets
        ):
            raise TypeError(
                "targets must contain FieldTarget, FluxTarget, or EigenmodeCoefficientTarget"
            )
        target_is_regional = tuple(
            isinstance(target, FieldTarget) and not target.is_point
            for target in targets
        )
        target_is_flux = tuple(isinstance(target, FluxTarget) for target in targets)
        target_is_eigenmode = tuple(
            isinstance(target, EigenmodeCoefficientTarget) for target in targets
        )
        has_regional_targets = any(target_is_regional)
        has_flux_targets = any(target_is_flux)
        has_eigenmode_targets = any(target_is_eigenmode)
        target_positions = tuple(
            (
                (target.positions,)
                if isinstance(target, FieldTarget) and target.is_point
                else target.positions
            )
            for target in targets
        )
        target_sample_shapes = tuple(
            target.sample_shape if regional else ()
            for target, regional in zip(targets, target_is_regional)
        )
        target_normals = tuple(
            (
                target.normal
                if isinstance(target, (FluxTarget, EigenmodeCoefficientTarget))
                else None
            )
            for target in targets
        )
        target_spatial_weights = tuple(
            (
                (1.0,)
                if isinstance(target, FieldTarget) and target.is_point
                else target.spatial_weights
            )
            for target in targets
        )
        if is_cylindrical:
            for target in targets:
                if isinstance(target, (FluxTarget, EigenmodeCoefficientTarget)):
                    _validate_cylindrical_surface(
                        target.positions, target.normal, target.spatial_weights
                    )
        target_components = tuple(
            target.component if isinstance(target, FieldTarget) else None
            for target in targets
        )
        missing = [
            name
            for name, value in (
                ("sim_factory", sim_factory),
                ("t_final", t_final),
                ("wavelength_bands", wavelength_bands),
            )
            if value is None
        ]
        if missing:
            raise ValueError(
                "BroadbandTDAObjective missing required inputs: " + ", ".join(missing)
            )
        t_final = _positive_finite_float(t_final, "t_final")
        if kernel_length is None:
            kernel_length = _DEFAULT_KERNEL_LENGTH
        if (
            isinstance(kernel_length, (bool, np.bool_))
            or not isinstance(kernel_length, (int, np.integer))
            or kernel_length < 1
        ):
            raise ValueError("kernel_length must be a positive integer")
        kernel_length = int(kernel_length)
        if not isinstance(filter_bank, str) or filter_bank not in (
            "auto",
            "independent",
            "power_complementary",
        ):
            raise ValueError(
                "filter_bank must be 'auto', 'independent', or 'power_complementary'"
            )
        if transition_width is not None:
            if isinstance(transition_width, (bool, np.bool_)):
                raise ValueError("transition_width must be a positive finite number")
            transition_width = _positive_finite_float(
                transition_width,
                "transition_width",
            )
        self._filter_bands = tuple(dict.fromkeys(wavelength_bands))
        self._automatic_filter_bank = filter_bank == "auto"
        if self._automatic_filter_bank:
            ordered = tuple(sorted(self._filter_bands))
            if (
                len(ordered) >= 2
                and kernel_length > 1
                and kernel_length % 2
                and kernel_window == "hamming"
                and not kernel_window_params
                and _bands_are_contiguous(ordered)
            ):
                self._filter_bands = ordered
                filter_bank = "power_complementary"
            else:
                filter_bank = "independent"
        if filter_bank == "independent" and transition_width is not None:
            raise ValueError(
                "transition_width requires filter_bank='power_complementary'"
            )
        if filter_bank == "power_complementary":
            if len(self._filter_bands) < 2:
                raise ValueError(
                    "power_complementary filter_bank requires at least two bands"
                )
            if not _bands_are_contiguous(self._filter_bands):
                raise ValueError(
                    "power_complementary wavelength bands must be ordered and contiguous"
                )
            if kernel_length % 2 == 0:
                raise ValueError(
                    "power_complementary filter_bank requires an odd kernel_length"
                )
            if kernel_window not in (None, "hamming") or kernel_window_params:
                raise ValueError(
                    "kernel_window and kernel_window_params do not apply to "
                    "the power_complementary filter_bank"
                )
        wavelength_bands = list(wavelength_bands)
        if (
            isinstance(sampling_interval, (bool, np.bool_))
            or not isinstance(sampling_interval, (int, np.integer))
            or sampling_interval < 1
        ):
            raise ValueError("sampling_interval must be a positive integer")
        sampling_interval = int(sampling_interval)
        if target_history_block_size is not None:
            if (
                isinstance(target_history_block_size, (bool, np.bool_))
                or not isinstance(
                    target_history_block_size,
                    (int, np.integer),
                )
                or target_history_block_size < 1
            ):
                raise ValueError(
                    "target_history_block_size must be a positive integer or None"
                )
            target_history_block_size = int(target_history_block_size)
        if max_frequency is not None:
            max_frequency = _positive_finite_float(
                max_frequency,
                "max_frequency",
            )
            if sampling_interval != 1:
                raise ValueError(
                    "max_frequency cannot be combined with sampling_interval > 1"
                )
            highest_band_frequency = max(
                (1.0 / float(lambda_min) for lambda_min, _ in wavelength_bands),
                default=None,
            )
            if (
                highest_band_frequency is not None
                and max_frequency < highest_band_frequency
            ):
                raise ValueError(
                    "max_frequency must be at least "
                    f"{highest_band_frequency:g} to cover the highest "
                    "wavelength-band frequency"
                )
            if self._near2far_targets and max_frequency < max(
                f for target in self._near2far_targets for f in target.frequencies
            ):
                raise ValueError(
                    "max_frequency must cover every near-to-far target frequency"
                )
        (
            reconstruction_window,
            reconstruction_window_params,
            reconstruction_half_width,
        ) = _validate_reconstruction_settings(
            reconstruction_window,
            reconstruction_window_params,
            reconstruction_half_width,
        )
        if isinstance(chunk_balancer, str):
            if chunk_balancer != "auto":
                raise ValueError(
                    "chunk_balancer must be 'auto', None, or an adaptive balancer"
                )
            chunk_balancer = (
                AdaptiveAdjointChunkBalancer()
                if (
                    uses_concrete_simulation_spec
                    and simulation.chunk_layout is None
                    and not simulation.symmetries
                )
                else None
            )
        if chunk_balancer is not None and getattr(simulation, "symmetries", ()):
            raise ValueError(
                "Mirror simulations do not support adaptive chunk balancing"
            )
        if chunk_balancer is not None and not uses_simulation_spec:
            raise ValueError("adaptive chunk balancing requires SimulationSpec.make")

        self.update_design = update_design
        self.sim_factory = sim_factory
        self._run_spec = copy(simulation) if chunk_balancer is not None else simulation
        self._run_factory = (
            self._run_spec.make if chunk_balancer is not None else sim_factory
        )
        self.t_final = t_final
        self._explicit_dt = None if dt is None else float(dt)
        self.resolution = resolution
        self._fallback_courant = (
            float(getattr(simulation, "courant", 0.5))
            if simulation is not None
            else 0.5
        )
        self.sampling_interval = sampling_interval
        self.max_frequency = max_frequency
        self.last_sampling_interval = None
        self.reconstruction_window = reconstruction_window
        self.reconstruction_window_params = reconstruction_window_params
        self.reconstruction_half_width = reconstruction_half_width
        self.kernel_length = kernel_length
        self.filter_bank = filter_bank
        self.transition_width = transition_width
        self.wavelength_bands = wavelength_bands
        self.monitor_positions = [
            positions[0] if len(positions) == 1 else positions
            for positions in target_positions
        ]
        self.target_components = tuple(target_components)
        self._has_regional_targets = has_regional_targets
        self._has_flux_targets = has_flux_targets
        self._has_eigenmode_targets = has_eigenmode_targets
        self._regional_target_mask = tuple(target_is_regional)
        self._flux_target_mask = tuple(target_is_flux)
        self._eigenmode_target_mask = tuple(target_is_eigenmode)
        self._mixed_surface_target_mask = tuple(
            flux or eigenmode
            for flux, eigenmode in zip(
                self._flux_target_mask,
                self._eigenmode_target_mask,
            )
        )
        self._temporal_targets = targets
        self._reference_mode_fields = tuple(None for _ in self.monitor_positions)
        self.target_normals = tuple(target_normals)
        self.target_positions = tuple(
            tuple(positions) for positions in target_positions
        )
        self.target_sample_shapes = tuple(target_sample_shapes)
        self._temporal_spatial_weights = tuple(
            np.asarray(spatial_weights, dtype=float).reshape(weight_shape)
            for spatial_weights, weight_shape in zip(
                target_spatial_weights,
                (
                    (
                        (len(positions),)
                        if is_flux or is_eigenmode
                        else (sample_shape if sample_shape else (1,))
                    )
                    for (
                        positions,
                        sample_shape,
                        is_flux,
                        is_eigenmode,
                    ) in zip(
                        self.target_positions,
                        self.target_sample_shapes,
                        self._flux_target_mask,
                        self._eigenmode_target_mask,
                    )
                ),
            )
        )
        if self._near2far_targets:
            by_target = dict(
                zip(self._temporal_indices, self._temporal_spatial_weights)
            )
            self.target_spatial_weights = tuple(
                by_target.get(i) for i in range(len(self.targets))
            )
        else:
            self.target_spatial_weights = self._temporal_spatial_weights
        self._design = design
        self.designs = tuple(item.region for item in resolved_designs)
        self.design = self.designs[0] if len(self.designs) == 1 else None
        self._simulation_spec = simulation
        self._configured_simulation_m = (
            int(simulation.m) if uses_simulation_spec else None
        )
        self._is_cylindrical = is_cylindrical
        self._has_coordinate_system_metadata = has_coordinate_system_metadata
        self._inferred_is_cylindrical = None
        self._configure_target_channel_layout(
            coordinates_known=has_coordinate_system_metadata
        )
        self.component = (
            self.target_components[0] if len(set(self.target_components)) == 1 else None
        )
        self.kernel_window = kernel_window
        self.kernel_window_params = dict(kernel_window_params or {})
        self.history_dtype = history_dtype
        self.target_history_block_size = target_history_block_size
        self.chunk_balancer = chunk_balancer
        self._uses_simulation_spec = uses_simulation_spec
        self._uses_concrete_simulation_spec = uses_concrete_simulation_spec
        if (
            (self._has_flux_targets or self._has_eigenmode_targets)
            and not self._is_cylindrical
            and design is not None
            and design.dimensions == 2
            and any(
                abs(float(normal.z)) > 0.0
                for normal, is_surface in zip(
                    self.target_normals,
                    self._mixed_surface_target_mask,
                )
                if is_surface
            )
        ):
            raise ValueError(
                "2D flux and eigenmode target normals must lie in the x-y plane"
            )
        self.last_chunk_balance = None
        self.last_source_boundary_decision = None

        self.dt = None
        self.filter_time = None
        self.run_time = None
        self.resolved_transition_width = None
        self.kernels = []
        if dt is not None or resolution is not None:
            self._configure_time_grid(
                self._resolve_dt(
                    dt,
                    resolution,
                    courant=self._fallback_courant,
                )
            )
        self.last_total_fom = None
        self.last_target_history_mode = None
        self.last_target_history_layout = None

    def _configure_target_channel_layout(self, *, coordinates_known=True) -> None:
        """Build raw target channels and their deduplicated monitors."""
        target_slices = []
        flat_target_positions = []
        flat_target_components = []
        sample_target_indices = []
        target_component_slices = []
        sample_offset = 0
        for target_index, (
            positions,
            target_component,
            is_flux_target,
            is_eigenmode_target,
        ) in enumerate(
            zip(
                self.target_positions,
                self.target_components,
                self._flux_target_mask,
                self._eigenmode_target_mask,
            )
        ):
            component_slices = {}
            target_start = sample_offset
            if is_flux_target or is_eigenmode_target:
                target = self._temporal_targets[target_index]
                selected = target._selected_components
                if is_eigenmode_target:
                    raw_components = (
                        selected
                        if selected is not None and not coordinates_known
                        else target._field_components(cylindrical=self._is_cylindrical)
                    )
                else:
                    cylindrical = self._is_cylindrical
                    if not coordinates_known and selected is not None:
                        # The factory's runtime coordinates resolve ambiguous Ez and Hz.
                        cylindrical = any(
                            c in (mp.Er, mp.Ep, mp.Hr, mp.Hp) for c in selected
                        )
                    raw_components = tuple(
                        c
                        for pair in target._component_pairs(cylindrical=cylindrical)
                        for c in pair[:2]
                    )
            else:
                raw_components = (
                    target_component
                    if isinstance(target_component, tuple)
                    else (target_component,)
                )
            for raw_component in raw_components:
                component_start = sample_offset
                flat_target_positions.extend(positions)
                flat_target_components.extend([raw_component] * len(positions))
                sample_target_indices.extend([target_index] * len(positions))
                sample_offset += len(positions)
                component_slices[raw_component] = slice(
                    component_start,
                    sample_offset,
                )
            target_slices.append(slice(target_start, sample_offset))
            target_component_slices.append(component_slices)
        self._target_slices = tuple(target_slices)
        self._target_component_slices = tuple(target_component_slices)
        self._flat_target_positions = tuple(flat_target_positions)
        self._flat_target_components = tuple(flat_target_components)
        self._sample_target_indices = tuple(sample_target_indices)

        flat_to_monitor_indices = np.empty(
            len(self._flat_target_positions),
            dtype=np.intp,
        )
        monitor_key_to_index = {}
        monitor_target_positions = []
        monitor_target_components = []
        monitor_sample_target_indices = []
        for sample_index, (
            position,
            target_component,
            target_index,
        ) in enumerate(
            zip(
                self._flat_target_positions,
                self._flat_target_components,
                self._sample_target_indices,
            )
        ):
            if self._flux_target_mask[target_index]:
                key = (
                    int(target_component),
                    float(position.x),
                    float(position.y),
                    float(position.z),
                )
            elif self._regional_target_mask[target_index] or isinstance(
                self.target_components[target_index], tuple
            ):
                key = (
                    "regional" if self._regional_target_mask[target_index] else "point",
                    int(target_component),
                    float(position.x),
                    float(position.y),
                    float(position.z),
                )
            else:
                key = ("logical", sample_index)
            monitor_index = monitor_key_to_index.get(key)
            if monitor_index is None:
                monitor_index = len(monitor_target_positions)
                monitor_key_to_index[key] = monitor_index
                monitor_target_positions.append(position)
                monitor_target_components.append(target_component)
                monitor_sample_target_indices.append(target_index)
            flat_to_monitor_indices[sample_index] = monitor_index
        self._flat_to_monitor_indices = flat_to_monitor_indices
        self._target_monitor_indices = tuple(
            flat_to_monitor_indices[target_slice]
            for target_slice in self._target_slices
        )
        self._monitor_target_positions = tuple(monitor_target_positions)
        self._monitor_target_components = tuple(monitor_target_components)
        self._monitor_sample_target_indices = tuple(monitor_sample_target_indices)
        if self._is_cylindrical or not self._has_coordinate_system_metadata:
            # A shared field sample is required if any target gives it nonzero weight.
            self._monitor_has_weight = np.zeros(
                len(monitor_target_positions), dtype=bool
            )
            for slices, weights in zip(
                target_component_slices, self._temporal_spatial_weights
            ):
                for columns in slices.values():
                    np.logical_or.at(
                        self._monitor_has_weight,
                        flat_to_monitor_indices[columns],
                        weights.ravel() != 0.0,
                    )
        self._uses_deduplicated_monitors = len(self._monitor_target_positions) < len(
            self._flat_target_positions
        )

        if self._design is not None:
            gradient_components = []
            for target_component in self._flat_target_components:
                for gradient_component in _electric_components(
                    target_component,
                    self._design.dimensions,
                    cylindrical=self._is_cylindrical,
                    m=getattr(self._simulation_spec, "m", 0),
                ):
                    if gradient_component not in gradient_components:
                        gradient_components.append(gradient_component)
            self.gradient_components = tuple(gradient_components)
        else:
            self.gradient_components = ()

        if (
            self._design is not None
            and self._simulation_spec is not None
            and (
                self._near2far_targets
                or _requires_all_material_components(
                    self._simulation_spec, self._design
                )
            )
        ):
            self.gradient_components = (
                (mp.Er, mp.Ep, mp.Ez) if self._is_cylindrical else (mp.Ex, mp.Ey, mp.Ez)
            )

        monitor_groups = {}
        for monitor_index, target_component in enumerate(
            self._monitor_target_components
        ):
            monitor_groups.setdefault(target_component, []).append(monitor_index)
        self._monitor_groups = tuple(
            (target_component, tuple(target_indices))
            for target_component, target_indices in monitor_groups.items()
        )

    def _resolve_runtime_surface_coordinate_system(
        self,
        is_cylindrical: bool,
    ) -> None:
        """Infer a plain factory's surface channel layout from its simulation."""
        if not (self._has_flux_targets or self._has_eigenmode_targets):
            return
        if self._has_coordinate_system_metadata:
            if is_cylindrical != self._is_cylindrical:
                raise ValueError(
                    "target coordinate system does not match the forward simulation"
                )
            return
        if (
            self._inferred_is_cylindrical is not None
            and is_cylindrical != self._inferred_is_cylindrical
        ):
            raise ValueError(
                "target coordinate system does not match the forward simulation"
            )
        if is_cylindrical:
            for normal, positions, spatial_weights, is_surface in zip(
                self.target_normals,
                self.target_positions,
                self._temporal_spatial_weights,
                self._mixed_surface_target_mask,
            ):
                if is_surface:
                    _validate_cylindrical_surface(
                        positions,
                        normal,
                        spatial_weights,
                    )
        if self._inferred_is_cylindrical is None:
            self._is_cylindrical = is_cylindrical
            self._configure_target_channel_layout()
            self._inferred_is_cylindrical = is_cylindrical

    def _configure_time_grid(self, dt: float) -> None:
        configured_dt = _positive_finite_float(dt, "dt")
        if self.filter_bank == "power_complementary":
            kernels, self.resolved_transition_width = _power_complementary_kernels(
                self._filter_bands,
                configured_dt,
                self.kernel_length,
                self.transition_width,
                automatic=self._automatic_filter_bank,
            )
        else:
            kernels = []
            for lam_min, lam_max in self._filter_bands:
                f_low = 1 / lam_max
                f_high = 1 / lam_min
                kernels.append(
                    bandpass_kernel(
                        f_low,
                        f_high,
                        configured_dt,
                        self.kernel_length,
                        window=self.kernel_window,
                        window_params=self.kernel_window_params,
                    )
                )
            self.resolved_transition_width = None
        if self._filter_bands != tuple(self.wavelength_bands):
            by_band = dict(zip(self._filter_bands, kernels))
            # Copy shared kernels so each observation owns its array. Every kernel is
            # rebuilt when the time grid is reconfigured, that is, when dt changes.
            kernels = [by_band[band].copy() for band in self.wavelength_bands]
        self.dt = configured_dt
        self.filter_time = self.kernel_length * configured_dt
        self.run_time = self.t_final
        self.kernels = kernels

    def _resolve_sampling_interval(self, dt: float) -> int:
        if self.max_frequency is None:
            return self.sampling_interval
        return nyquist_sampling_interval(self.max_frequency, dt)

    @staticmethod
    def _resolve_dt(
        dt: Optional[float],
        resolution: Optional[float],
        *,
        courant: float = 0.5,
    ) -> float:
        if dt is not None:
            return _positive_finite_float(dt, "dt")
        if resolution is not None:
            resolution = _positive_finite_float(resolution, "resolution")
            courant = _positive_finite_float(courant, "courant")
            return courant / resolution
        raise ValueError("BroadbandTDAObjective requires dt or resolution")

    def _sync_near2far_sampling(self):
        core = self._near2far_objective
        for name in _NEAR2FAR_SAMPLING_ATTRIBUTES:
            setattr(core, name, getattr(self, name))
        return core

    def time_step(self, sim: mp.Simulation) -> float:
        """Return the time step used by TAMA sampling.

        Args:
            sim: Forward Meep simulation created by `sim_factory`.

        Returns:
            The initialized Meep time step when available, otherwise explicit
            `dt` when supplied, otherwise `Courant / resolution`.
        """
        if self._near2far_objective is not None:
            return self._sync_near2far_sampling().time_step(sim)
        sim_dt = _simulation_time_step(sim, self._explicit_dt)
        if sim_dt is not None:
            return sim_dt
        resolution = (
            self.resolution
            if self.resolution is not None
            else getattr(sim, "resolution", None)
        )
        if resolution is None:
            raise ValueError(
                "BroadbandTDAObjective requires dt, resolution, or a Simulation "
                "with a resolution attribute"
            )
        courant = float(getattr(sim, "Courant", self._fallback_courant))
        return self._resolve_dt(None, resolution, courant=courant)

    def _raw_target_history(
        self,
        flat_histories: np.ndarray,
        target_index: int,
    ) -> np.ndarray:
        """Return one target's flat raw monitor channels."""
        return np.asarray(flat_histories)[:, self._target_slices[target_index]]

    def _target_component_histories(
        self,
        flat_histories: np.ndarray,
        target_index: int,
    ):
        """Return one target's raw histories keyed by Meep component."""
        return self._target_component_histories_from_raw(
            self._raw_target_history(flat_histories, target_index),
            target_index,
        )

    def _target_component_histories_from_raw(
        self,
        raw_history: np.ndarray,
        target_index: int,
    ):
        """Return one target-local raw history keyed by Meep component."""
        values = np.asarray(raw_history)
        target_start = self._target_slices[target_index].start
        return {
            component: values[
                :,
                slice(
                    component_slice.start - target_start,
                    component_slice.stop - target_start,
                ),
            ]
            for component, component_slice in (
                self._target_component_slices[target_index].items()
            )
        }

    def _target_history_from_raw(
        self,
        raw_history: np.ndarray,
        target_index: int,
    ) -> np.ndarray:
        """Return one target's public history from target-local channels."""
        values = np.asarray(raw_history)
        components = self.target_components[target_index]
        if isinstance(components, tuple):
            # Position varies fastest in the monitor buffer. Present each
            # component to callbacks with the target's complete spatial shape.
            sample_shape = self.target_sample_shapes[target_index]
            shape = (values.shape[0], len(components), *sample_shape)
            return np.moveaxis(values.reshape(shape), 1, -1)
        component_histories = self._target_component_histories_from_raw(
            values,
            target_index,
        )
        if self._eigenmode_target_mask[target_index]:
            mode_fields = self._reference_mode_fields[target_index]
            if mode_fields is None:
                raise RuntimeError(
                    "EigenmodeCoefficientTarget reference mode is not initialized"
                )
            return coefficient_history(
                component_histories,
                mode_fields,
                self.target_normals[target_index],
                self._temporal_spatial_weights[target_index],
                cylindrical=self._is_cylindrical,
                components=self._temporal_targets[target_index]._selected_components,
            )
        if self._flux_target_mask[target_index]:
            return power_history(
                component_histories,
                self.target_normals[target_index],
                self._temporal_spatial_weights[target_index],
                cylindrical=self._is_cylindrical,
            )

        sample_shape = self.target_sample_shapes[target_index]
        if not sample_shape:
            return values[:, 0]
        return values.reshape((values.shape[0],) + sample_shape)

    def _distributed_target_transform(
        self,
        signals: np.ndarray,
        transform,
        *,
        output_time_count: Optional[int] = None,
    ) -> np.ndarray:
        """Evaluate one potentially spatial transform per wavelength band."""
        signals = np.asarray(signals)
        expected_width = len(self._flat_target_positions)
        if signals.ndim != 2 or signals.shape[1] != expected_width:
            raise ValueError(
                "regional monitor histories must have shape "
                "(n_time, total_target_points)"
            )
        nproc = mp.count_processors()
        if output_time_count is None:
            output_time_count = signals.shape[0]
        requires_complex = bool(
            np.iscomplexobj(signals) and np.any(signals.imag != 0.0)
        )
        local = np.zeros(
            (output_time_count, signals.shape[1]),
            dtype=np.complex128 if requires_complex else np.float64,
        )
        transform_error = None
        try:
            for target_index in range(
                mp.my_rank() if nproc > 1 else 0,
                len(self._target_slices),
                nproc if nproc > 1 else 1,
            ):
                transformed = np.asarray(transform(target_index))
                expected_shape = (
                    output_time_count,
                    self._target_slices[target_index].stop
                    - self._target_slices[target_index].start,
                )
                if transformed.shape != expected_shape:
                    raise ValueError(
                        "target transform must match the requested target shape"
                    )
                transformed_is_complex = bool(
                    np.iscomplexobj(transformed) and np.any(transformed.imag != 0.0)
                )
                if transformed_is_complex and not requires_complex:
                    local = local.astype(np.complex128)
                    requires_complex = True
                transformed = transformed.reshape(transformed.shape[0], -1)
                local[:, self._target_slices[target_index]] = (
                    transformed
                    if requires_complex or not np.iscomplexobj(transformed)
                    else transformed.real
                )
        except Exception as exc:
            transform_error = exc
        if nproc > 1:
            status = FastFieldGrid.reduce(
                np.asarray(
                    [[transform_error is not None, requires_complex]],
                    dtype=np.complex128,
                )
            )[0]
            transform_failed = bool(status[0].real)
            requires_complex = bool(status[1].real)
            if transform_failed:
                if transform_error is not None:
                    raise transform_error
                raise RuntimeError(
                    "target transform failed on another active Meep rank"
                )
            if requires_complex and not np.iscomplexobj(local):
                local = local.astype(np.complex128)
            local = (
                FastFieldGrid.reduce_inplace(local)
                if requires_complex
                else FastFieldGrid.reduce_real_inplace(local)
            )
        elif transform_error is not None:
            raise transform_error
        return local

    def _band_fom_value_and_adjoint_signal(
        self,
        filtered_raw_history: np.ndarray,
        band_index: int,
        *,
        need_gradient: bool,
        evaluate_fom: bool = True,
    ):
        """Evaluate one filtered-band FoM and target-local covector."""
        band_history = self._target_history_from_raw(filtered_raw_history, band_index)
        components = self.target_components[band_index]
        if isinstance(components, tuple):
            value, covectors = _field_component_fom(
                self,
                band_history,
                components,
                self.dt,
                None,
                None,
                need_gradient=need_gradient,
                evaluate_fom=evaluate_fom,
                spatial_weights=(
                    self._temporal_spatial_weights[band_index]
                    if self._regional_target_mask[band_index]
                    else None
                ),
            )
            if covectors is None:
                return value, None
            flat_covectors = np.moveaxis(covectors, -1, 1)
            return value, flat_covectors.reshape(filtered_raw_history.shape)
        value = None
        if self._flux_target_mask[band_index]:
            if evaluate_fom:
                value = float(np.sum(band_history) * self.dt)
            if need_gradient:
                signal = np.ones_like(band_history, dtype=float)
        else:
            factor = (
                2.0
                if self._eigenmode_target_mask[band_index]
                else self._temporal_spatial_weights[band_index]
            )
            if evaluate_fom:
                value = float(
                    0.5 * self.dt * np.sum(factor * np.abs(band_history) ** 2)
                )
            if need_gradient:
                signal = factor * np.conjugate(band_history)
        if not need_gradient:
            return value, None
        return value, self._target_history_pullback(
            filtered_raw_history, band_index, signal
        )

    def _target_history_pullback(self, filtered_raw_history, band_index, band_signal):
        if self._flux_target_mask[band_index]:
            component_covectors = power_history_pullback(
                self._target_component_histories_from_raw(
                    filtered_raw_history,
                    band_index,
                ),
                self.target_normals[band_index],
                self._temporal_spatial_weights[band_index],
                band_signal,
                cylindrical=self._is_cylindrical,
            )
        elif self._eigenmode_target_mask[band_index]:
            component_covectors = coefficient_history_pullback(
                self._target_component_histories_from_raw(
                    filtered_raw_history,
                    band_index,
                ),
                self._reference_mode_fields[band_index],
                self.target_normals[band_index],
                self._temporal_spatial_weights[band_index],
                band_signal,
                cylindrical=self._is_cylindrical,
                components=self._temporal_targets[band_index]._selected_components,
            )
        else:
            component_covectors = None

        if component_covectors is not None:
            adjoint_dtype = np.result_type(
                *(
                    np.asarray(covector).dtype
                    for covector in component_covectors.values()
                )
            )
        else:
            adjoint_dtype = np.asarray(band_signal).dtype
        filtered_adjoint = np.zeros_like(
            filtered_raw_history,
            dtype=adjoint_dtype,
        )
        if component_covectors is not None:
            target_start = self._target_slices[band_index].start
            for component, component_covector in component_covectors.items():
                component_slice = self._target_component_slices[band_index][component]
                filtered_adjoint[
                    :,
                    slice(
                        component_slice.start - target_start,
                        component_slice.stop - target_start,
                    ),
                ] = component_covector
        else:
            filtered_adjoint[:] = band_signal.reshape(
                band_signal.shape[0],
                -1,
            )
        return filtered_adjoint

    def _joint_filtered_histories(self, monitor_history, modal):
        if modal:
            return [
                temporal_convolve_signal(
                    monitor_history[:, 2 * i : 2 * i + 2], kernel, self.dt
                )
                for i, kernel in enumerate(self.kernels)
            ]
        if self._uses_deduplicated_monitors:
            cache = _TemporalFilterCache(
                monitor_history[:, mp.my_rank() :: mp.count_processors()],
                self.kernel_length,
            )
            return [
                self._filter_deduplicated_channels(cache, i)
                for i in range(len(self._target_slices))
            ]
        filtered = self._distributed_filter_monitor_signals(monitor_history)
        return [filtered[:, s] for s in self._target_slices]

    def _joint_observation_pullbacks(
        self, filtered, modal, far_observations, need_gradient
    ):
        """Differentiate the joint objective and its target transformations."""
        bands = []
        for i, raw in enumerate(filtered):
            if modal:
                bands.append(_coefficient_history_from_overlaps(raw))
            else:
                history = self._target_history_from_raw(raw, i)
                components = self.target_components[i]
                if isinstance(components, tuple):
                    history = _component_fields(history, components)
                bands.append(history)
        if self._near2far_targets:
            ordered = [None] * len(self.targets)
            for i, band in zip(self._temporal_indices, bands):
                ordered[i] = band
            for i, observation in zip(self._near2far_indices, far_observations):
                ordered[i] = observation
            bands = ordered
        value, covectors = _objective_value_and_grad(
            self, self.objective, tuple(bands), self.dt, need_gradient=need_gradient
        )
        if self._near2far_targets and not np.isfinite(value):
            raise ValueError("mixed near-to-far objective must be finite")
        if not need_gradient:
            return value, None, None
        near_covectors = None
        if self._near2far_targets:
            near_covectors = tuple(covectors[i] for i in self._near2far_indices)
            covectors = tuple(covectors[i] for i in self._temporal_indices)
        signals = []
        for i, (raw, covector) in enumerate(zip(filtered, covectors)):
            # Temporal source construction uses a dt-weighted pairing.
            if modal:
                signal = _coefficient_overlap_pullback(covector / self.dt, len(raw))
            elif isinstance(self.target_components[i], tuple):
                components = self.target_components[i]
                shape = (len(raw), *self.target_sample_shapes[i], len(components))
                fields = _component_field_pullback(
                    tuple(d / self.dt for d in covector), shape, components
                )
                signal = np.moveaxis(fields, -1, 1).reshape(raw.shape)
            else:
                signal = self._target_history_pullback(raw, i, covector / self.dt)
            signals.append(signal)
        packed = np.stack(signals, axis=1) if modal else np.concatenate(signals, axis=1)
        return value, packed, near_covectors

    def _eigenmode_fom_values_and_overlap_covectors(
        self,
        overlap_history: np.ndarray,
        *,
        need_gradient: bool,
    ):
        """Evaluate modal bands from their contracted E/H histories."""
        overlap_history = np.asarray(overlap_history)
        band_count = len(self.wavelength_bands)
        if overlap_history.ndim != 2 or overlap_history.shape[1] != 2 * band_count:
            raise ValueError(
                "eigenmode overlap history must have shape (n_time, 2 * n_bands)"
            )
        overlaps_by_band = overlap_history.reshape(
            overlap_history.shape[0],
            band_count,
            2,
        )
        band_objectives = []
        overlap_covectors = []
        for band_index in range(band_count):
            filtered_overlaps = temporal_convolve_signal(
                overlaps_by_band[:, band_index, :],
                self.kernels[band_index],
                self.dt,
            )
            band_history = _coefficient_history_from_overlaps(filtered_overlaps)
            band_objectives.append(float(np.sum(np.abs(band_history) ** 2) * self.dt))
            if not need_gradient:
                continue

            overlap_covectors.append(
                _coefficient_overlap_pullback(
                    2.0 * np.conjugate(band_history),
                    filtered_overlaps.shape[0],
                )
            )
        return np.asarray(band_objectives), (
            np.stack(overlap_covectors, axis=1) if need_gradient else None
        )

    def _filter_transpose_eigenmode_overlap_covectors(
        self,
        filtered_overlap_covectors: np.ndarray,
    ) -> np.ndarray:
        """Pull modal covectors back through each band's temporal filter."""
        values = np.asarray(filtered_overlap_covectors)
        band_count = len(self.wavelength_bands)
        if values.ndim != 3 or values.shape[1:] != (band_count, 2):
            raise ValueError(
                "filtered eigenmode overlap covectors must have shape "
                "(n_time, n_bands, 2)"
            )
        return np.stack(
            [
                np.conjugate(
                    temporal_convolve_signal_transpose(
                        np.conjugate(values[:, band_index, :]),
                        self.kernels[band_index],
                        self.dt,
                    )
                )
                for band_index in range(band_count)
            ],
            axis=1,
        )

    def _eigenmode_adjoint_sources(
        self,
        overlap_monitors,
        indexed_stencils_by_band,
        overlap_covectors: np.ndarray,
        monitor_times: np.ndarray,
        actual_time: float,
        dt: float,
    ) -> list:
        """Expand modal covectors into batched exact indexed sources."""
        values = np.asarray(overlap_covectors)
        times = np.asarray(monitor_times, dtype=float)
        band_count = len(self.wavelength_bands)
        if values.shape != (times.size, band_count, 2):
            raise ValueError(
                "eigenmode overlap covectors must have shape (n_time, n_bands, 2)"
            )
        if (
            len(overlap_monitors) != band_count
            or len(indexed_stencils_by_band) != band_count
        ):
            raise ValueError("eigenmode overlap monitors must match the band count")

        # Yee electric updates sample current halfway through each step.
        t_array = float(actual_time) + 0.5 * dt - times[::-1]
        sources = []
        for band_index, (overlap_monitor, indexed_stencils) in enumerate(
            zip(overlap_monitors, indexed_stencils_by_band)
        ):
            adjoint_values = values[:, band_index, :][::-1].copy()
            adjoint_values[:, 1] *= -1.0
            base_functions = _tabulated_cubic_sources(
                t_array,
                adjoint_values,
            )
            shifted_magnetic_function = (
                _shift_tabulated_cubic_source(base_functions[1], 0.5 * dt)
                if t_array.size >= 4
                else _tabulated_cubic_sources(
                    t_array + 0.5 * dt,
                    adjoint_values[:, 1:2],
                )[0]
            )
            time_sources = (
                mp.CustomSource(src_func=base_functions[0]),
                mp.CustomSource(src_func=shifted_magnetic_function),
            )

            for (
                component,
                projection_weights,
            ) in overlap_monitor.component_weights.items():
                channel = 1 if mp.is_magnetic(component) else 0
                if not np.any(projection_weights != 0.0):
                    continue
                sources.extend(
                    _adjoint_indexed_profile_sources(
                        time_sources[channel],
                        projection_weights,
                        indexed_stencils[component],
                    )
                )
        return sources

    def _uses_distributed_builtin_target_history(self) -> bool:
        """Return whether this evaluation is eligible for the opt-in path."""
        return (
            self.target_history_block_size is not None
            and self.objective is None
            and self._uses_concrete_simulation_spec
            and not getattr(self._simulation_spec, "symmetries", ())
            and not self._is_cylindrical
            and (all(self._regional_target_mask) or all(self._flux_target_mask))
            and not any(isinstance(c, tuple) for c in self.target_components)
        )

    def _close_distributed_flux_ownership(self, owners) -> None:
        """Replicate connected mixed-owner flux point channels to closure."""
        flux_targets = []
        for target_index, is_flux in enumerate(self._flux_target_mask):
            if not is_flux:
                continue
            component_indices = []
            for component_slice in self._target_component_slices[target_index].values():
                flat_indices = np.arange(
                    component_slice.start,
                    component_slice.stop,
                    dtype=np.intp,
                )
                component_indices.append(self._flat_to_monitor_indices[flat_indices])
            flux_targets.append(np.stack(component_indices, axis=1))

        changed = True
        while changed:
            changed = False
            for target_points in flux_targets:
                for point_channels in target_points:
                    active_channels = point_channels[owners[point_channels] != -2]
                    if active_channels.size == 0:
                        continue
                    point_owners = owners[active_channels]
                    common_owner = point_owners[0] >= 0 and np.all(
                        point_owners == point_owners[0]
                    )
                    if not common_owner and np.any(point_owners != -1):
                        owners[active_channels] = -1
                        changed = True

    def _configure_distributed_monitor_histories(
        self,
        groups,
        *,
        row_count: int,
        dtype,
    ):
        """Select unique-owner and replicated monitor channels per rank."""
        channel_count = len(self._monitor_target_positions)
        rank = mp.my_rank()
        ownership_reduction = None
        support_error = None
        try:
            local_support = np.zeros(channel_count, dtype=float)
            for group in groups:
                offsets = np.asarray(
                    group["indexed_stencil"][0],
                    dtype=np.intp,
                )
                supported = np.diff(offsets) != 0
                if supported.shape != group["indices"].shape:
                    raise RuntimeError(
                        "point-monitor support metadata does not match its group"
                    )
                local_support[group["indices"]] = supported
            ownership_reduction = np.vstack(
                (local_support, local_support * float(rank + 1))
            )
        except Exception as exc:
            support_error = exc
        self._synchronize_distributed_target_error(
            support_error,
            "support configuration",
        )
        if mp.count_processors() > 1:
            ownership_reduction = FastFieldGrid.reduce_real_inplace(ownership_reduction)
        owners = None
        lookup = {}
        local_unique_channels = 0
        replicated_channels = 0
        implicit_zero_channels = 0
        configuration_error = None
        try:
            support_counts = np.rint(ownership_reduction[0]).astype(np.int64)
            # Nonnegative entries are unique-owner ranks, -1 is replicated,
            # and -2 is a globally unallocated component represented as zero.
            owners = np.full(channel_count, -2, dtype=np.int64)
            unique = support_counts == 1
            owners[unique] = (
                np.rint(ownership_reduction[1, unique]).astype(np.int64) - 1
            )
            owners[support_counts > 1] = -1
            # A flux point is local only when all globally allocated E/H
            # channels have the same unique owner. Mixed-owner channels are
            # replicated transitively across overlapping flux targets.
            self._close_distributed_flux_ownership(owners)
            replicated_channels = int(np.count_nonzero(owners == -1))
            implicit_zero_channels = int(np.count_nonzero(owners == -2))
            for group_index, group in enumerate(groups):
                group_global_indices = np.asarray(
                    group["indices"],
                    dtype=np.intp,
                )
                unique_indices = np.flatnonzero(
                    owners[group_global_indices] == rank
                ).astype(np.int64)
                replicated_indices = np.flatnonzero(
                    owners[group_global_indices] == -1
                ).astype(np.int64)
                history_indices = np.concatenate((unique_indices, replicated_indices))
                group["monitor"].configure_history_indices(history_indices)
                group["history_indices"] = history_indices
                group["unique_count"] = int(unique_indices.size)
                group["replicated_count"] = int(replicated_indices.size)
                group["history_global_indices"] = group_global_indices[history_indices]
                group["history"] = np.empty(
                    (row_count, history_indices.size),
                    dtype=dtype,
                )
                local_unique_channels += int(unique_indices.size)
                for column, global_index in enumerate(group["history_global_indices"]):
                    lookup[int(global_index)] = (group_index, column)
        except Exception as exc:
            configuration_error = exc
        self._synchronize_distributed_target_error(
            configuration_error,
            "history configuration",
        )

        layout = {
            "groups": groups,
            "lookup": lookup,
            "owners": owners,
            "local_unique_channels": local_unique_channels,
            "replicated_channels": replicated_channels,
            "implicit_zero_channels": implicit_zero_channels,
            "stored_channels": local_unique_channels + replicated_channels,
            "total_channels": channel_count,
            "block_size": self.target_history_block_size,
            "peak_work_columns": 0,
            "allocated_rows": row_count,
            "history_itemsize": np.dtype(dtype).itemsize,
        }
        layout["allocated_history_bytes"] = (
            row_count * layout["stored_channels"] * layout["history_itemsize"]
        )
        layout["full_history_bytes"] = (
            row_count * channel_count * layout["history_itemsize"]
        )
        self.last_target_history_layout = {
            key: value
            for key, value in layout.items()
            if key not in ("groups", "lookup", "owners")
        }
        return layout

    @staticmethod
    def _make_distributed_reduction_scratch(shape, dtype):
        return np.empty(shape, dtype=dtype)

    def _reduce_replicated_monitor_histories(self, layout, row_count: int) -> None:
        """All-reduce only replicated monitor columns in bounded blocks."""
        block_size = int(self.target_history_block_size)
        max_work_bytes = 16 * 1024**2
        for group in layout["groups"]:
            group["history"] = group["history"][:row_count]
            unique_count = group["unique_count"]
            replicated_count = group["replicated_count"]
            for first in range(0, replicated_count, block_size):
                width = min(block_size, replicated_count - first)
                rows_per_block = max(
                    1,
                    max_work_bytes // (width * group["history"].dtype.itemsize),
                )
                scratch = None
                scratch_error = None
                try:
                    scratch = self._make_distributed_reduction_scratch(
                        (min(row_count, rows_per_block), width),
                        group["history"].dtype,
                    )
                except Exception as exc:
                    scratch_error = exc
                self._synchronize_distributed_target_error(
                    scratch_error,
                    "replicated-history reduction workspace",
                )
                column_start = unique_count + first
                column_stop = column_start + width
                for row_start in range(0, row_count, rows_per_block):
                    row_stop = min(row_count, row_start + rows_per_block)
                    work = scratch[: row_stop - row_start]
                    work[:] = group["history"][
                        row_start:row_stop,
                        column_start:column_stop,
                    ]
                    if mp.count_processors() > 1:
                        work = (
                            FastFieldGrid.reduce_inplace(work)
                            if np.issubdtype(
                                work.dtype,
                                np.complexfloating,
                            )
                            else FastFieldGrid.reduce_real_inplace(work)
                        )
                    group["history"][
                        row_start:row_stop,
                        column_start:column_stop,
                    ] = work

    @staticmethod
    def _distributed_history_columns(layout, global_indices) -> np.ndarray:
        """Return stored histories for one component's logical channels."""
        global_indices = np.asarray(global_indices, dtype=np.intp)
        entries = [layout["lookup"].get(int(index)) for index in global_indices]
        missing = np.asarray([entry is None for entry in entries])
        if np.any(missing & (layout["owners"][global_indices] != -2)):
            raise RuntimeError(
                "distributed target point is missing a required component history"
            )
        present_entries = [entry for entry in entries if entry is not None]
        group_indices = {entry[0] for entry in present_entries}
        if len(group_indices) != 1:
            if not group_indices:
                return np.zeros(
                    (
                        layout["groups"][0]["history"].shape[0],
                        global_indices.size,
                    ),
                    dtype=layout["groups"][0]["history"].dtype,
                )
            raise RuntimeError(
                "one field component spans multiple distributed monitor groups"
            )
        group_index = present_entries[0][0]
        history = layout["groups"][group_index]["history"]
        present_columns = np.asarray(
            [entry[1] for entry in present_entries],
            dtype=np.intp,
        )
        if not np.any(missing):
            return history[:, present_columns]
        result = np.zeros(
            (history.shape[0], global_indices.size),
            dtype=history.dtype,
        )
        result[:, ~missing] = history[:, present_columns]
        return result

    def _distributed_filtered_target_blocks(self, layout, *, objective_pass):
        """Yield bounded filtered spatial blocks for every local target."""
        for target_index, component_slices in enumerate(self._target_component_slices):
            component_indices = {}
            for component, component_slice in component_slices.items():
                flat_indices = np.arange(
                    component_slice.start,
                    component_slice.stop,
                    dtype=np.intp,
                )
                component_indices[component] = self._flat_to_monitor_indices[
                    flat_indices
                ]
            point_channels = np.stack(
                tuple(component_indices.values()),
                axis=1,
            )
            stored_counts = np.asarray(
                [
                    sum(int(channel) in layout["lookup"] for channel in channels)
                    for channels in point_channels
                ]
            )
            active_counts = np.sum(
                layout["owners"][point_channels] != -2,
                axis=1,
            )
            if np.any((stored_counts != 0) & (stored_counts != active_counts)):
                raise RuntimeError(
                    "distributed flux point components do not share an owner"
                )
            stored = (active_counts > 0) & (stored_counts == active_counts)
            if objective_pass:
                replicated = np.any(
                    layout["owners"][point_channels] == -1,
                    axis=1,
                )
                assigned = (
                    np.arange(point_channels.shape[0]) % max(1, mp.count_processors())
                ) == mp.my_rank()
                stored &= ~replicated | assigned
            positions = np.flatnonzero(stored)
            weights = self._temporal_spatial_weights[target_index].reshape(-1)
            for first in range(
                0,
                positions.size,
                self.target_history_block_size,
            ):
                block = positions[first : first + self.target_history_block_size]
                layout["peak_work_columns"] = max(
                    layout["peak_work_columns"],
                    int(block.size),
                )
                filtered = {
                    component: temporal_convolve_signal(
                        self._distributed_history_columns(
                            layout,
                            indices[block],
                        ),
                        self.kernels[target_index],
                        self.dt,
                    )
                    for component, indices in component_indices.items()
                }
                yield (
                    target_index,
                    block,
                    weights[block],
                    component_indices,
                    filtered,
                )

    @staticmethod
    def _synchronize_distributed_target_error(error, operation: str) -> None:
        if mp.count_processors() <= 1:
            if error is not None:
                raise error
            return
        if mp.or_to_all(error is not None):
            if error is not None:
                raise error
            raise RuntimeError(
                f"distributed target {operation} failed on another MPI rank"
            )

    def _distributed_builtin_band_objectives(self, layout) -> np.ndarray:
        """Evaluate built-in regional/flux FoMs from rank-local columns."""
        local_objectives = np.zeros(len(self._target_slices), dtype=float)
        transform_error = None
        try:
            for (
                target_index,
                _,
                weights,
                _,
                filtered,
            ) in self._distributed_filtered_target_blocks(
                layout,
                objective_pass=True,
            ):
                if self._flux_target_mask[target_index]:
                    local_objectives[target_index] += float(
                        np.sum(
                            power_history(
                                filtered,
                                self.target_normals[target_index],
                                weights,
                            )
                        ).real
                        * self.dt
                    )
                else:
                    field_history = next(iter(filtered.values()))
                    local_objectives[target_index] += float(
                        0.5
                        * np.sum(np.abs(field_history) ** 2 * weights[np.newaxis, :])
                        * self.dt
                    )
        except Exception as exc:
            transform_error = exc

        self._synchronize_distributed_target_error(
            transform_error,
            "objective",
        )
        if mp.count_processors() > 1:
            local_objectives = FastFieldGrid.reduce_real_inplace(
                local_objectives[np.newaxis, :]
            )[0]

        self.last_target_history_layout["peak_work_columns"] = layout[
            "peak_work_columns"
        ]
        return local_objectives

    @staticmethod
    def _add_distributed_adjoint_columns(
        layout,
        adjoint_histories,
        global_indices,
        values,
    ) -> None:
        """Accumulate one block, including repeated deduplicated channels."""
        entries = [layout["lookup"].get(int(index)) for index in global_indices]
        global_indices = np.asarray(global_indices, dtype=np.intp)
        missing = np.asarray([entry is None for entry in entries])
        if np.any(missing & (layout["owners"][global_indices] != -2)):
            raise RuntimeError("distributed adjoint block is missing a monitor channel")
        present_entries = [entry for entry in entries if entry is not None]
        if not present_entries:
            return
        group_indices = {entry[0] for entry in present_entries}
        if len(group_indices) != 1:
            raise RuntimeError("one adjoint component spans multiple monitor groups")
        group_index = present_entries[0][0]
        columns = np.asarray(
            [entry[1] for entry in present_entries],
            dtype=np.intp,
        )
        values = np.asarray(values)[:, ~missing]
        for column in np.unique(columns):
            adjoint_histories[group_index][:, column] += np.sum(
                values[:, columns == column],
                axis=1,
            )

    def _distributed_builtin_adjoint_histories(
        self,
        layout,
    ):
        """Blockwise pull built-in covectors back to compact raw histories."""
        adjoint_histories = None
        transform_error = None
        try:
            adjoint_histories = [
                np.zeros_like(group["history"]) for group in layout["groups"]
            ]
            for (
                target_index,
                block,
                weights,
                component_indices,
                filtered,
            ) in self._distributed_filtered_target_blocks(
                layout,
                objective_pass=False,
            ):
                if self._flux_target_mask[target_index]:
                    filtered_covectors = power_history_pullback(
                        filtered,
                        self.target_normals[target_index],
                        weights,
                        np.ones(
                            next(iter(filtered.values())).shape[0] - 1,
                            dtype=float,
                        ),
                    )
                else:
                    component = next(iter(filtered))
                    filtered_covectors = {
                        component: (
                            np.conjugate(filtered[component]) * weights[np.newaxis, :]
                        )
                    }

                for component, filtered_covector in filtered_covectors.items():
                    raw_covector = np.conjugate(
                        temporal_convolve_signal_transpose(
                            np.conjugate(filtered_covector),
                            self.kernels[target_index],
                            self.dt,
                        )
                    )
                    self._add_distributed_adjoint_columns(
                        layout,
                        adjoint_histories,
                        component_indices[component][block],
                        raw_covector,
                    )
        except Exception as exc:
            transform_error = exc

        self._synchronize_distributed_target_error(
            transform_error,
            "pullback",
        )

        self.last_target_history_layout["peak_work_columns"] = layout[
            "peak_work_columns"
        ]
        return adjoint_histories

    def _distributed_adjoint_sources(
        self,
        layout,
        adjoint_histories,
        indexed_stencils,
        monitor_times: np.ndarray,
        actual_time: float,
        dt: float,
    ):
        """Synchronize compact adjoint-source construction failures."""
        result = None
        source_error = None
        try:
            result = self._build_distributed_adjoint_sources(
                layout,
                adjoint_histories,
                indexed_stencils,
                monitor_times,
                actual_time,
                dt,
            )
        except Exception as exc:
            source_error = exc
        self._synchronize_distributed_target_error(
            source_error,
            "source construction",
        )
        return result

    def _build_distributed_adjoint_sources(
        self,
        layout,
        adjoint_histories,
        indexed_stencils,
        monitor_times: np.ndarray,
        actual_time: float,
        dt: float,
    ):
        """Create sources only for compact histories with local stencils."""
        active = []
        for group_index, group in enumerate(layout["groups"]):
            for column, global_index in enumerate(group["history_global_indices"]):
                stencil = indexed_stencils[int(global_index)]
                if stencil is not None and len(stencil[0]) != 0:
                    active.append((int(global_index), group_index, column))

        t_array = float(actual_time) + 0.5 * dt - np.asarray(monitor_times)[::-1]
        base_functions = {}
        shifted_functions = {}
        for first in range(
            0,
            len(active),
            self.target_history_block_size,
        ):
            active_block = active[first : first + self.target_history_block_size]
            values = np.column_stack(
                [
                    adjoint_histories[group_index][:, column]
                    for _, group_index, column in active_block
                ]
            )
            parity = np.asarray(
                [
                    (
                        -1.0
                        if mp.is_magnetic(self._monitor_target_components[global_index])
                        else 1.0
                    )
                    for global_index, _, _ in active_block
                ]
            )
            values = parity[np.newaxis, :] * values[::-1]
            block_functions = _tabulated_cubic_sources(t_array, values)
            base_functions.update(
                (
                    active_entry[0],
                    source_function,
                )
                for active_entry, source_function in zip(
                    active_block,
                    block_functions,
                )
            )
            magnetic_columns = [
                column
                for column, (global_index, _, _) in enumerate(active_block)
                if mp.is_magnetic(self._monitor_target_components[global_index])
            ]
            if t_array.size >= 4:
                shifted_functions.update(
                    (
                        active_block[column][0],
                        _shift_tabulated_cubic_source(
                            block_functions[column],
                            0.5 * dt,
                        ),
                    )
                    for column in magnetic_columns
                )
            elif magnetic_columns:
                shifted_functions.update(
                    zip(
                        (active_block[column][0] for column in magnetic_columns),
                        _tabulated_cubic_sources(
                            t_array + 0.5 * dt,
                            values[:, magnetic_columns],
                        ),
                    )
                )

        sources = []
        for global_index, _, _ in active:
            component = self._monitor_target_components[global_index]
            source_function = (
                shifted_functions[global_index]
                if mp.is_magnetic(component)
                else base_functions[global_index]
            )
            sources.extend(
                _adjoint_point_sources(
                    mp.CustomSource(src_func=source_function),
                    component,
                    self._monitor_target_positions[global_index],
                    indexed_stencils[global_index],
                )
            )
        return sources, False

    def _band_fom_values_and_adjoint_signals(
        self,
        filtered_monitors: np.ndarray,
        *,
        need_gradient: bool,
    ):
        """Evaluate each filtered-band FoM and its continuous-time covector."""
        band_objectives = []
        band_adjoint_signals = [] if need_gradient else None
        for band_index in range(len(self._target_slices)):
            filtered_raw_history = self._raw_target_history(
                filtered_monitors,
                band_index,
            )
            band_objective, filtered_adjoint = self._band_fom_value_and_adjoint_signal(
                filtered_raw_history,
                band_index,
                need_gradient=need_gradient,
            )
            band_objectives.append(band_objective)
            if need_gradient:
                band_adjoint_signals.append(filtered_adjoint)
        adjoint_signals = None
        if need_gradient:
            adjoint_dtype = np.result_type(
                *(signal.dtype for signal in band_adjoint_signals)
            )
            adjoint_signals = np.zeros_like(
                filtered_monitors,
                dtype=adjoint_dtype,
            )
            for band_index, filtered_adjoint in enumerate(band_adjoint_signals):
                adjoint_signals[:, self._target_slices[band_index]] = filtered_adjoint
        return np.asarray(band_objectives), adjoint_signals

    def _filter_transpose_adjoint_signals(
        self,
        filtered_adjoint_signals: np.ndarray,
    ) -> np.ndarray:
        """Pull filtered-band covectors back to the point-monitor histories."""

        def pullback(band_index):
            band_signal = self._raw_target_history(
                filtered_adjoint_signals,
                band_index,
            )
            # Convert the filter's Hermitian transpose to the transpose for
            # the bilinear complex-covector convention used by Meep sources.
            return np.conjugate(
                temporal_convolve_signal_transpose(
                    np.conjugate(band_signal),
                    self.kernels[band_index],
                    self.dt,
                )
            )

        return self._distributed_target_transform(
            filtered_adjoint_signals,
            pullback,
            output_time_count=(
                filtered_adjoint_signals.shape[0] - self.kernel_length + 1
            ),
        )

    def _filter_deduplicated_channels(self, fft_cache, band_index):
        """Assemble one filtered band while each rank transforms unique channels."""
        monitor_indices = self._target_monitor_indices[band_index]
        nproc = mp.count_processors()
        owned = monitor_indices % nproc == mp.my_rank()
        filtered = None
        error = None
        try:
            local = fft_cache.convolve(
                self.kernels[band_index],
                self.dt,
                columns=monitor_indices[owned] // nproc,
            )
            filtered = np.zeros(
                (local.shape[0], monitor_indices.size), dtype=local.dtype
            )
            filtered[:, owned] = local
        except Exception as exc:
            error = exc
        self._synchronize_distributed_target_error(error, "filter")
        if nproc > 1:
            filtered = (
                FastFieldGrid.reduce_inplace(filtered)
                if np.iscomplexobj(filtered)
                else FastFieldGrid.reduce_real_inplace(filtered)
            )
        return filtered

    def _distributed_deduplicated_band_objectives(
        self,
        monitor_history: np.ndarray,
    ) -> np.ndarray:
        """Evaluate band FoMs without expanding shared monitor channels."""
        monitor_history = np.asarray(monitor_history)
        expected_width = len(self._monitor_target_positions)
        if monitor_history.ndim != 2 or monitor_history.shape[1] != expected_width:
            raise ValueError(
                "deduplicated monitor history must have shape "
                "(n_time, n_monitor_channels)"
            )

        band_objectives = np.zeros(
            len(self._target_slices),
            dtype=np.complex128,
        )
        nproc = mp.count_processors()
        transform_error = None
        try:
            for band_index in range(mp.my_rank(), len(self._target_slices), nproc):
                monitor_indices = self._target_monitor_indices[band_index]
                filtered = temporal_convolve_signal(
                    monitor_history[:, monitor_indices],
                    self.kernels[band_index],
                    self.dt,
                )
                band_objectives[band_index], _ = (
                    self._band_fom_value_and_adjoint_signal(
                        filtered, band_index, need_gradient=False
                    )
                )
                del filtered
        except Exception as exc:
            transform_error = exc
        if nproc > 1:
            reduction = np.zeros((1, band_objectives.size + 1), dtype=np.complex128)
            reduction[0, :-1] = band_objectives
            reduction[0, -1] = transform_error is not None
            reduction = FastFieldGrid.reduce(reduction)[0]
            band_objectives = reduction[:-1]
            transform_failed = bool(reduction[-1].real)
        else:
            transform_failed = transform_error is not None
        if transform_failed:
            if transform_error is not None:
                raise transform_error
            raise RuntimeError("band objective evaluation failed on another MPI rank")
        return np.asarray(band_objectives.real, dtype=float)

    def _distributed_deduplicated_adjoint_signals(
        self,
        monitor_history: np.ndarray,
    ) -> np.ndarray:
        """Pull band covectors back and sum them on shared channels."""
        monitor_history = np.asarray(monitor_history)
        expected_width = len(self._monitor_target_positions)
        if monitor_history.ndim != 2 or monitor_history.shape[1] != expected_width:
            raise ValueError(
                "deduplicated monitor history must have shape "
                "(n_time, n_monitor_channels)"
            )

        local = np.zeros(
            monitor_history.shape,
            dtype=np.result_type(monitor_history.dtype, np.float64),
        )
        nproc = mp.count_processors()
        transform_error = None
        try:
            for band_index in range(mp.my_rank(), len(self._target_slices), nproc):
                monitor_indices = self._target_monitor_indices[band_index]
                kernel = self.kernels[band_index]
                filtered = temporal_convolve_signal(
                    monitor_history[:, monitor_indices], kernel, self.dt
                )
                _, signal = self._band_fom_value_and_adjoint_signal(
                    filtered, band_index, need_gradient=True, evaluate_fom=False
                )
                raw_adjoint = np.conjugate(
                    temporal_convolve_signal_transpose(
                        np.conjugate(signal), kernel, self.dt
                    )
                )
                result_dtype = np.result_type(local.dtype, raw_adjoint.dtype)
                if result_dtype != local.dtype:
                    local = local.astype(result_dtype)
                for monitor_index in np.unique(monitor_indices):
                    local[:, monitor_index] += np.sum(
                        raw_adjoint[:, monitor_indices == monitor_index], axis=1
                    )
                del filtered, signal, raw_adjoint
        except Exception as exc:
            transform_error = exc
        if nproc > 1:
            status = FastFieldGrid.reduce(
                np.asarray(
                    [[transform_error is not None, np.iscomplexobj(local)]],
                    dtype=np.complex128,
                )
            )[0]
            transform_failed = bool(status[0].real)
            requires_complex = bool(status[1].real)
        else:
            transform_failed = transform_error is not None
            requires_complex = np.iscomplexobj(local)
        if transform_failed:
            if transform_error is not None:
                raise transform_error
            raise RuntimeError("band adjoint evaluation failed on another MPI rank")
        if requires_complex and not np.iscomplexobj(local):
            local = local.astype(np.complex128)
        if nproc > 1:
            local = (
                FastFieldGrid.reduce_inplace(local)
                if np.iscomplexobj(local)
                else FastFieldGrid.reduce_real_inplace(local)
            )
        return local

    def _make_history_memmap(self, shape, *, dtype=None):
        return _make_history_memmap(
            shape, self.history_dtype if dtype is None else dtype
        )

    def __call__(
        self,
        x: np.ndarray,
        need_gradient: bool = True,
    ) -> Tuple[float, Optional[np.ndarray]]:
        """Evaluate the multi-band objective.

        Args:
            x: Flat design vector passed to `update_design`.
            need_gradient: If `True`, run the adjoint simulation and return a
                gradient. If `False`, run only the forward simulation.

        Returns:
            `(value, gradient)` from `evaluate`. `gradient` is `None`
            when `need_gradient=False`.
        """
        return self.evaluate(x, need_gradient=need_gradient)

    def fom(self, x: Optional[np.ndarray] = None) -> float:
        """Evaluate only the scalar value returned by `evaluate`.

        Args:
            x: Flat design vector. Omit for a fixed geometry with no design update.

        Returns:
            Scalar total FoM from the value-only path.
        """
        value, _ = self.evaluate(x, need_gradient=False)
        return value

    def fom_and_grad(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        """Evaluate the scalar value and flat design gradient.

        Args:
            x: Flat design vector.

        Returns:
            `(value, gradient)`. The flat real gradient is with respect to
            the MaterialGrid weights. If `update_design` maps `x` to those weights,
            apply the map's transposed Jacobian to obtain the gradient with
            respect to `x`.
        """
        return self.evaluate(x)

    def _forward_sources_for_evaluation(self):
        if self.chunk_balancer is not None:
            _refresh_layout_spec(
                self._simulation_spec,
                self._run_spec,
                calibrated=self.last_source_boundary_decision is not None,
            )
        if self.chunk_balancer is None or not self._uses_concrete_simulation_spec:
            return ()
        return tuple(self._simulation_spec.resolve_sources())

    def _make_forward_simulation(self, forward_sources=()):
        if self.chunk_balancer is None or not self._uses_concrete_simulation_spec:
            sim = self._run_factory()
        else:
            sim = self._run_spec.make(forward_sources)
        try:
            _prepare_native_material(sim, self._design)
        except BaseException:
            sim.reset_meep()
            raise
        return sim

    def evaluate(
        self,
        x: np.ndarray,
        need_gradient: bool = True,
    ) -> Tuple[float, Optional[np.ndarray]]:
        """Run forward/adjoint simulations for one design vector.

        Args:
            x: Flat design vector passed to `update_design`.
            need_gradient: Whether to run the adjoint simulation and compute a
                design gradient.

        Returns:
            `(total_fom, gradient)`. `gradient` is a flat real array with
            the same number of entries as `x` when `need_gradient=True`.
            Otherwise it is `None`.
        """
        if self.chunk_balancer is not None and getattr(
            self._simulation_spec, "symmetries", ()
        ):
            raise ValueError(
                "Mirror simulations do not support adaptive chunk balancing"
            )
        if self._near2far_targets and self.chunk_balancer is not None:
            raise ValueError("Near2FarTarget does not support adaptive chunk balancing")
        nproc = mp.count_processors()
        if nproc > 1 and mp.sum_to_all(int(self.objective is not None)) not in (
            0,
            nproc,
        ):
            raise RuntimeError(
                "objective must be configured consistently on every active Meep rank"
            )
        if self._near2far_objective is not None:
            from .near2far import evaluate_near2far

            if need_gradient and self._design is None:
                raise ValueError("gradient evaluation requires a design region")
            core = self._sync_near2far_sampling()
            core.update_design = self.update_design
            result = evaluate_near2far(
                core,
                x,
                need_gradient,
                targets=self.targets,
                joint_objective=self.objective,
            )
            for name in (
                "last_far_fields",
                "last_total_fom",
                "last_sampling_interval",
                "last_actual_time",
            ):
                setattr(self, name, getattr(core, name))
            return result

        if need_gradient and self._design is None:
            raise ValueError(
                "BroadbandTDAObjective gradient evaluation requires a design region"
            )
        if (
            need_gradient
            and self._uses_simulation_spec
            and self._simulation_spec.m != self._configured_simulation_m
        ):
            raise ValueError(
                "SimulationSpec.m must not change after "
                "BroadbandTDAObjective construction"
            )
        if (
            need_gradient
            and (
                self._has_regional_targets
                or self._has_flux_targets
                or self._has_eigenmode_targets
            )
            and not self._uses_simulation_spec
        ):
            target_name = (
                "EigenmodeCoefficientTarget"
                if (
                    self._has_eigenmode_targets
                    and not self._has_flux_targets
                    and not self._has_regional_targets
                )
                else (
                    "FluxTarget"
                    if (self._has_flux_targets and not self._has_regional_targets)
                    else "regional FieldTarget"
                )
            )
            raise ValueError(
                f"{target_name} gradient evaluation requires "
                "simulation=SimulationSpec(...)"
            )
        forward_sources = self._forward_sources_for_evaluation()
        _apply_design_update(self.update_design, x)
        restart_forward = need_gradient and _can_restart_forward(
            self._simulation_spec,
            self.sim_factory,
            near2far=bool(self._near2far_targets),
        )
        if need_gradient and self._near2far_targets and not restart_forward:
            raise ValueError(
                "Near2FarTarget gradients require a restart-safe SimulationSpec"
            )
        indexed_source_mask = (self._uses_simulation_spec,) * len(
            self._monitor_target_positions
        )
        if self.chunk_balancer is not None:
            self.last_source_boundary_decision = (
                self.chunk_balancer.prepare_initial_layout(
                    self._run_spec,
                    adjoint_source_positions=self._monitor_target_positions,
                    indexed_source_mask=indexed_source_mask,
                    forward_sources=forward_sources,
                )
            )

        native_history = None
        native_accumulator = None
        sim_fwd = None
        sim_adj = None
        fwd_monitor = None
        eigenmode_overlap_monitors = None
        adjoint_indexed_stencils = None
        distributed_history_layout = None
        distributed_history_active = False
        self.last_target_history_mode = "full_history"
        self.last_target_history_layout = None
        streaming_eigenmode_overlap = bool(
            self._uses_simulation_spec
            and self._eigenmode_target_mask
            and all(self._eigenmode_target_mask)
        )
        try:
            balance_enabled = bool(
                need_gradient
                and self.chunk_balancer is not None
                and getattr(
                    self.chunk_balancer,
                    "needs_rebalance",
                    not getattr(self.chunk_balancer, "is_frozen", False),
                )
            )
            balance_wall_start = time.perf_counter() if balance_enabled else None
            sim_fwd = self._make_forward_simulation(forward_sources)
            far_observations = ()
            if self._near2far_targets:
                from .near2far import (
                    add_near2far_monitors,
                    read_farfields,
                    default_farfield_objective,
                    farfield_adjoint_sources,
                    selected_farfield,
                )

                near_monitors = add_near2far_monitors(
                    sim_fwd,
                    self._near2far_targets,
                    self.max_frequency,
                    chunk_layout=self._simulation_spec.chunk_layout,
                )
            _validate_meep_symmetries(sim_fwd)
            if (
                need_gradient
                and getattr(sim_fwd, "symmetries", ())
                and (not self._uses_simulation_spec or not all(indexed_source_mask))
            ):
                raise ValueError(
                    "Mirror gradients require direct SimulationSpec and exact indexed adjoint sources"
                )
            is_cylindrical = _is_cylindrical_simulation(sim_fwd)
            forward_mode = getattr(sim_fwd, "m", 0)
            forward_mode = 0 if forward_mode is None else forward_mode
            if is_cylindrical:
                for target_index, target_positions in enumerate(self.target_positions):
                    if self._mixed_surface_target_mask[target_index]:
                        continue
                    for target_position in target_positions:
                        _validate_cylindrical_target_position(target_position)
            if need_gradient and is_cylindrical and not self._uses_simulation_spec:
                raise ValueError(
                    "cylindrical gradient evaluation requires "
                    "simulation=SimulationSpec(...)"
                )
            self._resolve_runtime_surface_coordinate_system(is_cylindrical)
            _validate_field_components(
                (component for component, _ in self._monitor_groups), is_cylindrical
            )
            if (
                (self._has_flux_targets or self._has_eigenmode_targets)
                and _is_cartesian_2d_simulation(sim_fwd)
                and any(
                    abs(float(normal.z)) > 0.0
                    for normal, is_surface in zip(
                        self.target_normals,
                        self._mixed_surface_target_mask,
                    )
                    if is_surface
                )
            ):
                raise ValueError(
                    "2D flux and eigenmode target normals must lie in the x-y plane"
                )
            if need_gradient and is_cylindrical:
                if forward_mode not in (-1, 0, 1):
                    raise ValueError("cylindrical gradients require m=-1, 0, or +1")
                for target_component, monitor_position, target_index, has_weight in zip(
                    self._monitor_target_components,
                    self._monitor_target_positions,
                    self._monitor_sample_target_indices,
                    self._monitor_has_weight,
                ):
                    if self._mixed_surface_target_mask[target_index]:
                        continue
                    _validate_cylindrical_axis_target(
                        target_component,
                        forward_mode,
                        monitor_position,
                        has_weight,
                    )
            dt = self.time_step(sim_fwd)
            _warn_if_target_in_pml(self, sim_fwd, self._monitor_target_positions)
            run_history_dtype = history_storage_dtype(
                sim_fwd,
                self.history_dtype,
            )
            if need_gradient:
                gradient_components = _native_design_components(
                    sim_fwd, self._design, self.gradient_components
                )
                gradient_scale = _native_design_gradient_scale(sim_fwd, self._design)
                native_history = _NativeDesignHistorySet(
                    self._design,
                    gradient_components,
                    run_history_dtype,
                    lambda shape: self._make_history_memmap(
                        shape,
                        dtype=run_history_dtype,
                    ),
                )
            if self.dt != dt:
                self._configure_time_grid(dt)
            if self._has_eigenmode_targets and any(
                fields is None
                for target, fields in zip(
                    self._temporal_targets,
                    self._reference_mode_fields,
                )
                if isinstance(target, EigenmodeCoefficientTarget)
            ):
                reference_mode_fields = list(self._reference_mode_fields)
                profiles_by_target = {}
                for target_index, target in enumerate(self._temporal_targets):
                    if (
                        isinstance(target, EigenmodeCoefficientTarget)
                        and reference_mode_fields[target_index] is None
                    ):
                        key = id(target)
                        if key not in profiles_by_target:
                            profiles_by_target[key] = sample_reference_mode(
                                sim_fwd, target
                            )
                        reference_mode_fields[target_index] = profiles_by_target[key]
                self._reference_mode_fields = tuple(reference_mode_fields)
            eigenmode_projection_weights = None
            if streaming_eigenmode_overlap:
                eigenmode_projection_weights = tuple(
                    _coefficient_projection_weights(
                        self._reference_mode_fields[target_index],
                        self.target_normals[target_index],
                        self._temporal_spatial_weights[target_index],
                        cylindrical=self._is_cylindrical,
                        components=self._temporal_targets[
                            target_index
                        ]._selected_components,
                    )
                    for target_index in range(len(self.wavelength_bands))
                )
            sampling_interval = self._resolve_sampling_interval(dt)
            self.last_sampling_interval = sampling_interval
            dt_eff = dt * sampling_interval
            run_until = _aligned_run_until(
                self.run_time,
                dt=dt,
                sampling_interval=(
                    sampling_interval if need_gradient or self._near2far_targets else 1
                ),
            )
            monitor_times = []
            forward_sampling_interval = sampling_interval if need_gradient else 1
            use_native_forward = hasattr(
                getattr(sim_fwd, "fields", None),
                "this",
            )
            distributed_history_active = bool(
                use_native_forward and self._uses_distributed_builtin_target_history()
            )
            if distributed_history_active:
                self.last_target_history_mode = "distributed"
            if use_native_forward:
                native_fine_step_count = _native_forward_step_count(
                    sim_fwd,
                    run_until,
                    forward_sampling_interval,
                )
                n_expected = native_fine_step_count // forward_sampling_interval + 1
                n_monitor_expected = native_fine_step_count + 1
            else:
                n_expected = int(np.ceil(run_until / dt_eff)) + 8
                n_monitor_expected = int(np.ceil(run_until / dt)) + 8
            monitor_history = (
                None
                if distributed_history_active
                else np.empty(
                    (
                        n_monitor_expected,
                        (
                            2 * len(self.wavelength_bands)
                            if streaming_eigenmode_overlap
                            else len(self._monitor_target_positions)
                        ),
                    ),
                    dtype=(
                        np.complex128
                        if streaming_eigenmode_overlap
                        else run_history_dtype
                    ),
                )
            )
            fwd_monitor = {
                "groups": None,
                "overlaps": None,
                "overlap_stencils": None,
            }
            fwd_count = {"value": 0}
            sample_count = {"value": 0}
            balance_timing = {"extra_seconds": 0.0}

            def prepare_fwd_monitors(sim, native_group_histories=False):
                nonlocal distributed_history_layout
                if streaming_eigenmode_overlap and fwd_monitor["overlaps"] is None:
                    overlap_monitors = []
                    overlap_stencils_by_band = []
                    for target_index, (
                        electric_weights,
                        magnetic_weights,
                    ) in enumerate(eigenmode_projection_weights):
                        overlap_monitor = FastEigenmodeOverlapMonitor(
                            sim,
                            self.target_positions[target_index],
                            electric_weights,
                            magnetic_weights,
                        )
                        overlap_stencils = overlap_monitor.indexed_transpose_stencils()
                        for component, stencil in overlap_stencils.items():
                            _validate_indexed_monitor_support(
                                sim,
                                (component,) * len(self.target_positions[target_index]),
                                stencil[0],
                                positions=self.target_positions[target_index],
                                weights=self._temporal_spatial_weights[
                                    target_index
                                ].ravel(),
                            )
                        overlap_monitors.append(overlap_monitor)
                        overlap_stencils_by_band.append(overlap_stencils)
                    fwd_monitor["overlaps"] = tuple(overlap_monitors)
                    fwd_monitor["overlap_stencils"] = tuple(overlap_stencils_by_band)
                elif not streaming_eigenmode_overlap and fwd_monitor["groups"] is None:
                    fwd_monitor["groups"] = []
                    for target_component, target_indices in self._monitor_groups:
                        indices = np.asarray(target_indices, dtype=np.intp)
                        positions = [
                            self._monitor_target_positions[index]
                            for index in target_indices
                        ]
                        monitor = FastPointMonitor(sim, target_component, positions)
                        indexed_stencil = monitor.indexed_transpose_stencil()
                        _validate_indexed_monitor_support(
                            sim,
                            (target_component,) * len(target_indices),
                            indexed_stencil[0],
                            positions=positions,
                            weights=(
                                self._monitor_has_weight[indices]
                                if is_cylindrical
                                else ()
                            ),
                        )
                        group = {
                            "indices": indices,
                            "monitor": monitor,
                            "indexed_stencil": indexed_stencil,
                        }
                        if native_group_histories and not distributed_history_active:
                            consecutive = np.array_equal(
                                indices,
                                np.arange(
                                    int(indices[0]),
                                    int(indices[0]) + len(indices),
                                    dtype=np.intp,
                                ),
                            )
                            if consecutive:
                                group["history"] = monitor_history[
                                    :, int(indices[0]) : int(indices[-1]) + 1
                                ]
                            else:
                                group["history"] = np.empty(
                                    (n_monitor_expected, len(target_indices)),
                                    dtype=run_history_dtype,
                                )
                        elif not distributed_history_active:
                            group["values"] = np.empty(
                                len(target_indices),
                                dtype=run_history_dtype,
                            )
                        fwd_monitor["groups"].append(group)
                    if distributed_history_active:
                        distributed_history_layout = (
                            self._configure_distributed_monitor_histories(
                                fwd_monitor["groups"],
                                row_count=n_monitor_expected,
                                dtype=run_history_dtype,
                            )
                        )

            if use_native_forward:
                native_setup_start = time.perf_counter() if balance_enabled else None
                prepare_fwd_monitors(
                    sim_fwd,
                    native_group_histories=(not streaming_eigenmode_overlap),
                )
                if streaming_eigenmode_overlap:
                    monitor_bindings = tuple(
                        (
                            overlap_monitor,
                            monitor_history[:, 2 * band_index : 2 * band_index + 2],
                        )
                        for band_index, overlap_monitor in enumerate(
                            fwd_monitor["overlaps"]
                        )
                    )
                else:
                    monitor_bindings = tuple(
                        (group["monitor"], group["history"])
                        for group in fwd_monitor["groups"]
                    )
                native_setup_seconds = (
                    time.perf_counter() - native_setup_start if balance_enabled else 0.0
                )
                (
                    sample_count["value"],
                    fwd_count["value"],
                    monitor_times,
                    native_forward_seconds,
                ) = _run_native_forward_loop(
                    sim_fwd,
                    monitor_bindings,
                    native_history if need_gradient else None,
                    run_until=run_until,
                    sampling_interval=forward_sampling_interval,
                    fine_step_count=native_fine_step_count,
                )
                del monitor_bindings
                if not streaming_eigenmode_overlap and not distributed_history_active:
                    for group in fwd_monitor["groups"]:
                        if not np.shares_memory(
                            monitor_history,
                            group["history"],
                        ):
                            monitor_history[:, group["indices"]] = group["history"]
                        del group["history"]
                    del group
                if balance_enabled:
                    balance_timing["extra_seconds"] += (
                        native_setup_seconds + native_forward_seconds
                    )

            def record_fwd_impl(sim):
                nonlocal monitor_history
                sample_index = sample_count["value"]
                if sample_index >= monitor_history.shape[0]:
                    grown_history = np.empty(
                        (
                            2 * monitor_history.shape[0],
                            monitor_history.shape[1],
                        ),
                        dtype=monitor_history.dtype,
                    )
                    grown_history[:sample_index] = monitor_history
                    monitor_history = grown_history
                prepare_fwd_monitors(sim)
                monitor_row = monitor_history[sample_index]
                if streaming_eigenmode_overlap:
                    for band_index, overlap_monitor in enumerate(
                        fwd_monitor["overlaps"]
                    ):
                        overlap_monitor.sample_history_into(
                            monitor_row[2 * band_index : 2 * band_index + 2]
                        )
                else:
                    for group in fwd_monitor["groups"]:
                        group["monitor"].sample_history_into(group["values"])
                        monitor_row[group["indices"]] = group["values"]
                monitor_times.append(
                    _sample_time_from_simulation(sim, sample_index, self.dt)
                )
                if need_gradient and sample_count["value"] % sampling_interval == 0:
                    native_history.sample_forward(
                        sim,
                        fwd_count["value"],
                        n_expected,
                    )
                    fwd_count["value"] += 1
                sample_count["value"] += 1

            if not use_native_forward:
                record_fwd = record_fwd_impl
                if balance_enabled:

                    def record_fwd(sim):
                        start = time.perf_counter()
                        try:
                            record_fwd_impl(sim)
                        finally:
                            balance_timing["extra_seconds"] += (
                                time.perf_counter() - start
                            )

                sim_fwd.run(record_fwd, until=run_until)
            actual_time = sim_fwd.round_time()
            source_time = _adjoint_source_time(sim_fwd)
            if not distributed_history_active:
                monitor_history = monitor_history[: sample_count["value"]]
            if distributed_history_active:
                pass
            elif streaming_eigenmode_overlap:
                eigenmode_overlap_monitors = fwd_monitor["overlaps"]
                monitor_history = eigenmode_overlap_monitors[0].reduce_history(
                    monitor_history
                )
            else:
                # Every component group uses the same active Meep communicator.
                # Reduce the packed history once instead of reducing per group.
                monitor_history = fwd_monitor["groups"][0]["monitor"].reduce_history(
                    monitor_history
                )
                monitor_history = np.asarray(
                    monitor_history,
                    dtype=run_history_dtype,
                )
            full_monitor_times = np.asarray(monitor_times, dtype=float)
            if need_gradient:
                fwd_histories = native_history.finish_forward(fwd_count["value"])
                fine_step_count = sample_count["value"] - 1
                expected_history_rows = fine_step_count // sampling_interval + 1
                if fine_step_count % sampling_interval != 0 or any(
                    history.shape[0] != expected_history_rows
                    for history in fwd_histories.values()
                ):
                    raise RuntimeError(
                        "forward callback count is not aligned with sampling_interval"
                    )
            monitor_stop = _monitor_history_stop(
                full_monitor_times,
                self.run_time,
            )
            if distributed_history_active:
                self._reduce_replicated_monitor_histories(
                    distributed_history_layout,
                    monitor_stop,
                )
            else:
                monitor_history = monitor_history[:monitor_stop]
            monitor_times = full_monitor_times[:monitor_stop]
            if streaming_eigenmode_overlap and need_gradient:
                adjoint_indexed_stencils = fwd_monitor["overlap_stencils"]
            elif need_gradient and any(indexed_source_mask):
                adjoint_indexed_stencils = [None] * len(self._monitor_target_positions)
                for group in fwd_monitor["groups"]:
                    if not any(
                        indexed_source_mask[target_index]
                        for target_index in group["indices"]
                    ):
                        continue
                    offsets, source_data, source_weights = group["indexed_stencil"]
                    if offsets.shape != (len(group["indices"]) + 1,):
                        raise RuntimeError(
                            "BroadbandTDAObjective indexed monitor "
                            "stencil count does not match its targets"
                        )
                    for group_index, target_index in enumerate(group["indices"]):
                        if not indexed_source_mask[target_index]:
                            continue
                        adjoint_indexed_stencils[target_index] = (
                            source_data[
                                int(offsets[group_index]) : int(
                                    offsets[group_index + 1]
                                )
                            ],
                            source_weights[
                                int(offsets[group_index]) : int(
                                    offsets[group_index + 1]
                                )
                            ],
                        )
            fwd_timing = (
                self.chunk_balancer.capture_timing(sim_fwd) if balance_enabled else None
            )
            if self._near2far_targets:
                near_fields = read_farfields(
                    sim_fwd, near_monitors, self._near2far_targets
                )
                far_observations = tuple(
                    selected_farfield(target, field, is_cylindrical)
                    for target, field in zip(self._near2far_targets, near_fields)
                )
                self.last_far_fields = tuple(f.copy() for f in near_fields)
                self.last_actual_time = actual_time
            fwd_monitor["groups"] = None
            fwd_monitor["overlaps"] = None
            fwd_monitor["overlap_stencils"] = None
            if native_history is not None:
                native_history.release_forward(
                    keep_material_plans=restart_forward and not is_cylindrical
                )
            if not restart_forward:
                sim_fwd.reset_meep()
                sim_fwd = None
            gc.collect()

            filtered_monitors = None
            filtered_adjoint_signals = None
            if self.objective is not None:
                filtered = self._joint_filtered_histories(
                    monitor_history, streaming_eigenmode_overlap
                )
                callback_error = None
                try:
                    total_fom, filtered_adjoint_signals, near_covectors = (
                        self._joint_observation_pullbacks(
                            filtered,
                            streaming_eigenmode_overlap,
                            far_observations,
                            need_gradient,
                        )
                    )
                except Exception as exc:
                    callback_error = exc
                self._synchronize_distributed_target_error(
                    callback_error, "joint objective"
                )
                del filtered
            elif distributed_history_active:
                band_objectives = self._distributed_builtin_band_objectives(
                    distributed_history_layout
                )
            elif streaming_eigenmode_overlap:
                callback_error = None
                try:
                    band_objectives, filtered_adjoint_signals = (
                        self._eigenmode_fom_values_and_overlap_covectors(
                            monitor_history,
                            need_gradient=need_gradient,
                        )
                    )
                except Exception as exc:
                    callback_error = exc
                self._synchronize_distributed_target_error(
                    callback_error, "modal objective"
                )
            elif self._uses_deduplicated_monitors:
                band_objectives = self._distributed_deduplicated_band_objectives(
                    monitor_history
                )
            else:
                filtered_monitors = self._distributed_filter_monitor_signals(
                    monitor_history
                )
                callback_error = None
                try:
                    band_objectives, filtered_adjoint_signals = (
                        self._band_fom_values_and_adjoint_signals(
                            filtered_monitors,
                            need_gradient=need_gradient,
                        )
                    )
                except Exception as exc:
                    callback_error = exc
                self._synchronize_distributed_target_error(
                    callback_error, "band objective"
                )
            if self.objective is None:
                total_fom = float(np.sum(band_objectives))
                if self._near2far_targets:
                    near_value, near_covectors = _objective_value_and_grad(
                        self,
                        default_farfield_objective(
                            self._near2far_targets, is_cylindrical
                        ),
                        far_observations,
                        dt,
                        need_gradient=need_gradient,
                    )
                    total_fom += near_value
                    if not np.isfinite(total_fom):
                        raise ValueError("mixed near-to-far objective must be finite")
            self.last_total_fom = total_fom
            if self._near2far_targets and need_gradient:
                near_sources = farfield_adjoint_sources(
                    sim_fwd,
                    near_monitors,
                    self._near2far_targets,
                    near_fields,
                    near_covectors,
                    source_time,
                )
            if not need_gradient:
                return total_fom, None
            histories_too_short = any(
                history.shape[0] < 2 for history in fwd_histories.values()
            )
            if histories_too_short:
                raise RuntimeError(
                    "BroadbandTDAObjective gradient requires at least two field samples. "
                    "Increase t_final or decrease sampling_interval"
                )
            if monitor_times.shape[0] < 4:
                raise RuntimeError(
                    "BroadbandTDAObjective gradient requires at least four monitor samples "
                    "for cubic adjoint-source interpolation. Increase t_final"
                )

            preprocess_start = time.perf_counter() if balance_enabled else None
            distributed_adjoint_histories = None
            if distributed_history_active:
                distributed_adjoint_histories = (
                    self._distributed_builtin_adjoint_histories(
                        distributed_history_layout,
                    )
                )
                adj_signals = None
            elif streaming_eigenmode_overlap:
                adj_signals = self._filter_transpose_eigenmode_overlap_covectors(
                    filtered_adjoint_signals,
                )
            elif self._uses_deduplicated_monitors and self.objective is None:
                adj_signals = self._distributed_deduplicated_adjoint_signals(
                    monitor_history,
                )
            else:
                adj_signals = self._filter_transpose_adjoint_signals(
                    filtered_adjoint_signals,
                )
                if self._uses_deduplicated_monitors:
                    # Sum all band entries mapping to the same physical source.
                    unique = np.zeros(monitor_history.shape, dtype=adj_signals.dtype)
                    for j, channel in enumerate(self._flat_to_monitor_indices):
                        unique[:, channel] += adj_signals[:, j]
                    adj_signals = unique
            del filtered_adjoint_signals
            if not distributed_history_active:
                del monitor_history
            del filtered_monitors
            if balance_enabled:
                balance_timing["extra_seconds"] += (
                    time.perf_counter() - preprocess_start
                )
            if distributed_history_active:
                for group in distributed_history_layout["groups"]:
                    group["history"] = None
                adjoint_sources, adjoint_midpoint = self._distributed_adjoint_sources(
                    distributed_history_layout,
                    distributed_adjoint_histories,
                    adjoint_indexed_stencils,
                    monitor_times,
                    source_time,
                    dt,
                )
                distributed_adjoint_histories = None
            elif streaming_eigenmode_overlap:
                adjoint_sources = self._eigenmode_adjoint_sources(
                    eigenmode_overlap_monitors,
                    adjoint_indexed_stencils,
                    adj_signals,
                    monitor_times,
                    source_time,
                    dt,
                )
                adjoint_midpoint = False
                del adj_signals
            else:
                source_parity = np.asarray(
                    [
                        -1.0 if mp.is_magnetic(component) else 1.0
                        for component in self._monitor_target_components
                    ]
                )
                adj_signals = source_parity[np.newaxis, :] * adj_signals[::-1]
                t_array = source_time + 0.5 * dt - monitor_times[::-1]
                active_source_indices = [
                    sample_index
                    for sample_index in range(len(self._monitor_target_positions))
                    if (
                        adjoint_indexed_stencils is None
                        or adjoint_indexed_stencils[sample_index] is None
                        or len(adjoint_indexed_stencils[sample_index][0]) != 0
                    )
                ]
                base_source_functions = dict(
                    zip(
                        active_source_indices,
                        _tabulated_cubic_sources(
                            t_array,
                            adj_signals[:, active_source_indices],
                        ),
                    )
                )
                magnetic_indices = [
                    sample_index
                    for sample_index in active_source_indices
                    if mp.is_magnetic(self._monitor_target_components[sample_index])
                ]
                if t_array.size >= 4:
                    shifted_source_functions = {
                        sample_index: _shift_tabulated_cubic_source(
                            base_source_functions[sample_index],
                            0.5 * dt,
                        )
                        for sample_index in magnetic_indices
                    }
                else:
                    shifted_source_functions = dict(
                        zip(
                            magnetic_indices,
                            _tabulated_cubic_sources(
                                t_array + 0.5 * dt,
                                adj_signals[:, magnetic_indices],
                            ),
                        )
                    )
                adjoint_sources = []
                for sample_index, (
                    target_component,
                    monitor_position,
                ) in enumerate(
                    zip(
                        self._monitor_target_components,
                        self._monitor_target_positions,
                    )
                ):
                    indexed_stencil = (
                        None
                        if adjoint_indexed_stencils is None
                        else adjoint_indexed_stencils[sample_index]
                    )
                    if indexed_stencil is not None and len(indexed_stencil[0]) == 0:
                        continue
                    adj_source_func = (
                        shifted_source_functions[sample_index]
                        if mp.is_magnetic(target_component)
                        else base_source_functions[sample_index]
                    )
                    adjoint_sources.extend(
                        _adjoint_point_sources(
                            mp.CustomSource(src_func=adj_source_func),
                            target_component,
                            monitor_position,
                            indexed_stencil,
                        )
                    )
                adjoint_midpoint = False
                del adj_signals, t_array

            if self._near2far_targets:
                adjoint_sources.extend(near_sources)
            if restart_forward:
                if is_cylindrical and forward_mode != 0:
                    sim_fwd.change_m(-forward_mode)
                sim_adj = sim_fwd
                sim_fwd = None
                sim_adj.restart_fields()
                sim_adj.clear_dft_monitors()
                if balance_enabled:
                    # Meep timers are cumulative across field restarts.
                    sim_adj.fields.reset_timers()
                sim_adj.change_sources(adjoint_sources)
            elif is_cylindrical:
                sim_adj = self._run_spec.make(
                    adjoint_sources,
                    m=-forward_mode,
                )
            else:
                sim_adj = self._run_factory(adjoint_sources)
            _validate_meep_symmetries(sim_adj)
            _prepare_native_material(sim_adj, self._design)
            native_accumulator = _NativeDesignAccumulator(
                self._design,
                gradient_components,
                native_history.signatures,
                adjoint_midpoint,
            )
            if restart_forward and not is_cylindrical:
                native_accumulator.fields.update(
                    native_history.take_material_plans(sim_adj)
                )
            balance_timing["extra_seconds"] += _run_native_adjoint_loop(
                sim_adj,
                native_accumulator,
                fwd_histories,
                fine_step_count=fine_step_count,
                actual_time=actual_time,
                dt=dt,
                sampling_interval=sampling_interval,
                reconstruction_half_width=self.reconstruction_half_width,
                reconstruction_window=self.reconstruction_window,
                reconstruction_window_params=(self.reconstruction_window_params),
            )
            grad_grid = native_accumulator.reduce()
            native_accumulator.release()
            native_accumulator = None

            previous_timings = [fwd_timing] if balance_enabled else []
            if balance_enabled:
                self._run_spec.chunk_layout = self.chunk_balancer.rebalance(
                    sim_adj,
                    local_extra_work_seconds=balance_timing["extra_seconds"],
                    local_wall_seconds=time.perf_counter() - balance_wall_start,
                    previous_measurements=tuple(previous_timings),
                )
                self.last_chunk_balance = self.chunk_balancer.last_report
            sim_adj.reset_meep()
            sim_adj = None
            del fwd_histories

            gradient = (grad_grid * dt * gradient_scale).real.flatten()
            del grad_grid
            return total_fom, gradient
        finally:
            if native_accumulator is not None:
                native_accumulator.release()
            if native_history is not None:
                native_history.release_forward()
            if fwd_monitor is not None:
                fwd_monitor["groups"] = None
                fwd_monitor["overlaps"] = None
            eigenmode_overlap_monitors = None
            try:
                try:
                    if sim_adj is not None:
                        sim_adj.reset_meep()
                finally:
                    if sim_fwd is not None:
                        sim_fwd.reset_meep()
            finally:
                if native_history is not None:
                    native_history.cleanup_memmaps()

    def filter_monitor_signals(self, signals: np.ndarray) -> np.ndarray:
        """Apply one temporal bandpass filter to each monitor signal.

        Args:
            signals: Flat real or complex monitor history with shape
                `(n_time, total_raw_target_channels)`. The contiguous slice for
                target `i` is filtered by kernel `i`.

        Returns:
            Flat filtered history with all `n_time + kernel_length - 1` rows.
        """
        if self.dt is None:
            raise RuntimeError(
                "filter_monitor_signals requires dt, resolution, or a prior evaluation"
            )
        signals = np.asarray(signals)
        expected_width = len(self._flat_target_positions)
        if signals.ndim != 2 or signals.shape[1] != expected_width:
            raise ValueError(
                "signals must have shape (n_time, total_raw_target_channels)"
            )
        output_time_count = signals.shape[0] + self.kernel_length - 1
        output_dtype = signals.dtype
        if not np.issubdtype(output_dtype, np.inexact):
            output_dtype = np.result_type(output_dtype, np.float64)
        if any(np.iscomplexobj(kernel) for kernel in self.kernels):
            output_dtype = np.result_type(output_dtype, np.complex64)
        filtered = np.empty(
            (output_time_count, signals.shape[1]),
            dtype=output_dtype,
        )
        for band_index in range(len(self._target_slices)):
            band_history = self._raw_target_history(signals, band_index)
            filtered[:, self._target_slices[band_index]] = temporal_convolve_signal(
                band_history,
                self.kernels[band_index],
                self.dt,
            )
        return filtered

    def _distributed_filter_monitor_signals(self, signals: np.ndarray) -> np.ndarray:
        return self._distributed_target_transform(
            signals,
            lambda band_index: temporal_convolve_signal(
                self._raw_target_history(signals, band_index),
                self.kernels[band_index],
                self.dt,
            ),
            output_time_count=signals.shape[0] + self.kernel_length - 1,
        )
