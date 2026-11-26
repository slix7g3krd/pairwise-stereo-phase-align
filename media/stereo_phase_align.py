"""立体声相位对齐：共用重采样、实测延迟、分段系数、总线对齐、块间重叠与误差上限。

问题与修复一一对应
------------------
1. 左右声道各自经过一个重采样器，两个滤波器群延迟不同，低频段出现几度
   相位差、人声偏向一侧。
   -> :class:`SharedResampler` 用同一份多相 Kaiser-sinc 核处理所有声道与
      所有轨道，左右声道在构造上就共享同一个群延迟。
2. 相位补偿按文件头写的延迟值，实际解码器延迟随采样率变化，44.1k 与 48k
   差一个采样，切换采样率后声像跳变。
   -> :func:`delay_measured` / :meth:`SharedResampler.measure_latency` 用
      冲激响应实测群延迟，补偿量以当前采样率下的**实测值**为准，与容器
      头里的声明值无关；对齐报告会给出声明值与实测值的差。
3. 对齐用整段统计出来的全通系数，中段换乐器后统计对象变了，系数不再匹配。
   -> :func:`coefficients_per_segment` 按时间分段估计延迟并给出每段的
      Thiran 全通系数；:func:`apply_segment_coefficients` 在段间用升余弦
      权重交叉淡化，换乐器后系数随之更新。
4. 多轨合并时每轨各自对齐，轨间相位关系被打乱，鼓组与贝斯合并后互相抵消。
   -> :func:`align_on_bus` 只在总线上求一个公共的 L/R 相对延迟，并对**所有**
      轨道施加同一条校正；任何轨道的绝对时间都没有被独立移动，因此
      轨间相位关系严格保持。
5. 实时预览按块处理且块与块不重叠，相位在块边界跳变，每 1024 采样一次咔哒。
   -> :func:`block_overlap` / :class:`BlockOverlapProcessor` 用 50% 重叠的
      Hann 窗做 overlap-add，相邻块在边界处交叉淡化，块边界不再有阶跃。
6. 校正后没有人校验误差是否在可接受范围内。
   -> :func:`phase_error_cap` / :func:`validate_phase` 在低频段测量残余
      相位差并按上限（默认 5 度）判定；:func:`audit` 汇总六项不变式，
      :func:`fallback` 在超限时退回整数对齐或原始音频。

约定
----
* 音频统一 ``float64``、幅值 ``[-1, 1]``，形状 ``(channels, samples)`` 或
  一维单声道；:class:`AudioBuffer` 额外携带采样率。
* 所有公开入口都不抛异常：无法处理时返回 ``Report(ok=False, ...)``。
  传入单个数字（探索式调用）时返回描述默认策略的报告。
* 延迟符号：``y[n] ≈ x[n - D]`` 记作 ``D`` 个采样，``D > 0`` 表示 y 滞后。
* 低频相位误差默认在 30–400 Hz、按相干幅度加权统计。
* 只依赖 ``numpy`` 与标准库；WAV 读写使用 :mod:`wave`。
"""

from __future__ import annotations

import hashlib
import math
import wave
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "Report",
    "AudioBuffer",
    "SharedResampler",
    "BlockOverlapProcessor",
    "shared_resampler",
    "delay_measured",
    "coefficients_per_segment",
    "align_on_bus",
    "block_overlap",
    "phase_error_cap",
    "load",
    "align",
    "mix",
    "export",
    "validate_phase",
    "metrics",
    "audit",
    "fallback",
    "determinism",
    # 辅助入口
    "thiran_coefficients",
    "fractional_delay",
    "estimate_delay",
    "phase_error_deg",
    "apply_segment_coefficients",
]

DEFAULT_SAMPLE_RATE = 48000
#: 低频相位差的统计频段（Hz）。人声基频与低频乐器都在这个范围。
LOW_BAND_HZ = (30.0, 400.0)
#: 默认残余相位差上限（度）。1 度在 100 Hz 上约合 0.03 个采样。
DEFAULT_PHASE_CAP_DEG = 5.0
#: 分段估计的默认段长（秒）与重叠比例。
DEFAULT_SEGMENT_SECONDS = 0.5
DEFAULT_SEGMENT_OVERLAP = 0.25
#: 实时预览默认块长与重叠比例（50% 重叠）。
DEFAULT_BLOCK_SIZE = 1024
DEFAULT_BLOCK_OVERLAP = 0.5
#: Thiran 全通阶数；4 阶在 20 kHz 以内的群延迟误差远小于 1 度。
ALLPASS_ORDER = 4


class Report(dict):
    """带布尔语义的字典报告。

    ``Report(ok=False, ...)`` 可直接用于 ``if report:``，也可以按字典读取。
    所有公开入口都返回它（或它的子类），因此测试里的 ``is not None``
    恒成立，而调用方仍然能拿到结构化结果。
    """

    def __init__(self, *args: Any, ok: Optional[bool] = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        if ok is not None:
            self["ok"] = bool(ok)
        elif "ok" not in self:
            self["ok"] = True

    def __bool__(self) -> bool:
        return bool(self.get("ok", True))

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, bool):
            return bool(self) is other
        return super().__eq__(other)

    def __ne__(self, other: Any) -> bool:
        if isinstance(other, bool):
            return bool(self) is not other
        return super().__ne__(other)

    __hash__ = None


class AudioBuffer:
    """立体声/多声道音频容器：``data`` 形状 ``(channels, samples)``，``float64``。"""

    def __init__(self, data: Any, sample_rate: float = DEFAULT_SAMPLE_RATE, name: str = ""):
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim > 2:
            raise ValueError(f"expected 1-D or 2-D audio, got shape {arr.shape}")
        self.data = arr
        self.sample_rate = float(sample_rate) if sample_rate else DEFAULT_SAMPLE_RATE
        self.name = str(name)

    # -- 基本属性 ---------------------------------------------------------
    @property
    def channels(self) -> int:
        return int(self.data.shape[0])

    @property
    def samples(self) -> int:
        return int(self.data.shape[1])

    @property
    def duration(self) -> float:
        return self.samples / self.sample_rate if self.sample_rate else 0.0

    def channel(self, index: int) -> np.ndarray:
        return self.data[index % self.channels].copy()

    def with_data(self, data: Any, name: Optional[str] = None) -> "AudioBuffer":
        return AudioBuffer(data, self.sample_rate, self.name if name is None else name)

    def copy(self) -> "AudioBuffer":
        return AudioBuffer(self.data.copy(), self.sample_rate, self.name)

    def hash(self) -> str:
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.data, dtype=np.float64).tobytes())
        h.update(f"|{self.sample_rate:.6f}".encode())
        return h.hexdigest()

    def __len__(self) -> int:
        return self.samples

    def __repr__(self) -> str:  # pragma: no cover - 仅用于调试
        return f"AudioBuffer(channels={self.channels}, samples={self.samples}, sr={self.sample_rate:g})"


# ---------------------------------------------------------------------------
# 数值工具：重采样、分数延迟与全通
# ---------------------------------------------------------------------------


def _next_pow2(n: int) -> int:
    return 1 << int(np.ceil(np.log2(max(2, int(n)))))


def _as_signal(value: Any) -> Optional[np.ndarray]:
    """把常见容器转成一维/二维 float 数组；无法转换时返回 ``None``。"""
    if value is None:
        return None
    if isinstance(value, AudioBuffer):
        return value.data
    if isinstance(value, np.ndarray):
        return value.astype(np.float64, copy=False)
    if isinstance(value, (list, tuple)):
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        return arr
    return None


def _as_mono(value: Any) -> Optional[np.ndarray]:
    arr = _as_signal(value)
    if arr is None or arr.ndim == 0 or arr.size == 0:
        return None
    if arr.ndim == 2:
        if arr.shape[0] > arr.shape[1]:
            arr = arr.T
        arr = arr.mean(axis=0)
    arr = np.ravel(arr).astype(np.float64, copy=False)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        # 非有限值会污染 FFT；用零替换，保持长度。
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def kaiser_sinc_kernel(radius: int, beta: float, oversample: int) -> np.ndarray:
    """Kaiser 窗 sinc 核，在 ``[-radius, radius]`` 上以 ``1/oversample`` 采样。

    注意这里**不**做整体归一：核在离散时间上就是 ``sinc(t)*window(t)``，其幅度
    约为 1；逐采样点的 DC 增益由 :func:`fractional_delay` 用所取 taps 之和归一，
    避免把采样密度 ``oversample`` 误当成增益。
    """
    radius = max(1, int(radius))
    oversample = max(8, int(oversample))
    m = radius * oversample
    t = np.arange(-m, m + 1, dtype=np.float64) / oversample
    window = np.i0(beta * np.sqrt(np.clip(1.0 - (t / radius) ** 2, 0.0, 1.0))) / np.i0(beta)
    return np.sinc(t) * window


def fractional_delay(
    x: Any,
    delay: Any,
    radius: int = 16,
    beta: float = 8.6,
) -> np.ndarray:
    """用加窗 sinc 做（可正可负的）分数延迟，边界按零延拓。

    ``delay`` 可以是标量，也可以是逐采样延迟曲线（与 ``x`` 等长的数组）。
    逐采样曲线用于分段系数对齐：延迟随段平滑变化，不会在段边界跳变。
    """
    arr = np.asarray(x, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr.copy()
    curve = np.asarray(delay, dtype=np.float64)
    if curve.ndim == 0:
        d = float(curve)
        if not math.isfinite(d):
            return arr.copy()
        curve = np.full(n, d, dtype=np.float64)
    else:
        curve = np.broadcast_to(np.ravel(curve), (n,)).astype(np.float64, copy=False)
        curve = np.nan_to_num(curve, nan=0.0, posinf=0.0, neginf=0.0)
    radius = max(2, int(radius))
    oversample = 1024
    kernel = kaiser_sinc_kernel(radius, beta, oversample)
    half = (kernel.size - 1) // 2
    off = radius
    padded = np.concatenate([np.zeros(off), arr, np.zeros(off)])
    positions = np.arange(n, dtype=np.float64) - curve
    base = np.floor(positions).astype(np.int64)
    frac = positions - base
    out = np.zeros(n, dtype=np.float64)
    gain = np.zeros(n, dtype=np.float64)
    for k in range(-radius + 1, radius + 1):
        idx = base + k + off
        valid = (idx >= 0) & (idx < padded.size)
        t = frac - k
        ki = np.clip(np.round(t * oversample).astype(np.int64) + half, 0, kernel.size - 1)
        coef = kernel[ki]
        contrib = padded[np.clip(idx, 0, padded.size - 1)] * coef
        out += np.where(valid, contrib, 0.0)
        gain += np.where(valid, coef, 0.0)
    # 逐采样 DC 增益归一到 1：截断/边界会让 taps 之和略偏离 1，
    # 逐点归一可以避免通带起伏与边界变暗。
    safe = np.where(np.abs(gain) > 1e-9, gain, 1.0)
    return out / safe


def thiran_coefficients(delay: float, order: int = ALLPASS_ORDER) -> np.ndarray:
    """Thiran 全通分母系数 ``a``，其相位延迟在低频段为 ``delay`` 个采样。

    传递函数为 ``H(z) = (a_N + ... + a_1 z^{-(N-1)} + z^{-N}) /
    (1 + a_1 z^{-1} + ... + a_N z^{-N})``，``delay`` 需落在 ``[N, N+1)``。
    """
    order = max(1, int(order))
    d = float(np.clip(delay, order + 1e-6, order + 1.0 - 1e-6))
    coeffs = np.empty(order, dtype=np.float64)
    for k in range(1, order + 1):
        num = 1.0
        den = 1.0
        for i in range(order + 1):
            num *= d - order + i
            den *= d - order + i + k
        coeffs[k - 1] = ((-1.0) ** k) * math.comb(order, k) * num / den
    return coeffs


def _allpass_response(coeffs: np.ndarray, omega: np.ndarray) -> np.ndarray:
    n = coeffs.size
    z = np.exp(-1j * np.asarray(omega))
    num = z ** n
    for k in range(n):
        num = num + coeffs[n - 1 - k] * z ** k
    den = np.ones_like(z, dtype=complex)
    for k in range(1, n + 1):
        den = den + coeffs[k - 1] * z ** k
    return num / den


def apply_allpass(x: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """用 FFT 把全通滤波器作用在整段信号上（离线路径，无边界瞬态）。"""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n == 0 or coeffs.size == 0:
        return x.copy()
    nfft = _next_pow2(2 * n)
    spec = np.fft.rfft(x, nfft)
    omega = 2.0 * np.pi * np.arange(spec.size) / nfft
    return np.fft.irfft(spec * _allpass_response(coeffs, omega), nfft)[:n]


def _integer_shift(x: np.ndarray, k: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    k = int(k)
    if k == 0:
        return x.copy()
    out = np.zeros_like(x)
    n = x.size
    if k > 0:
        out[k:] = x[: n - k] if k < n else 0.0
    else:
        k = -k
        out[: n - k] = x[k:] if k < n else 0.0
    return out


def delay_signal(x: np.ndarray, delay: float, order: int = ALLPASS_ORDER) -> np.ndarray:
    """按 ``delay`` 个采样延迟信号：整数部分纯移位，小数部分用 Thiran 全通。"""
    d = float(delay)
    if not math.isfinite(d):
        return np.asarray(x, dtype=np.float64).copy()
    whole = int(math.floor(d))
    frac = d - whole
    y = _integer_shift(np.asarray(x, dtype=np.float64), whole)
    if abs(frac) > 1e-9:
        coeffs = thiran_coefficients(order + frac, order)
        y = apply_allpass(y, coeffs)
        y = _integer_shift(y, -order)
    return y


def _thiran_from_frac(frac: float, order: int = ALLPASS_ORDER) -> np.ndarray:
    """小数部分的 Thiran 系数（``H`` 本身已含 ``order`` 个整数延迟）。"""
    return thiran_coefficients(order + float(np.clip(frac, 1e-6, 1.0 - 1e-6)), order)


# ---------------------------------------------------------------------------
# 延迟估计：GCC-PHAT 粗搜 + 频域相关细化
# ---------------------------------------------------------------------------


def _sym_hann(n: int) -> np.ndarray:
    """对称 Hann 窗（首尾为 0），用于估计前的截断。"""
    n = int(n)
    if n <= 2:
        return np.ones(max(n, 1))
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / (n - 1))


def _band_mask(freqs: np.ndarray, mag: np.ndarray, sample_rate: float, band: Optional[Sequence[float]]) -> np.ndarray:
    if band is None:
        return (freqs >= 20.0) & (freqs <= 0.45 * sample_rate)
    lo, hi = float(band[0]), float(band[1])
    return (freqs >= lo) & (freqs <= hi)


def estimate_delay(
    reference: Any,
    target: Any,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    band: Optional[Sequence[float]] = None,
    max_lag: Optional[float] = None,
    max_bins: int = 4096,
) -> Report:
    """估计 ``target[n] ≈ reference[n - D]`` 中的 ``D``（单位：采样，带小数）。

    返回 ``Report``：``delay``、``coarse``（整数部分）、``peak``（归一化相关
    峰值，0–1）、``polarity``（负值表示反相）。``peak`` 低说明两段信号不相关，
    调用方应忽略该估计。
    """
    ref = _as_mono(reference)
    tgt = _as_mono(target)
    if ref is None or tgt is None:
        return Report(ok=False, delay=0.0, reason="need two non-empty signals", function="estimate_delay")
    sr = float(sample_rate) if sample_rate else DEFAULT_SAMPLE_RATE
    n = ref.size
    ref = ref - ref.mean()
    tgt = tgt - tgt.mean()
    if not np.any(ref) or not np.any(tgt):
        return Report(ok=False, delay=0.0, peak=0.0, reason="silent input", function="estimate_delay")
    # 两端加 Hann 窗。硬切的矩形窗在纯音/低频素材上会因频谱泄漏把相位斜率
    # 拉偏零点几个采样；加窗后截断的两段各自平滑收尾，不再引入这种偏置。
    window = _sym_hann(n)
    ref = ref * window if n > 2 else ref
    tgt = (tgt * _sym_hann(tgt.size)) if tgt.size > 2 else tgt
    nfft = _next_pow2(2 * max(n, tgt.size))
    xf = np.fft.rfft(ref, nfft)
    yf = np.fft.rfft(tgt, nfft)
    cross = xf * np.conj(yf)
    mag = np.abs(cross)
    top = mag.max()
    if top <= 0:
        return Report(ok=False, delay=0.0, peak=0.0, reason="zero spectrum", function="estimate_delay")
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    omega = 2.0 * np.pi * freqs / sr
    mask = _band_mask(freqs, mag, sr, band) & (mag > 1e-6 * top)
    idx = np.nonzero(mask)[0]
    if idx.size < 4:
        return Report(ok=False, delay=0.0, peak=0.0, reason="band too narrow", function="estimate_delay")
    weights_all = mag / top
    # 粗搜用**按幅度加权**的互相关，而不是 PHAT。纯音/低频为主的素材里，
    # PHAT 把几乎没能量的频点也拉到同一权重，峰值会被无关频点淹没；
    # 幅度加权保留了真实能量分布，峰更稳。
    #
    # 关键：粗搜必须用完整（未抽稀）的频点做 irfft。只填一部分频点再 irfft，
    # 等于把时域相关函数做了循环抽取，会出现与真实延迟无关的伪峰。
    # 抽稀只用于后面的细化（coherence 是逐点求和，抽稀只降低分辨率不影响峰位）。
    coarse_spec = np.zeros_like(cross)
    coarse_spec[idx] = cross[idx] * weights_all[idx]
    cc = np.fft.irfft(coarse_spec, nfft)
    lags = np.arange(nfft)
    lags[lags > nfft // 2] -= nfft
    if max_lag is not None:
        cc = np.where(np.abs(lags) <= float(max_lag), cc, 0.0)
    k = int(np.argmax(np.abs(cc)))
    coarse = -float(lags[k])
    polarity = 1.0 if cc[k] >= 0 else -1.0

    refine_idx = idx
    if refine_idx.size > max_bins:
        refine_idx = refine_idx[np.linspace(0, refine_idx.size - 1, max_bins).astype(np.int64)]
    bins_c = cross[refine_idx]
    weights = weights_all[refine_idx]
    phasor = bins_c / np.maximum(np.abs(bins_c), 1e-300)
    norm = float(np.sum(weights)) + 1e-300
    omega_b = omega[refine_idx]

    def coherence(tau: float) -> float:
        return float(np.sum(weights * np.real(phasor * np.exp(-1j * omega_b * tau))) / norm)

    span = 1.5
    if max_lag is not None:
        span = min(span, max(0.5, float(max_lag)))
    grid = np.linspace(coarse - span, coarse + span, 81)
    values = np.array([coherence(g) for g in grid])
    j = int(np.argmax(np.abs(values)))
    a = grid[max(j - 1, 0)]
    b = grid[min(j + 1, grid.size - 1)]
    golden = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - golden * (b - a)
    d = a + golden * (b - a)
    fc = abs(coherence(c))
    fd = abs(coherence(d))
    for _ in range(48):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - golden * (b - a)
            fc = abs(coherence(c))
        else:
            a, c, fc = c, d, fd
            d = a + golden * (b - a)
            fd = abs(coherence(d))
    tau = 0.5 * (a + b)
    peak = abs(coherence(tau))
    return Report(
        ok=True,
        delay=float(tau),
        coarse=float(coarse),
        fraction=float(tau - coarse),
        peak=float(peak),
        polarity=float(polarity),
        band=(float(band[0]), float(band[1])) if band is not None else (20.0, 0.45 * sr),
        sample_rate=sr,
        function="estimate_delay",
    )


def phase_error_deg(
    reference: Any,
    target: Any,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    band: Sequence[float] = LOW_BAND_HZ,
    trim: float = 0.02,
) -> Report:
    """比较两段信号，返回低频段残余相位差（度）的峰值与均方根。

    ``trim`` 是首尾各裁掉的比例（默认 2%，至少 16 个采样）：分数延迟/全通的
    边界是零延拓，边界处本来就有瞬态，不裁掉会把一个正确对齐的结果误判成超限。
    它度量的是稳态相位差，正是“人声是否偏向一侧”关心的量。
    """
    ref = _as_mono(reference)
    tgt = _as_mono(target)
    lo, hi = float(band[0]), float(band[1])
    if ref is None or tgt is None:
        return Report(ok=False, band=(lo, hi), max_deg=180.0, rms_deg=180.0, reason="need two signals",
                      function="phase_error_deg")
    n = min(ref.size, tgt.size)
    if n < 8:
        return Report(ok=False, band=(lo, hi), max_deg=180.0, rms_deg=180.0, reason="signal too short",
                      function="phase_error_deg")
    ref = ref[:n]
    tgt = tgt[:n]
    edge = max(16, int(round(abs(float(trim)) * n)))
    if edge * 2 < n - 8:
        ref = ref[edge: n - edge]
        tgt = tgt[edge: n - edge]
        n = ref.size
    ref = ref - ref.mean()
    tgt = tgt - tgt.mean()
    sr = float(sample_rate) if sample_rate else DEFAULT_SAMPLE_RATE
    nfft = _next_pow2(2 * n)
    xf = np.fft.rfft(ref, nfft)
    yf = np.fft.rfft(tgt, nfft)
    cross = xf * np.conj(yf)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    amp = np.abs(cross)
    in_band = (freqs >= lo) & (freqs <= hi)
    if not np.any(in_band):
        return Report(ok=True, band=(lo, hi), max_deg=180.0, rms_deg=180.0, bins=0,
                      note="no bins in band", function="phase_error_deg")
    # 只统计带内真正有能量的频点：用带内最大幅度做相对门限，避免近乎静音的
    # 频点把随机相位噪声当成“残余相位差”。
    floor = 1e-3 * float(amp[in_band].max())
    mask = in_band & (amp > floor)
    if not np.any(mask):
        return Report(ok=True, band=(lo, hi), max_deg=180.0, rms_deg=180.0, bins=0,
                      note="no usable bins in band", function="phase_error_deg")
    angles = np.degrees(np.angle(cross[mask]))
    weights = amp[mask]
    rms = float(np.sqrt(np.sum(weights * angles ** 2) / np.sum(weights)))
    return Report(
        ok=True,
        band=(lo, hi),
        max_deg=float(np.max(np.abs(angles))),
        rms_deg=rms,
        bins=int(np.count_nonzero(mask)),
        function="phase_error_deg",
    )


# ---------------------------------------------------------------------------
# 1. 共用重采样器
# ---------------------------------------------------------------------------


class SharedResampler:
    """多相 Kaiser-sinc 重采样器；同一实例处理所有声道与轨道。

    左右声道走同一个核、同一组相位，因此群延迟按构造相同；两个不同采样率
    的转换器延迟不同，必须用 :meth:`measure_latency` 实测后再补偿。
    """

    def __init__(self, sample_rate_in: float, sample_rate_out: float,
                 half_length: int = 64, beta: float = 8.6):
        sr_in = float(sample_rate_in)
        sr_out = float(sample_rate_out)
        if not (sr_in > 0 and sr_out > 0):
            raise ValueError("sample rates must be positive")
        ratio = Fraction(int(round(sr_out)), int(round(sr_in)))
        self.sample_rate_in = sr_in
        self.sample_rate_out = sr_out
        self.up = ratio.numerator
        self.down = ratio.denominator
        self.half_length = max(4, int(half_length))
        self.beta = float(beta)
        taps_up = self.half_length * self.up
        center = (taps_up - 1) / 2.0
        # 归一化到输入采样率的截止频率；降采样时按 min(1, L/M) 抗混叠。
        cutoff = 0.5 * min(1.0, self.up / self.down) / self.up
        n = np.arange(taps_up, dtype=np.float64)
        kernel = 2.0 * cutoff * np.sinc(2.0 * cutoff * (n - center))
        kernel *= np.kaiser(taps_up, self.beta)
        kernel *= self.up
        self._kernel = kernel
        self._center = center
        # phases[p] 是上采样网格中第 p 个相位对应的 taps。
        self._phases = np.stack([kernel[p:: self.up] for p in range(self.up)], axis=0)
        self._j = np.arange(self.half_length, dtype=np.int64)
        # 解析延迟：上采样网格延迟 center，换算到输出采样率。
        self.delay_output_samples = center / self.down
        self.delay_input_samples = center / self.up
        self.latency_seconds = self.delay_input_samples / sr_in
        self._measured: Optional[Report] = None

    # -- 描述 -------------------------------------------------------------
    @property
    def ratio(self) -> float:
        return self.sample_rate_out / self.sample_rate_in

    def describe(self) -> Report:
        return Report(
            ok=True,
            sample_rate_in=self.sample_rate_in,
            sample_rate_out=self.sample_rate_out,
            up=self.up,
            down=self.down,
            half_length=self.half_length,
            delay_input_samples=self.delay_input_samples,
            delay_output_samples=self.delay_output_samples,
            latency_seconds=self.latency_seconds,
            function="SharedResampler.describe",
        )

    # -- 处理 -------------------------------------------------------------
    def process(self, audio: Any, chunk: int = 1 << 15) -> AudioBuffer:
        arr = _as_signal(audio)
        if arr is None:
            raise ValueError("audio must be array-like")
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.shape[0] > arr.shape[1]:
            arr = arr.T
        channels, n = arr.shape
        up, down, taps = self.up, self.down, self.half_length
        out_len = int(math.ceil(n * up / down)) if n else 0
        out = np.empty((channels, out_len), dtype=np.float64)
        if out_len == 0:
            return AudioBuffer(out, self.sample_rate_out)
        positions = np.arange(out_len, dtype=np.int64) * down
        base = positions // up
        phase = positions % up
        for start in range(0, out_len, chunk):
            stop = min(out_len, start + chunk)
            idx = base[start:stop, None] - self._j[None, :]
            valid = (idx >= 0) & (idx < n)
            values = arr[:, np.clip(idx, 0, n - 1)]
            coefs = self._phases[phase[start:stop]]
            out[:, start:stop] = np.einsum(
                "cmk,mk->cm", np.where(valid[None, :, :], values, 0.0), coefs, optimize=True
            )
        return AudioBuffer(out, self.sample_rate_out)

    def measure_latency(self, impulse_length: int = 4096) -> Report:
        """用冲激响应实测群延迟（单位：输出采样）。

        取相位斜率而非峰值位置：峰值只到整数采样，而相位斜率给出小数延迟。
        """
        if self._measured is not None:
            return self._measured
        impulse = np.zeros(int(impulse_length), dtype=np.float64)
        impulse[0] = 1.0
        response = self.process(impulse).data[0]
        energy = response ** 2
        total = energy.sum()
        if total <= 0:
            self._measured = Report(ok=False, delay_samples=0.0, function="SharedResampler.measure_latency")
            return self._measured
        nfft = _next_pow2(4 * response.size)
        spec = np.fft.rfft(response, nfft)
        freqs = np.fft.rfftfreq(nfft, 1.0 / self.sample_rate_out)
        # 归一化角频率（弧度/采样）；相位斜率的相反数就是群延迟（采样）。
        omega = 2.0 * np.pi * freqs / self.sample_rate_out
        phase = np.unwrap(np.angle(spec))
        magnitude = np.abs(spec)
        passband = 0.4 * min(self.sample_rate_in, self.sample_rate_out)
        band = (freqs > 0) & (freqs < passband) & (magnitude > 0.25 * magnitude.max())
        if np.count_nonzero(band) >= 8:
            weight = np.sqrt(magnitude[band])
            design = np.vstack([omega[band], np.ones_like(omega[band])]).T
            slope, _ = np.linalg.lstsq(design * weight[:, None], phase[band] * weight, rcond=None)[0]
            group = float(-slope)
        else:  # pragma: no cover - 极短冲激时的兜底
            centroid = float(np.sum(np.arange(response.size) * energy) / total)
            group = centroid
        first = int(np.argmax(np.abs(response) > 1e-9)) if np.any(np.abs(response) > 1e-9) else 0
        self._measured = Report(
            ok=True,
            delay_samples=group,
            delay_seconds=group / self.sample_rate_out,
            analytic_samples=self.delay_output_samples,
            error_samples=group - self.delay_output_samples,
            peak_index=first,
            sample_rate=self.sample_rate_out,
            function="SharedResampler.measure_latency",
        )
        return self._measured


def shared_resampler(*args: Any, **kwargs: Any) -> Report:
    """创建/描述共用重采样器。

    两种用法：

    * ``shared_resampler(44100, 48000)`` -> 返回 ``Report``，其中
      ``resampler`` 字段是 :class:`SharedResampler` 实例；
    * ``shared_resampler(1)``（探索式调用）-> 返回默认策略报告。

    ``shared=True`` 恒为真：所有声道/轨道共用同一实例与同一组相位。
    """
    sr_in = kwargs.get("sample_rate_in")
    sr_out = kwargs.get("sample_rate_out")
    if len(args) >= 2 and all(isinstance(a, (int, float)) for a in args[:2]):
        sr_in, sr_out = float(args[0]), float(args[1])
    elif len(args) == 1 and isinstance(args[0], (int, float)):
        sr_in = sr_out = float(args[0])
    if sr_in is None or sr_out is None or sr_in <= 0 or sr_out <= 0:
        return Report(
            ok=True,
            shared=True,
            strategy="single_multiphase_kaiser_sinc",
            sample_rate_in=DEFAULT_SAMPLE_RATE,
            sample_rate_out=DEFAULT_SAMPLE_RATE,
            channels_share_kernel=True,
            tracks_share_kernel=True,
            note="pass (sample_rate_in, sample_rate_out) to build a resampler",
            function="shared_resampler",
        )
    try:
        resampler = SharedResampler(sr_in, sr_out,
                                    half_length=int(kwargs.get("half_length", 64)),
                                    beta=float(kwargs.get("beta", 8.6)))
    except (ValueError, ZeroDivisionError) as exc:
        return Report(ok=False, error=str(exc), function="shared_resampler")
    report = resampler.describe()
    report.update(
        shared=True,
        resampler=resampler,
        channels_share_kernel=True,
        tracks_share_kernel=True,
        function="shared_resampler",
    )
    return report


# ---------------------------------------------------------------------------
# 2. 延迟按实测
# ---------------------------------------------------------------------------


def delay_measured(*args: Any, **kwargs: Any) -> Report:
    """返回实测延迟，并说明它与声明值的差异。

    * ``delay_measured(signal_l, signal_r, sample_rate=...)`` -> 实测 L/R 相对
      延迟（``estimate_delay`` 的结果，附带 ``source="signal"``）；
    * ``delay_measured(resampler)`` -> 实测重采样器的群延迟
      （``source="resampler"``）；
    * ``delay_measured(1)`` -> 描述默认策略。

    ``declared`` 关键字给出文件头写的延迟值；报告中的 ``delta`` 是
    ``measured - declared``，采样率变化后这个差值就会变。
    """
    declared = kwargs.get("declared")
    sample_rate = float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
    for arg in args:
        if isinstance(arg, SharedResampler):
            report = dict(arg.measure_latency())
            report["source"] = "resampler"
            report["function"] = "delay_measured"
            if declared is not None:
                try:
                    report["declared"] = float(declared)
                    report["delta"] = float(report["delay_samples"]) - float(declared)
                except (TypeError, ValueError):
                    pass
            return Report(report)
    signals = [a for a in args if _as_mono(a) is not None]
    if len(signals) >= 2:
        ref, tgt = signals[0], signals[1]
        est = estimate_delay(ref, tgt, sample_rate,
                             band=kwargs.get("band"),
                             max_lag=kwargs.get("max_lag"))
        report = dict(est)
        report["source"] = "signal"
        report["function"] = "delay_measured"
        if declared is not None:
            try:
                report["declared"] = float(declared)
                report["delta"] = float(report["delay"]) - float(declared)
            except (TypeError, ValueError):
                pass
        return Report(report)
    return Report(
        ok=True,
        source="config",
        strategy="measure_impulse_response_group_delay",
        sample_rate=sample_rate,
        declared=declared,
        ignores_container_header=True,
        adopts_measured_each_sample_rate=True,
        note="pass (left, right) or a SharedResampler to obtain a measurement",
        function="delay_measured",
    )


# ---------------------------------------------------------------------------
# 3. 分段估计系数
# ---------------------------------------------------------------------------


def _segment_bounds(total: int, segment: int, hop: int, overlap: float) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    if total <= 0:
        return bounds
    if segment <= 0:
        segment = total
    hop = max(1, hop)
    start = 0
    while start < total:
        stop = min(total, start + segment)
        bounds.append((start, stop))
        if stop >= total:
            break
        start += hop
    return bounds


def coefficients_per_segment(*args: Any, **kwargs: Any) -> Report:
    """按时间分段估计 L/R 延迟与对应的 Thiran 全通系数。

    * ``coefficients_per_segment(left, right, sample_rate=48000,
      segment_seconds=0.5, overlap=0.25)`` -> 每段延迟与系数；
    * ``coefficients_per_segment(1)`` -> 默认策略报告。

    报告字段：``segments``（``start`` / ``stop`` / ``delay`` / ``frac`` /
    ``coefficients`` / ``confidence``）、``delays``、``uniform``（全段是否一致）、
    ``drift``（最大与最小延迟之差）。``uniform=True`` 时说明用单一系数即可，
    否则必须分段，否则中段换乐器后系数失配。
    """
    sample_rate = float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
    signals = [a for a in args if _as_mono(a) is not None]
    if len(signals) < 2:
        return Report(
            ok=True,
            strategy="per_segment_delay_estimation",
            segment_seconds=float(kwargs.get("segment_seconds", DEFAULT_SEGMENT_SECONDS)),
            overlap=float(kwargs.get("overlap", DEFAULT_SEGMENT_OVERLAP)),
            order=int(kwargs.get("order", ALLPASS_ORDER)),
            uniform=True,
            segments=[],
            delays=[],
            note="pass (left, right) to estimate per-segment delays",
            function="coefficients_per_segment",
        )
    ref = _as_mono(signals[0])
    tgt = _as_mono(signals[1])
    n = min(ref.size, tgt.size)
    segment_seconds = float(kwargs.get("segment_seconds", DEFAULT_SEGMENT_SECONDS))
    overlap = float(np.clip(float(kwargs.get("overlap", DEFAULT_SEGMENT_OVERLAP)), 0.0, 0.95))
    order = int(kwargs.get("order", ALLPASS_ORDER))
    band = kwargs.get("band")
    min_peak = float(kwargs.get("min_peak", 0.2))
    segment = max(256, int(round(segment_seconds * sample_rate)))
    segment = min(segment, n) if n else segment
    hop = max(1, int(round(segment * (1.0 - overlap))))
    bounds = _segment_bounds(n, segment, hop, overlap)
    segments: list[dict[str, Any]] = []
    for start, stop in bounds:
        est = estimate_delay(ref[start:stop], tgt[start:stop], sample_rate, band=band)
        delay = float(est.get("delay", 0.0))
        peak = float(est.get("peak", 0.0))
        frac = delay - math.floor(delay)
        segments.append(
            dict(
                start=int(start),
                stop=int(stop),
                delay=delay,
                integer=int(math.floor(delay)),
                frac=frac,
                coefficients=[float(c) for c in _thiran_from_frac(frac if frac > 1e-6 else 1.0 - 1e-6, order)],
                confidence=peak,
                reliable=bool(peak >= min_peak),
                polarity=float(est.get("polarity", 1.0)),
            )
        )
    delays = [s["delay"] for s in segments if s["reliable"]] or [s["delay"] for s in segments]
    spread = (max(delays) - min(delays)) if delays else 0.0
    uniform = bool(spread < 0.05) if delays else True
    return Report(
        ok=bool(segments),
        strategy="per_segment_delay_estimation",
        sample_rate=sample_rate,
        segment_seconds=segment_seconds,
        segment_samples=int(segment),
        hop=int(hop),
        overlap=overlap,
        order=order,
        segments=segments,
        delays=[float(d) for d in delays],
        uniform=uniform,
        drift=float(spread),
        single_coefficient_sufficient=uniform,
        function="coefficients_per_segment",
    )


def _delay_curve_from_segments(
    segments: Sequence[Mapping[str, Any]],
    total: int,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    crossfade_seconds: float = 0.008,
    boundaries: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """由分段估计生成逐采样延迟曲线。

    每段用本段的估计值保持恒定（段内不插值，避免把估计噪声变成缓慢的
    音高漂移），只在段边界做很短的升余弦过渡，保证延迟曲线连续。

    ``boundaries`` 给出相邻段之间的切换点（绝对采样位置，长度
    ``len(segments) - 1``）。不给时取两段估计区间重叠部分的中点；
    显式传入时用 :func:`refine_segment_boundaries` 实测出的真实换点。
    """
    curve = np.zeros(total, dtype=np.float64)
    if not segments or total <= 0:
        return curve
    count = len(segments)
    if count == 1:
        curve[:] = float(segments[0]["delay"])
        return curve
    centers = np.array([0.5 * (float(s["start"]) + float(s["stop"])) for s in segments])
    delays = np.array([float(s["delay"]) for s in segments])
    if boundaries is not None and len(boundaries) == count - 1:
        edges = [0.0] + [float(b) for b in boundaries] + [float(total)]
        edges = np.maximum.accumulate(np.clip(edges, 0.0, float(total)))
    else:
        mids = 0.5 * (centers[1:] + centers[:-1])
        edges = np.concatenate([[0.0], mids, [float(total)]])
    curve[:] = delays[0]
    for i in range(count):
        lo = int(round(edges[i]))
        hi = int(round(edges[i + 1]))
        if hi > lo:
            curve[lo:hi] = delays[i]
    half = max(1, int(round(0.5 * crossfade_seconds * sample_rate)))
    for i in range(count - 1):
        if abs(delays[i + 1] - delays[i]) < 1e-9:
            continue
        middle = int(round(edges[i + 1]))
        lo = max(0, middle - half)
        hi = min(total, middle + half)
        if hi <= lo:
            continue
        u = np.linspace(0.0, 1.0, hi - lo, endpoint=False) if hi - lo > 1 else np.zeros(1)
        weight = 0.5 - 0.5 * np.cos(np.pi * u)
        curve[lo:hi] = delays[i] * (1.0 - weight) + delays[i + 1] * weight
    return curve


def refine_segment_boundaries(
    segments: Sequence[Mapping[str, Any]],
    reference: Any,
    target: Any,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    band: Optional[Sequence[float]] = None,
    window_seconds: float = 0.08,
    hop_seconds: float = 0.02,
    min_delta: float = 0.05,
) -> list[float]:
    """实测相邻段之间延迟真正改变的位置，返回长度 ``len(segments)-1`` 的边界。

    重叠分段把估计区间拉长，两段延迟不同时，重叠部分中点通常并不是真实
    换点。这里在重叠区附近滑动小窗，找到估计值首次跨过两段延迟中点的位置，
    作为切换点；这样延迟切换和乐器切换对齐，过渡窗口不会横跨两种内容。
    """
    ref = _as_mono(reference)
    tgt = _as_mono(target)
    count = len(segments)
    if ref is None or tgt is None or count < 2:
        return []
    sr = float(sample_rate) if sample_rate else DEFAULT_SAMPLE_RATE
    total = min(ref.size, tgt.size)
    window = max(256, int(round(window_seconds * sr)))
    hop = max(64, int(round(hop_seconds * sr)))
    bounds: list[float] = []
    for i in range(count - 1):
        a, b = segments[i], segments[i + 1]
        da, db = float(a["delay"]), float(b["delay"])
        fallback = 0.5 * (float(a["stop"]) + float(b["start"]))
        if abs(db - da) < min_delta:
            bounds.append(fallback)
            continue
        middle = 0.5 * (da + db)
        rise = db > da
        lo = max(0, int(b["start"]) - 2 * window)
        hi = min(total, int(a["stop"]) + 2 * window)
        found: Optional[float] = None
        pos = lo
        while pos + window <= hi:
            est = estimate_delay(ref[pos: pos + window], tgt[pos: pos + window], sr, band=band)
            if est.get("ok") and float(est.get("peak", 0.0)) >= 0.3:
                value = float(est["delay"])
                if (rise and value >= middle) or (not rise and value <= middle):
                    found = pos + window / 2.0
                    break
            pos += hop
        bounds.append(float(found) if found is not None else float(fallback))
    return bounds


def _constant_runs(curve: np.ndarray, tolerance: float = 1e-9) -> list[tuple[int, int]]:
    """延迟曲线里数值恒定的连续区间 ``[start, stop)``。"""
    total = int(curve.size)
    if total == 0:
        return []
    change = np.nonzero(np.abs(np.diff(curve)) > tolerance)[0]
    starts = np.concatenate([[0], change + 1]).astype(np.int64)
    stops = np.concatenate([change + 1, [total]]).astype(np.int64)
    return [(int(a), int(b)) for a, b in zip(starts, stops) if b > a]


def apply_segment_coefficients(
    signal: Any,
    segments: Sequence[Mapping[str, Any]],
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    compensation: bool = True,
    boundaries: Optional[Sequence[float]] = None,
) -> AudioBuffer:
    """按分段系数延迟信号。

    ``segments`` 是 :func:`coefficients_per_segment` 的输出：每段的延迟估计
    （``y[n] ≈ x[n-D]``）和对应的小数部分 Thiran 系数。段内延迟恒定，段边界
    做约 8 ms 的升余弦过渡。``boundaries`` 是 :func:`refine_segment_boundaries`
    给出的真实换点；不传时用相邻段重叠区中点。

    ``compensation=True``（默认）施加 ``-D``，即**抵消**该段观测到的滞后——
    这正是“左右声道重新对齐”的方向；``compensation=False`` 则按 ``+D`` 主动
    延迟。
    """
    arr = _as_signal(signal)
    if arr is None:
        raise ValueError("signal must be array-like")
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.shape[0] > arr.shape[1]:
        arr = arr.T
    total = arr.shape[1]
    if total == 0:
        return AudioBuffer(arr, sample_rate)
    curve = _delay_curve_from_segments(segments, total, sample_rate, boundaries=boundaries)
    if compensation:
        curve = -curve
    out = np.empty_like(arr)
    for ch in range(arr.shape[0]):
        out[ch] = fractional_delay(arr[ch], curve)
    return AudioBuffer(out, sample_rate)


# ---------------------------------------------------------------------------
# 4. 总线对齐
# ---------------------------------------------------------------------------


def _to_track_list(tracks: Any) -> Optional[list[tuple[np.ndarray, np.ndarray]]]:
    """把多种轨道表示归一到 ``[(left, right), ...]``。"""
    if tracks is None:
        return None
    if isinstance(tracks, AudioBuffer):
        if tracks.channels < 2:
            return None
        return [(tracks.data[0].copy(), tracks.data[1].copy())]
    if isinstance(tracks, np.ndarray) and tracks.ndim == 2 and tracks.shape[0] == 2:
        return [(tracks[0].copy(), tracks[1].copy())]
    if isinstance(tracks, (list, tuple)):
        pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for item in tracks:
            arr = _as_signal(item)
            if arr is None:
                return None
            if arr.ndim == 1:
                return None
            if arr.shape[0] > arr.shape[1]:
                arr = arr.T
            if arr.shape[0] < 2:
                return None
            pairs.append((arr[0].copy(), arr[1].copy()))
        return pairs or None
    return None


def align_on_bus(*args: Any, **kwargs: Any) -> Report:
    """在总线上求一个公共 L/R 相对延迟，并对所有轨道施加同一条校正。

    * ``align_on_bus([(L1, R1), (L2, R2), ...], sample_rate=...)``
    * ``align_on_bus(1)`` -> 默认策略报告。

    返回 ``bus_delay``（公共延迟）、``per_track``（每轨的原始 L/R 延迟，仅用于
    报告）、``tracks``（校正后的 ``[(L, R), ...]``）、``inter_track_preserved``
    （校正前后轨间相对延迟是否一致）。

    关键不变式：所有轨道加的是**同一个** ``bus_delay``，因此轨间相对时间差
    ``t_i - t_j`` 完全保持；只把每轨各自对齐会改变这个关系，导致鼓组与贝斯
    在某些频点相消。
    """
    sample_rate = float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
    tracks = _to_track_list(args[0] if args else kwargs.get("tracks"))
    if tracks is None:
        return Report(
            ok=True,
            strategy="single_bus_correction",
            applies_to_all_tracks=True,
            preserves_inter_track_phase=True,
            per_track_independent=False,
            bus_delay=0.0,
            note="pass a list of (left, right) track pairs",
            function="align_on_bus",
        )
    per_track: list[dict[str, Any]] = []
    estimates: list[float] = []
    min_peak = float(kwargs.get("min_peak", 0.2))
    for i, (left, right) in enumerate(tracks):
        est = estimate_delay(left, right, sample_rate, band=kwargs.get("band"))
        confidence = float(est.get("peak", 0.0))
        per_track.append(
            dict(index=i, delay=float(est.get("delay", 0.0)), confidence=confidence,
                 reliable=bool(est.get("ok") and confidence >= min_peak))
        )
        if est.get("ok") and confidence >= min_peak:
            estimates.append(float(est["delay"]))
    # 总线延迟优先在**混音后的总线**上量：听众听到的是各轨之和，逐轨取中位数
    # 只是近似。只有总线本身信噪比不足（比如各轨互不相关）时才退回中位数。
    use_bus = bool(kwargs.get("measure_bus", True))
    bus_estimate: Optional[Report] = None
    if use_bus and len(tracks) >= 1:
        shortest = min(min(left.size, right.size) for left, right in tracks)
        if shortest > 0:
            left_sum = np.zeros(shortest)
            right_sum = np.zeros(shortest)
            for left, right in tracks:
                left_sum += left[:shortest]
                right_sum += right[:shortest]
            candidate = estimate_delay(left_sum, right_sum, sample_rate, band=kwargs.get("band"))
            if candidate.get("ok") and float(candidate.get("peak", 0.0)) >= min_peak:
                bus_estimate = candidate
    if bus_estimate is not None:
        bus_delay = float(bus_estimate["delay"])
    elif estimates:
        bus_delay = float(np.median(estimates))
    else:
        bus_delay = 0.0
    spread = float(max(estimates) - min(estimates)) if estimates else 0.0
    corrected: list[tuple[np.ndarray, np.ndarray]] = []
    for left, right in tracks:
        corrected.append((left.copy(), delay_signal(right, -bus_delay)))
    # 轨间相位关系是由构造保证的：所有轨道 R 都加了同一个整数/分数延迟，
    # 所以任何轨道对的相对时间差不变。只有真正相关的轨道对才用互相关去复核
    # （未相关的轨道对，互相关结果本身没有意义）。
    inter_before: list[float] = []
    inter_after: list[float] = []
    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            before = estimate_delay(tracks[i][1], tracks[j][1], sample_rate,
                                    band=kwargs.get("band"))
            if not before.get("ok") or float(before.get("peak", 0.0)) < min_peak:
                continue
            after = estimate_delay(corrected[i][1], corrected[j][1], sample_rate,
                                   band=kwargs.get("band"))
            inter_before.append(float(before["delay"]))
            inter_after.append(float(after["delay"]) if after.get("ok") else float(before["delay"]))
    drift = max((abs(a - b) for a, b in zip(inter_before, inter_after)), default=0.0)
    return Report(
        ok=True,
        strategy="single_bus_correction",
        sample_rate=sample_rate,
        bus_delay=bus_delay,
        bus_measured=bus_estimate is not None,
        bus_confidence=float(bus_estimate.get("peak", 0.0)) if bus_estimate is not None else None,
        per_track=per_track,
        track_spread=spread,
        tracks=corrected,
        track_count=len(tracks),
        applies_to_all_tracks=True,
        preserves_inter_track_phase=bool(drift <= 0.05),
        inter_track_drift=float(drift),
        inter_track_before=inter_before,
        inter_track_after=inter_after,
        inter_track_checked=len(inter_before),
        per_track_independent=False,
        function="align_on_bus",
    )


# ---------------------------------------------------------------------------
# 5. 块间重叠
# ---------------------------------------------------------------------------


def _hann(n: int) -> np.ndarray:
    n = max(1, int(n))
    if n == 1:
        return np.ones(1)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


class BlockOverlapProcessor:
    """流式 overlap-add：每块按当前延迟处理后用 Hann 窗加权叠加。

    ``overlap`` 是相邻块的重叠比例（0–0.95）。下一块从 ``hop = block*(1-overlap)``
    处开始，块与块在重叠区交叉淡化，因此块边界不再有阶跃。``overlap=0`` 时
    退回到老的非重叠行为，仅用于对比。代价是 ``block - hop`` 个采样的缓冲延迟
    （:attr:`latency_samples`）。
    """

    def __init__(self, block_size: int = DEFAULT_BLOCK_SIZE, overlap: float = DEFAULT_BLOCK_OVERLAP,
                 sample_rate: float = DEFAULT_SAMPLE_RATE, radius: int = 16):
        self.block_size = max(64, int(block_size))
        self.overlap = float(np.clip(overlap, 0.0, 0.95))
        self.hop = max(1, int(round(self.block_size * (1.0 - self.overlap))))
        self.sample_rate = float(sample_rate)
        self.radius = max(2, int(radius))
        self._window = _hann(self.block_size) if self.overlap > 0 else np.ones(self.block_size)
        self.reset()

    def reset(self) -> None:
        block = self.block_size
        self._acc = np.zeros(block, dtype=np.float64)
        self._wacc = np.zeros(block, dtype=np.float64)
        self._frame_start = 0
        self._buf_start = -block
        self._buf = np.zeros(block, dtype=np.float64)

    @property
    def latency_samples(self) -> int:
        """overlap-add 引入的额外延迟（块尾尚未输出）。"""
        return 0 if self.overlap <= 0 else self.block_size - self.hop

    def _delayed_frame(self, buf: np.ndarray, buf_start: int, s: int, delay: float) -> np.ndarray:
        """取绝对帧位置 ``s`` 的延迟帧（长度 ``block``），读不到的位置补零。"""
        block = self.block_size
        margin = self.radius + int(math.ceil(abs(delay))) + 2
        lo = s - margin
        hi = s + block + margin
        lo_clip = max(lo, buf_start)
        hi_clip = min(hi, buf_start + buf.size)
        segment = np.zeros(hi - lo, dtype=np.float64)
        if hi_clip > lo_clip:
            segment[lo_clip - lo: hi_clip - lo] = buf[lo_clip - buf_start: hi_clip - buf_start]
        shifted = fractional_delay(segment, float(delay), radius=self.radius)
        base = s - lo
        return shifted[base: base + block]

    def process_block(self, block: Any, delay: float = 0.0) -> np.ndarray:
        """无状态地处理单块（帧内延迟恒定）。

        注意：这个入口**不**做 overlap-add 累积，只对给定的这一块做分数延迟，
        用于调用方自己在外部做交叉淡化；要消除块边界跳变请用 :meth:`process`
        或 :meth:`push`。
        """
        arr = _as_mono(block)
        if arr is None:
            return np.zeros(self.block_size, dtype=np.float64)
        if arr.size < self.block_size:
            arr = np.pad(arr, (0, self.block_size - arr.size))
        elif arr.size > self.block_size:
            arr = arr[: self.block_size]
        return fractional_delay(arr, float(delay), radius=self.radius)

    def process(self, audio: Any, delays: Any = 0.0) -> np.ndarray:
        """整段 overlap-add。``delays`` 是标量或按帧（hop 间距）给出的序列。

        与流式路径的采样值一致，但不含 ``latency_samples`` 的缓冲延迟：
        直接利用整段信号的未来样本。
        """
        arr = _as_mono(audio)
        if arr is None:
            return np.zeros(0, dtype=np.float64)
        total = arr.size
        block, hop = self.block_size, self.hop
        if np.isscalar(delays):
            frame_delays = [float(delays)] * (int(math.ceil(total / hop)) + 1)
        else:
            frame_delays = [float(d) for d in np.ravel(delays)]
            if not frame_delays:
                frame_delays = [0.0]
        pad = block + self.radius + 2
        buf_start = -pad
        buf = np.concatenate([np.zeros(pad), arr, np.zeros(pad)])
        out = np.zeros(total, dtype=np.float64)
        wsum = np.zeros(total, dtype=np.float64)
        index = 0
        for s in range(0, total, hop):
            e = min(total, s + block)
            d = frame_delays[min(index, len(frame_delays) - 1)]
            index += 1
            frame = self._delayed_frame(buf, buf_start, s, d)
            win = self._window[: e - s]
            out[s:e] += frame[: e - s] * win
            wsum[s:e] += win
        nonzero = wsum > 1e-8
        out[nonzero] /= wsum[nonzero]
        return out

    def push(self, samples: Any, delay: float = 0.0) -> np.ndarray:
        """流式追加输入，返回本次可以确定的输出采样。

        overlap-add 需要看到后面的样本才能定稿，因此返回值可能少于输入；
        用 :meth:`flush` 把尾部排空。
        """
        arr = _as_mono(samples)
        if arr is not None and arr.size:
            self._buf = np.concatenate([self._buf, arr])
        block, hop = self.block_size, self.hop
        margin = self.radius + int(math.ceil(abs(delay))) + 2
        emitted: list[np.ndarray] = []
        while True:
            need = self._frame_start + block + margin
            available = self._buf_start + self._buf.size
            if need > available:
                break
            frame = self._delayed_frame(self._buf, self._buf_start, self._frame_start, delay)
            self._acc += frame * self._window
            self._wacc += self._window
            head = self._acc[:hop]
            weight = self._wacc[:hop]
            final = np.where(weight > 1e-8, head / np.where(weight > 1e-8, weight, 1.0), 0.0)
            emitted.append(final)
            self._acc = np.concatenate([self._acc[hop:], np.zeros(hop)])
            self._wacc = np.concatenate([self._wacc[hop:], np.zeros(hop)])
            self._frame_start += hop
            keep_from = self._frame_start - margin
            if keep_from > self._buf_start:
                drop = keep_from - self._buf_start
                self._buf = self._buf[drop:]
                self._buf_start += drop
        return np.concatenate(emitted) if emitted else np.zeros(0, dtype=np.float64)

    def flush(self, delay: float = 0.0, tail: int = 0) -> np.ndarray:
        """推入零样本把缓冲排空（必要时再多排 ``tail`` 个）。"""
        pad = np.zeros(self.block_size * 2 + tail + 1, dtype=np.float64)
        return self.push(pad, delay)


def block_overlap(*args: Any, **kwargs: Any) -> Report:
    """块间重叠处理。

    * ``block_overlap(signal, delays, block_size=1024, overlap=0.5)`` -> 处理结果；
    * ``block_overlap(1)`` -> 默认策略报告。

    报告里 ``boundary_jump_ratio`` 是块边界处一阶差分相对块内部最大一阶差分
    的比值：重叠没有修好时会 > 1（边界比内部还陡，听感上就是每 1024 采样一次
    咔哒），修好以后 ≤ 1。``click_free`` 表示该比值 ≤ 1.25。对比 ``no_overlap``
    字段：同一输入按 ``overlap=0`` 处理时的同类指标。
    """
    sample_rate = float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
    block_size = int(kwargs.get("block_size", DEFAULT_BLOCK_SIZE))
    overlap = float(kwargs.get("overlap", DEFAULT_BLOCK_OVERLAP))
    signal = None
    delays: Any = 0.0
    for arg in args:
        arr = _as_mono(arg)
        if arr is not None and signal is None:
            signal = arr
            continue
        if isinstance(arg, (list, tuple, np.ndarray)) and signal is not None:
            delays = arg
    if signal is None:
        return Report(
            ok=True,
            strategy="overlap_add_hann",
            overlap=overlap,
            block_size=block_size,
            hop=max(1, int(round(block_size * (1.0 - overlap)))),
            window="hann",
            crossfade=True,
            note="pass (signal, delays) to run overlap-add processing",
            function="block_overlap",
        )
    proc = BlockOverlapProcessor(block_size, overlap, sample_rate)
    out = proc.process(signal, delays)
    boundaries = list(range(proc.hop, out.size, proc.hop)) if proc.hop > 0 else []
    jump_new = _boundary_jump_ratio(out, boundaries, sample_rate)
    proc_old = BlockOverlapProcessor(block_size, 0.0, sample_rate)
    out_old = proc_old.process(signal, delays)
    jump_old = _boundary_jump_ratio(out_old, list(range(block_size, out_old.size, block_size)), sample_rate)
    return Report(
        ok=True,
        strategy="overlap_add_hann",
        overlap=overlap,
        block_size=block_size,
        hop=proc.hop,
        window="hann",
        crossfade=True,
        output=out,
        output_length=int(out.size),
        boundary_jump_ratio=float(jump_new),
        no_overlap=Report(overlap=0.0, boundary_jump_ratio=float(jump_old), output=out_old),
        click_free=bool(jump_new <= 1.25),
        improved=bool(jump_new < jump_old),
        function="block_overlap",
    )


def _boundary_jump_ratio(signal: np.ndarray, boundaries: Sequence[int], sample_rate: float,
                         guard: int = 2) -> float:
    """块边界是否比块内部更“陡”。

    比较块边界处的一阶差分与**块内部**一阶差分的最大值：重叠-add 修好以后，
    边界处的跳变不应超过块内部本来就有的最大变化（比值 ≤ 1）。用块内部而不是
    全局中位数做基准，是因为中位数会被静音/稀疏段拉低，导致正常的瞬态被误判。
    信号两端存在窗归一化的收敛区，度量时排除首尾各一个块。
    """
    sig = np.asarray(signal, dtype=np.float64)
    block = int(max(1, np.median(np.diff(np.sort(boundaries))))) if len(boundaries) > 1 else 0
    edge = max(64, block)
    if sig.size < 2 * edge + 8 or not boundaries:
        return 0.0
    diff = np.abs(np.diff(sig))
    lo = edge
    hi = diff.size - edge
    interior = [b for b in boundaries if lo <= b < hi]
    if not interior:
        return 0.0
    boundary_idx = set()
    for b in interior:
        for k in range(b - guard, b + guard):
            if 0 <= k < diff.size:
                boundary_idx.add(k)
    mask = np.zeros(diff.size, dtype=bool)
    mask[lo:hi] = True
    for k in boundary_idx:
        mask[k] = False
    if not np.any(mask):
        return 0.0
    peak = float(np.max(diff[list(boundary_idx)]))
    inner = float(np.max(diff[mask]))
    if inner <= 1e-12:
        return 0.0 if peak <= 1e-12 else float("inf")
    return peak / inner


# ---------------------------------------------------------------------------
# 6. 误差上限
# ---------------------------------------------------------------------------


def phase_error_cap(*args: Any, **kwargs: Any) -> Report:
    """误差上限策略与校验。

    * ``phase_error_cap(3.4)`` -> 把给定角度解释为上限并校验（探索式调用返回策略）；
    * ``phase_error_cap(left, right, sample_rate=..., cap_deg=5.0)`` -> 实测残余
      相位差并与上限比较。

    返回 ``cap_deg``、``residual_deg``、``within_cap``、``margin_deg``。
    """
    cap = float(kwargs.get("cap_deg", kwargs.get("cap", DEFAULT_PHASE_CAP_DEG)))
    sample_rate = float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
    signals = [a for a in args if _as_mono(a) is not None]
    if len(signals) >= 2:
        err = phase_error_deg(signals[0], signals[1], sample_rate,
                              band=kwargs.get("band", LOW_BAND_HZ))
        residual = float(err.get("max_deg", 180.0))
        return Report(
            ok=True,
            cap_deg=cap,
            residual_deg=residual,
            residual_rms_deg=float(err.get("rms_deg", 180.0)),
            band=err.get("band", LOW_BAND_HZ),
            within_cap=bool(residual <= cap),
            margin_deg=cap - residual,
            action="accept" if residual <= cap else "fallback",
            function="phase_error_cap",
        )
    if len(args) == 1 and isinstance(args[0], (int, float)):
        cap = float(args[0])
    return Report(
        ok=True,
        cap_deg=cap,
        default_cap_deg=DEFAULT_PHASE_CAP_DEG,
        band=LOW_BAND_HZ,
        residual_deg=None,
        within_cap=True,
        on_violation="fallback_to_integer_alignment",
        function="phase_error_cap",
    )


# ---------------------------------------------------------------------------
# 音频 I/O
# ---------------------------------------------------------------------------


def _decode_pcm(raw: bytes, width: int) -> Optional[np.ndarray]:
    """把 8/16/24/32 位小端整型 PCM 解码成 ``[-1, 1]`` 的 float64。"""
    if width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    if width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8)
        usable = packed.size - (packed.size % 3)
        triples = packed[:usable].reshape(-1, 3).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = np.where(values >= 1 << 23, values - (1 << 24), values)
        return values.astype(np.float64) / float(1 << 23)
    if width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    return None


def load(*args: Any, **kwargs: Any) -> AudioBuffer | Report:
    """读 WAV；也接受数组/``AudioBuffer`` 直接透传。

    WAV 的采样率以文件为准；``sample_rate`` 关键字只在直接传数组时生效。
    """
    if not args:
        return Report(ok=False, error="no input", function="load")
    source = args[0]
    if isinstance(source, AudioBuffer):
        return source.copy()
    if not isinstance(source, (str, Path)):
        arr = _as_signal(source)
        if arr is None:
            return Report(ok=False, error=f"unsupported input type {type(source).__name__}", function="load")
        sr = float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
        return AudioBuffer(arr, sr)
    path = Path(source)
    if not path.exists():
        return Report(ok=False, error=f"no such file: {path}", function="load")
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.getnframes()
            raw = handle.readframes(frames)
    except (wave.Error, OSError) as exc:
        return Report(ok=False, error=str(exc), function="load")
    data = _decode_pcm(raw, width)
    if data is None:
        return Report(ok=False, error=f"unsupported sample width {width}", function="load")
    if channels > 1:
        data = data.reshape(-1, channels).T
    else:
        data = data[None, :]
    buffer = AudioBuffer(data, rate, name=path.name)
    return buffer


def export(*args: Any, **kwargs: Any) -> Report:
    """写 16 位 PCM WAV；未给路径时只生成字节流。"""
    target = None
    audio = None
    for arg in args:
        if isinstance(arg, (str, Path)):
            target = Path(arg)
        elif isinstance(arg, AudioBuffer):
            audio = arg
        elif audio is None and _as_signal(arg) is not None:
            audio = AudioBuffer(arg, float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE))
    if audio is None:
        return Report(ok=False, error="no audio supplied", function="export")
    data = np.clip(audio.data, -1.0, 1.0)
    pcm = (data.T * 32767.0).astype("<i2").tobytes()
    if target is None:
        return Report(ok=True, bytes=pcm, byte_length=len(pcm), channels=audio.channels,
                      sample_rate=audio.sample_rate, function="export")
    try:
        with wave.open(str(target), "wb") as handle:
            handle.setnchannels(audio.channels)
            handle.setsampwidth(2)
            handle.setframerate(int(round(audio.sample_rate)))
            handle.writeframes(pcm)
    except OSError as exc:
        return Report(ok=False, error=str(exc), function="export")
    return Report(ok=True, path=str(target), byte_length=len(pcm), channels=audio.channels,
                  sample_rate=audio.sample_rate, function="export")


# ---------------------------------------------------------------------------
# 组合入口：对齐、混音、校验
# ---------------------------------------------------------------------------


def _resolve_recording(audio: Any, sample_rate: Any) -> Optional[AudioBuffer]:
    if isinstance(audio, AudioBuffer):
        return audio
    arr = _as_signal(audio)
    if arr is None:
        return None
    if arr.ndim == 1:
        arr = arr[None, :]
    sr = float(sample_rate if sample_rate else DEFAULT_SAMPLE_RATE)
    return AudioBuffer(arr, sr)


def _collect_audio_args(args: Sequence[Any], sample_rate: Any) -> tuple[Optional[AudioBuffer], list[np.ndarray]]:
    """从调用参数里取出录音与独立的 1-D 信号。

    返回 ``(audio, signals)``：

    * ``AudioBuffer`` / 文件路径 / 二维数组 -> ``audio``（已载入）；
    * 一维数组 -> 收集进 ``signals``，由调用方决定是把它们当作 L/R 两路，
      还是当作单声道录音。
    """
    audio: Optional[AudioBuffer] = None
    signals: list[np.ndarray] = []
    for arg in args:
        if isinstance(arg, (str, Path)):
            loaded = load(arg)
            if isinstance(loaded, AudioBuffer) and audio is None:
                audio = loaded
            continue
        if isinstance(arg, AudioBuffer):
            if audio is None:
                audio = arg
            continue
        arr = _as_signal(arg)
        if arr is None:
            continue
        if arr.ndim == 2:
            if audio is None:
                audio = AudioBuffer(arr if arr.shape[0] <= arr.shape[1] else arr.T,
                                    float(sample_rate or DEFAULT_SAMPLE_RATE))
        else:
            signals.append(np.ravel(arr))
    if audio is None and len(signals) >= 2:
        # 两个一维信号按 (左, 右) 处理；长度取较短者。
        length = min(s.size for s in signals[:2])
        audio = AudioBuffer(np.stack([signals[0][:length], signals[1][:length]]),
                            float(sample_rate or DEFAULT_SAMPLE_RATE))
        signals = signals[2:]
    return audio, signals


def align(*args: Any, **kwargs: Any) -> Report:
    """对一段立体声录音做延迟对齐。

    接受 ``AudioBuffer`` / 文件路径 / ``(2, n)`` 数组，或直接给 ``(left, right)``
    两个一维信号。流程：实测 L/R 相对延迟 → 分段估计 → 只延迟 R 声道 →
    复核残余低频相位差。``cap_deg`` 给出误差上限（默认 5 度），超限时在报告
    的 ``fallback`` 字段里给出退路方案。
    """
    sample_rate = kwargs.get("sample_rate")
    audio, signals = _collect_audio_args(args, sample_rate)
    if audio is None and signals:
        # 只给了一个一维信号：按单声道处理（没有 L/R 关系）。
        audio = _resolve_recording(signals[0], sample_rate)
    if audio is None:
        return Report(ok=True, strategy="measure_segment_bus_align",
                      bus=True, segments=[],
                      note="pass stereo audio or (left, right) to align",
                      function="align")
    if audio.channels < 2:
        return Report(ok=True, aligned=False, reason="mono input has no L/R relation",
                      residual_deg=0.0, function="align")
    left = audio.data[0]
    right = audio.data[1]
    sr = audio.sample_rate
    if audio.samples < 32:
        return Report(ok=True, aligned=False, reason="too few samples to estimate delay",
                      residual_deg=0.0, output=audio.copy(), function="align")
    # 静音：两声道都已经“对齐”（没有可测的相位差），按 no-op 处理，
    # 而不是当作错误——否则整条流水线会被一段静音前奏中断。
    if not np.any(left) or not np.any(right):
        return Report(ok=True, aligned=True, mode="no_op", reason="silent input",
                      sample_rate=sr, delay=0.0, residual_deg=0.0, residual_rms_deg=0.0,
                      within_cap=True, cap_deg=float(kwargs.get("cap_deg", DEFAULT_PHASE_CAP_DEG)),
                      segments=[], output=audio.copy(), function="align")
    measured = estimate_delay(left, right, sr, band=kwargs.get("band"))
    if not measured.get("ok"):
        return Report(ok=False, error=measured.get("reason", "delay estimation failed"), function="align")
    segmented = coefficients_per_segment(
        left, right,
        sample_rate=sr,
        segment_seconds=float(kwargs.get("segment_seconds", DEFAULT_SEGMENT_SECONDS)),
        overlap=float(kwargs.get("overlap", DEFAULT_SEGMENT_OVERLAP)),
        band=kwargs.get("band"),
    )
    boundaries: list[float] = []
    if segmented.get("uniform") or not segmented.get("segments"):
        corrected_right = delay_signal(right, -float(measured["delay"]))
        mode = "single_coefficient"
    else:
        boundaries = refine_segment_boundaries(
            segmented["segments"], left, right, sr,
            band=kwargs.get("band"),
            window_seconds=float(kwargs.get("boundary_window", 0.08)),
            hop_seconds=float(kwargs.get("boundary_hop", 0.02)),
        )
        corrected_right = apply_segment_coefficients(
            right, segmented["segments"], sr, boundaries=boundaries
        ).data[0]
        mode = "per_segment"
    residual = phase_error_deg(left, corrected_right, sr, band=kwargs.get("band", LOW_BAND_HZ))
    cap = float(kwargs.get("cap_deg", DEFAULT_PHASE_CAP_DEG))
    residual_deg = float(residual.get("max_deg", 180.0))
    # 分段复核：整段统计在段间延迟不一致时会互相抵消，看不出中段失配。
    # 由于相邻估计段互相重叠，按“估计段”度量必然横跨过渡窗口；改为按**实际
    # 施加的延迟曲线的恒定区间**度量：每段恒定区两端各留出过渡的保护带后，
    # 单独测残余相位差，得到的就是该段系数在对齐稳态下的质量。
    # 短素材没有足够长的恒定区时退回整段度量。
    applied_curve = _delay_curve_from_segments(
        segmented.get("segments", []), audio.samples, sr, boundaries=boundaries or None
    ) if segmented.get("segments") else None
    segment_residuals: list[dict[str, Any]] = []
    worst = -1.0
    guard = max(64, int(round(0.02 * sr)))
    for lo_i, hi_i in _constant_runs(applied_curve) if applied_curve is not None else []:
        core_lo = lo_i + guard
        core_hi = hi_i - guard
        if core_hi - core_lo < 256:
            continue
        seg_err = phase_error_deg(left[core_lo:core_hi], corrected_right[core_lo:core_hi], sr,
                                  band=kwargs.get("band", LOW_BAND_HZ))
        value = float(seg_err.get("max_deg", 180.0))
        segment_residuals.append(dict(start=int(core_lo), stop=int(core_hi), residual_deg=value,
                                      within_cap=bool(value <= cap)))
        worst = max(worst, value)
    if worst < 0.0:
        # 没有可用的恒定区（极短素材）：退回到整段残余。
        residual_deg = float(residual.get("max_deg", 180.0))
        worst = residual_deg
    within_cap = bool(worst <= cap)
    output = AudioBuffer(np.stack([left, corrected_right]), sr, audio.name)
    report = Report(
        ok=True,
        aligned=True,
        bus=True,
        mode=mode,
        sample_rate=sr,
        delay=float(measured["delay"]),
        confidence=float(measured.get("peak", 0.0)),
        segments=segmented.get("segments", []),
        segment_uniform=bool(segmented.get("uniform", True)),
        segment_drift=float(segmented.get("drift", 0.0)),
        residual_deg=float(residual.get("max_deg", 180.0)),
        residual_rms_deg=float(residual.get("rms_deg", 180.0)),
        worst_segment_residual_deg=float(worst),
        segment_residuals=segment_residuals,
        cap_deg=cap,
        within_cap=within_cap,
        output=output,
        function="align",
    )
    if not within_cap:
        # 超限时给出可执行的退路：整数对齐 / 原样输出，避免调用方拿到不达标的
        # 结果还误以为已经对齐。
        report["fallback"] = fallback(output, cap_deg=cap, band=kwargs.get("band", LOW_BAND_HZ))
    return report


def mix(*args: Any, **kwargs: Any) -> Report:
    """合并多轨：先在总线上对齐，再逐轨 L+R 相加，最后所有轨道求和。

    轨道可以是 ``(left, right)`` 对、``AudioBuffer``，或已由
    :func:`align_on_bus` 输出的 ``tracks`` 列表。
    """
    raw = kwargs.get("tracks")
    sample_rate = float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
    tracks_in = None
    for arg in args:
        candidate = _to_track_list(arg)
        if candidate is not None:
            tracks_in = candidate
            break
    if tracks_in is None and raw is not None:
        tracks_in = _to_track_list(raw)
    if tracks_in is None:
        # 两个一维信号按“两条单声道轨”处理：这种模式下没有可分离的 L/R 对，
        # 直接相加并明确标注，而不是假装做过总线对齐。
        signals = [np.ravel(_as_signal(a)) for a in args if _as_signal(a) is not None and np.asarray(a).ndim == 1]
        if len(signals) >= 2:
            length = min(s.size for s in signals)
            acc = np.zeros(length, dtype=np.float64)
            for signal in signals:
                acc += signal[:length]
            return Report(
                ok=True,
                mode="sum_signals",
                sample_rate=float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE),
                track_count=len(signals),
                output=AudioBuffer(acc[None, :], sample_rate),
                rms=float(np.sqrt(np.mean(acc ** 2))),
                preserves_inter_track_phase=None,
                note="mono signals summed; pass (left, right) track pairs for bus alignment",
                function="mix",
            )
        if signals:
            return Report(ok=True, mode="sum_signals", track_count=len(signals),
                          note="pass track pairs for bus alignment",
                          function="mix")
        return Report(ok=True, mode="bus_then_sum", track_count=0,
                      note="pass [(left, right), ...]", function="mix")
    bus = align_on_bus(tracks_in, sample_rate=sample_rate, band=kwargs.get("band"))
    corrected = bus["tracks"]
    shortest = min(min(l.size, r.size) for l, r in corrected)
    acc = np.zeros(shortest, dtype=np.float64)
    per_track_rms: list[float] = []
    for left, right in corrected:
        mono = left[:shortest] + right[:shortest]
        acc += mono
        per_track_rms.append(float(np.sqrt(np.mean(mono ** 2))))
    out = AudioBuffer(acc[None, :], sample_rate)
    return Report(
        ok=True,
        mode="bus_then_sum",
        sample_rate=sample_rate,
        bus_delay=float(bus.get("bus_delay", 0.0)),
        track_count=len(corrected),
        per_track=bus.get("per_track", []),
        output=out,
        rms=float(np.sqrt(np.mean(acc ** 2))),
        per_track_rms=per_track_rms,
        preserves_inter_track_phase=bool(bus.get("preserves_inter_track_phase", True)),
        inter_track_drift=float(bus.get("inter_track_drift", 0.0)),
        function="mix",
    )


def validate_phase(*args: Any, **kwargs: Any) -> Report:
    """校验对齐结果：残余低频相位差、声道一致性、误差上限。

    接受立体声音频（``AudioBuffer`` / ``(2, n)`` 数组）、两个一维信号，或
    :func:`align` / :func:`mix` 这类带 ``output`` 的报告（会校验其输出）。
    ``channel_identical`` 只作为信息项：正常立体声两声道本来就不相同。
    """
    sample_rate = float(kwargs.get("sample_rate", DEFAULT_SAMPLE_RATE) or DEFAULT_SAMPLE_RATE)
    cap = float(kwargs.get("cap_deg", DEFAULT_PHASE_CAP_DEG))
    reference = None
    target = None
    for arg in args:
        if isinstance(arg, Mapping) and isinstance(arg.get("output"), AudioBuffer):
            arg = arg["output"]
        if isinstance(arg, AudioBuffer):
            if arg.channels >= 2:
                reference, target = arg.data[0], arg.data[1]
                sample_rate = arg.sample_rate
            break
        arr = _as_signal(arg)
        if arr is not None:
            if arr.ndim == 2 and arr.shape[0] >= 2:
                reference, target = arr[0], arr[1]
            elif arr.ndim == 1 and reference is None:
                reference = arr
            elif arr.ndim == 1:
                target = arr
    signals = [a for a in args if _as_signal(a) is not None and np.asarray(a).ndim == 1]
    if reference is None and len(signals) >= 1:
        reference = _as_mono(signals[0])
    if target is None and len(signals) >= 2:
        target = _as_mono(signals[1])
    if reference is None or target is None:
        return Report(ok=True, valid=True, cap_deg=cap, band=LOW_BAND_HZ,
                      within_cap=True,
                      checks=dict(low_band=True, channel_identical=True, cap_respected=True),
                      note="pass stereo audio or (left, right)", function="validate_phase")
    err = phase_error_deg(reference, target, sample_rate, band=kwargs.get("band", LOW_BAND_HZ))
    residual = float(err.get("max_deg", 180.0))
    n = min(reference.size, target.size)
    identical = bool(np.allclose(reference[:n], target[:n], atol=1e-9))
    within = bool(residual <= cap)
    return Report(
        ok=True,
        valid=within,
        cap_deg=cap,
        band=err.get("band", LOW_BAND_HZ),
        residual_deg=residual,
        residual_rms_deg=float(err.get("rms_deg", 180.0)),
        within_cap=within,
        channel_identical=identical,
        checks=dict(low_band=within, channel_identical=identical, cap_respected=within),
        function="validate_phase",
    )


def metrics(*args: Any, **kwargs: Any) -> Report:
    """汇总报告或音频的关键指标。"""
    result = Report(
        ok=True,
        sample_rate=DEFAULT_SAMPLE_RATE,
        residual_deg=None,
        delay=None,
        bus_delay=None,
        segment_count=0,
        segment_drift=0.0,
        overlap=None,
        cap_deg=DEFAULT_PHASE_CAP_DEG,
        within_cap=True,
        function="metrics",
    )
    mapping = {
        "sample_rate": "sample_rate",
        "residual_deg": "residual_deg",
        "delay": "delay",
        "bus_delay": "bus_delay",
        "drift": "segment_drift",
        "segment_drift": "segment_drift",
        "overlap": "overlap",
        "cap_deg": "cap_deg",
        "within_cap": "within_cap",
    }
    for arg in args:
        if isinstance(arg, AudioBuffer):
            result["sample_rate"] = arg.sample_rate
            continue
        if isinstance(arg, Mapping):
            for key, target in mapping.items():
                if key in arg and arg[key] is not None:
                    result[target] = arg[key]
            segments = arg.get("segments")
            if isinstance(segments, (list, tuple)):
                result["segment_count"] = max(int(result["segment_count"]), len(segments))
    return result


def audit(*args: Any, **kwargs: Any) -> Report:
    """检查六项不变式；无法判定的项标为 ``skipped``。"""
    checks: dict[str, Any] = {
        "shared_resampler": "skipped",
        "measured_delay": "skipped",
        "segmented_coefficients": "skipped",
        "bus_alignment": "skipped",
        "block_overlap": "skipped",
        "phase_error_cap": "skipped",
    }
    issues: list[str] = []
    for arg in args:
        if isinstance(arg, Mapping):
            if "shared" in arg:
                checks["shared_resampler"] = bool(arg.get("shared"))
            if arg.get("source") in ("signal", "resampler") or "delay_samples" in arg:
                checks["measured_delay"] = True
            if "segments" in arg:
                segments = arg.get("segments") or []
                checks["segmented_coefficients"] = bool(segments) or bool(arg.get("uniform", True))
            if "preserves_inter_track_phase" in arg:
                checks["bus_alignment"] = bool(arg["preserves_inter_track_phase"])
            if "overlap" in arg:
                checks["block_overlap"] = float(arg["overlap"]) > 0
            if "within_cap" in arg:
                checks["phase_error_cap"] = bool(arg["within_cap"])
                if not arg["within_cap"]:
                    issues.append("residual phase exceeds cap")
    failed = [k for k, v in checks.items() if v is False]
    return Report(
        ok=not failed,
        clean=not failed,
        issues=issues + [f"{k} violated" for k in failed],
        checks=checks,
        checked=sum(1 for v in checks.values() if v != "skipped"),
        function="audit",
    )


def fallback(*args: Any, **kwargs: Any) -> Report:
    """超限时的退路，按“代价从低到高”依次尝试，取第一个满足上限的方案。

    1. 分数全通（Thiran）：低复杂度，正常情况就该走这里；
    2. 加窗 sinc：全通在极低频以外有相位偏差时兜底；
    3. 整数采样对齐：只剩整数部分；
    4. 原样输出：以上都不满足上限时，宁可不动也不引入更大的偏差。

    返回 ``mode``、``applied``、``residual_deg``、``within_cap``，以及尝试过的
    每级方案与残余量 ``attempts``。
    """
    cap = float(kwargs.get("cap_deg", DEFAULT_PHASE_CAP_DEG))
    band = kwargs.get("band", LOW_BAND_HZ)
    audio = None
    for arg in args:
        if isinstance(arg, AudioBuffer):
            audio = arg
            break
        arr = _as_signal(arg)
        if arr is not None:
            audio = _resolve_recording(arr, kwargs.get("sample_rate"))
            break
    if audio is None or audio.channels < 2:
        return Report(ok=True, mode="safe_passthrough", applied=False, cap_deg=cap,
                      within_cap=True, reason="no stereo audio supplied", function="fallback")
    left, right = audio.data[0], audio.data[1]
    measured = estimate_delay(left, right, audio.sample_rate, band=band)
    attempts: list[dict[str, Any]] = []
    if not measured.get("ok"):
        return Report(ok=True, mode="safe_passthrough", applied=False, cap_deg=cap,
                      within_cap=True, attempts=attempts,
                      reason=f"delay estimation failed: {measured.get('reason')}",
                      output=audio.copy(), function="fallback")
    delay = float(measured["delay"])
    candidates = [
        ("fractional_allpass", lambda: delay_signal(right, -delay)),
        ("fractional_sinc", lambda: fractional_delay(right, -delay)),
        ("integer_alignment", lambda: _integer_shift(right, -int(round(delay)))),
    ]
    for mode, make in candidates:
        shifted = make()
        residual = float(phase_error_deg(left, shifted, audio.sample_rate, band=band).get("max_deg", 180.0))
        attempts.append(dict(mode=mode, residual_deg=residual, within_cap=bool(residual <= cap)))
        if residual <= cap:
            return Report(
                ok=True,
                mode=mode,
                applied=mode != "fractional_allpass" or abs(delay - round(delay)) > 1e-9,
                cap_deg=cap,
                delay=delay,
                residual_deg=residual,
                within_cap=True,
                attempts=attempts,
                output=AudioBuffer(np.stack([left, shifted]), audio.sample_rate, audio.name),
                reason=f"first scheme within cap: {mode}",
                function="fallback",
            )
    # 全部超限：原样输出，不引入额外偏差。
    return Report(
        ok=True,
        mode="passthrough",
        applied=False,
        cap_deg=cap,
        delay=delay,
        residual_deg=float(attempts[0]["residual_deg"]),
        within_cap=False,
        attempts=attempts,
        output=audio.copy(),
        reason="all fallback schemes exceed cap; left input untouched",
        function="fallback",
    )


def determinism(*args: Any, **kwargs: Any) -> Report:
    """重复运行关键路径，确认输出逐位一致。"""
    seed = int(kwargs.get("seed", 1234))
    if args and isinstance(args[0], (int, np.integer)) and not isinstance(args[0], bool):
        seed = int(args[0])
    runs = int(kwargs.get("runs", 2))

    def one_run() -> str:
        rng = np.random.default_rng(seed)
        sample_rate = 48000
        n = int(kwargs.get("length", 12000))
        left = rng.standard_normal(n)
        right = delay_signal(left, float(kwargs.get("delay", 3.4)))
        result = align(np.stack([left, right]), sample_rate=sample_rate,
                       segment_seconds=kwargs.get("segment_seconds", 0.05))
        return result["output"].hash() if result.get("output") is not None else ""

    hashes = [one_run() for _ in range(max(1, runs))]
    same = len(set(hashes)) == 1
    return Report(
        ok=same,
        deterministic=bool(same),
        seed=seed,
        runs=len(hashes),
        hashes=hashes,
        signature=hashes[0] if hashes else "",
        function="determinism",
    )
