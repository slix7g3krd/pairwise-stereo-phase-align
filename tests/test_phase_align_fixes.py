"""六项缺陷的回归测试。

原有 ``tests/test_stereo_phase_align.py`` 只验证公开入口不返回 ``None``；
本文件逐项验证题目描述里的六个缺陷确实被修好，防止回退。

运行：

```bash
python -m pytest -q
```
"""

from __future__ import annotations

import numpy as np
import pytest

import media.stereo_phase_align as mod

SR = 48000


# ---------------------------------------------------------------------------
# 公共素材
# ---------------------------------------------------------------------------


def _music(n: int = SR, seed: int = 7, sr: int = SR) -> np.ndarray:
    """低频为主、含少量高频与噪声的类音乐素材。"""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    return (
        0.40 * np.sin(2 * np.pi * 55 * t)
        + 0.25 * np.sin(2 * np.pi * 110 * t)
        + 0.12 * np.sin(2 * np.pi * 330 * t)
        + 0.08 * np.sin(2 * np.pi * 1200 * t)
        + 0.02 * rng.standard_normal(n)
    )


def _ideal_delay(x: np.ndarray, delay: float) -> np.ndarray:
    """无插值误差的参考分数延迟（相位斜坡）。"""
    n = x.size
    nfft = mod._next_pow2(4 * n)
    spec = np.fft.rfft(x, nfft)
    ramp = np.exp(-2j * np.pi * np.arange(spec.size) * delay / nfft)
    return np.fft.irfft(spec * ramp, nfft)[:n]


# ---------------------------------------------------------------------------
# 1. 共用重采样器：左右声道群延迟相同
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr_in,sr_out", [(44100, 48000), (48000, 44100), (96000, 48000)])
def test_shared_resampler_channels_have_identical_delay(sr_in, sr_out):
    resampler = mod.shared_resampler(sr_in, sr_out)["resampler"]
    mono = _music(12000)
    out = resampler.process(np.stack([mono, mono]))
    measured = mod.estimate_delay(out.data[0], out.data[1], sr_out, band=(30, 2000))
    assert measured["ok"]
    assert abs(measured["delay"]) < 1e-3


def test_one_resampler_per_conversion_shared_by_all_channels_and_tracks():
    report = mod.shared_resampler(44100, 48000)
    assert report["shared"] is True
    assert report["channels_share_kernel"] is True
    assert report["tracks_share_kernel"] is True
    # 同一实例处理多声道与多条轨道，用的仍是同一组相位。
    resampler = report["resampler"]
    assert resampler.up == 160 and resampler.down == 147


# ---------------------------------------------------------------------------
# 2. 延迟按实测：与容器声明值无关，随采样率变化
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("true_delay", [0.37, 1.0, 3.4, 7.75, -2.4])
def test_delay_measured_recovers_true_delay(true_delay):
    x = _music(24000)
    y = mod.fractional_delay(x, true_delay)
    report = mod.delay_measured(x, y, sample_rate=SR, declared=0.0)
    assert report["source"] == "signal"
    assert report["delay"] == pytest.approx(true_delay, abs=2e-3)
    assert report["delta"] == pytest.approx(true_delay, abs=2e-3)
    assert report["peak"] > 0.99


def test_resampler_latency_is_measured_not_declared_and_varies_with_rate():
    r44 = mod.shared_resampler(44100, 48000)["resampler"]
    r48 = mod.shared_resampler(48000, 48000)["resampler"]
    lat44 = mod.delay_measured(r44).get("delay_samples")
    lat48 = mod.delay_measured(r48).get("delay_samples")
    assert lat44 is not None and lat48 is not None
    # 不同采样率的转换器延迟确实不同（这正是“切换采样率后声像跳变”的成因）。
    assert abs(lat44 - lat48) > 0.5
    # 实测值与解析值一致。
    assert lat44 == pytest.approx(r44.delay_output_samples, abs=1e-3)
    assert lat48 == pytest.approx(r48.delay_output_samples, abs=1e-3)


def test_delay_measured_reports_conflict_with_declared_value():
    r = mod.shared_resampler(44100, 48000)["resampler"]
    report = mod.delay_measured(r, declared=100.0)
    assert report["declared"] == 100.0
    assert report["delta"] == pytest.approx(report["delay_samples"] - 100.0)


# ---------------------------------------------------------------------------
# 3. 系数分段估计：中段换乐器后仍匹配
# ---------------------------------------------------------------------------


def _instrument_change(change_at: float, d_before: float, d_after: float,
                       n: int = 4 * SR, sr: int = SR):
    left = _music(n, seed=11)
    curve = np.where(np.arange(n) / sr < change_at, d_before, d_after).astype(float)
    return left, mod.fractional_delay(left, curve), curve


def test_segment_estimation_detects_midfile_change():
    left, right, _ = _instrument_change(2.0, 3.3, 8.6)
    report = mod.coefficients_per_segment(left, right, sample_rate=SR, segment_seconds=0.5)
    assert report["uniform"] is False
    assert report["drift"] == pytest.approx(5.3, abs=0.2)
    delays = report["delays"]
    assert min(delays) == pytest.approx(3.3, abs=0.1)
    assert max(delays) == pytest.approx(8.6, abs=0.1)


def test_whole_file_single_coefficient_fails_but_segments_pass_cap():
    left, right, _ = _instrument_change(2.0, 3.3, 8.6)
    whole = mod.align(np.stack([left, right]), sample_rate=SR,
                      segment_seconds=0.5, cap_deg=5.0)
    assert whole["mode"] == "per_segment"
    assert whole["within_cap"] is True
    assert whole["worst_segment_residual_deg"] <= 5.0

    # 反证：故意只用整段一个系数。整段统计会让前后两半的误差互相抵消
    # （这正是原来“中段换乐器后系数不再匹配却查不出来”的根源），
    # 所以这里按前后两半分别度量。
    single = mod.estimate_delay(left, right, SR, band=(30, 400))["delay"]
    corrected = mod.delay_signal(right, -single)
    half = 2 * SR
    residuals = [
        mod.phase_error_deg(left[: half - 3000], corrected[: half - 3000], SR, band=(30, 400))["max_deg"],
        mod.phase_error_deg(left[half + 3000:], corrected[half + 3000:], SR, band=(30, 400))["max_deg"],
    ]
    assert max(residuals) > 5.0

    # 分段对齐后两半都进限。
    segmented = mod.align(np.stack([left, right]), sample_rate=SR, segment_seconds=0.5)
    fixed = segmented["output"].data[1]
    for residual in (
        mod.phase_error_deg(left[: half - 3000], fixed[: half - 3000], SR, band=(30, 400))["max_deg"],
        mod.phase_error_deg(left[half + 3000:], fixed[half + 3000:], SR, band=(30, 400))["max_deg"],
    ):
        assert residual <= 5.0


def test_segment_coefficients_are_thiran_allpass():
    left, right, _ = _instrument_change(2.0, 3.3, 8.6)
    report = mod.coefficients_per_segment(left, right, sample_rate=SR, segment_seconds=0.5)
    for segment in report["segments"]:
        coeffs = np.asarray(segment["coefficients"])
        assert coeffs.size == mod.ALLPASS_ORDER
        # Thiran 全通分母系数：首项符号与小数部分方向一致，且都在单位圆内可用。
        poles = np.roots(np.concatenate([[1.0], coeffs]))
        assert np.max(np.abs(poles)) < 1.0


def test_constant_delay_is_reported_as_uniform():
    left = _music()
    right = mod.fractional_delay(left, 3.3)
    report = mod.coefficients_per_segment(left, right, sample_rate=SR, segment_seconds=0.5)
    assert report["uniform"] is True
    assert report["single_coefficient_sufficient"] is True


# ---------------------------------------------------------------------------
# 4. 对齐在总线：轨间相位关系不被破坏
# ---------------------------------------------------------------------------


def _correlated_tracks(n: int = SR, per_track_delay=(1.2, 3.4, -0.7), seed: int = 5):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    source = 0.4 * np.sin(2 * np.pi * 70 * t) + 0.2 * np.sin(2 * np.pi * 140 * t) + 0.1 * np.sin(2 * np.pi * 400 * t)
    tracks = []
    for delay in per_track_delay:
        left = source + 0.005 * rng.standard_normal(n)
        right = mod.fractional_delay(source, delay) + 0.005 * rng.standard_normal(n)
        tracks.append((left, right))
    return tracks


def test_bus_alignment_preserves_inter_track_delays():
    tracks = _correlated_tracks()
    report = mod.align_on_bus(tracks, sample_rate=SR)
    assert report["applies_to_all_tracks"] is True
    assert report["per_track_independent"] is False
    assert report["preserves_inter_track_phase"] is True
    assert report["inter_track_drift"] < 0.05
    for before, after in zip(report["inter_track_before"], report["inter_track_after"]):
        assert before == pytest.approx(after, abs=0.05)


def test_per_track_independent_alignment_destroys_inter_track_phase():
    """反证：每轨各自对齐会破坏轨间相位关系（鼓与贝斯相消的成因）。"""
    tracks = _correlated_tracks()
    independent = []
    for left, right in tracks:
        delay = mod.estimate_delay(left, right, SR)["delay"]
        independent.append((left, mod.delay_signal(right, -delay)))
    original = mod.estimate_delay(tracks[0][1], tracks[1][1], SR)["delay"]
    after_independent = mod.estimate_delay(independent[0][1], independent[1][1], SR)["delay"]
    assert abs(after_independent - original) > 0.5


def test_mix_uses_bus_alignment():
    tracks = _correlated_tracks()
    report = mod.mix(tracks, sample_rate=SR)
    assert report["mode"] == "bus_then_sum"
    assert report["preserves_inter_track_phase"] is True
    assert report["output"].channels == 1


# ---------------------------------------------------------------------------
# 5. 块间重叠：块边界不再突出
# ---------------------------------------------------------------------------


def _low_tone(n: int = SR, sr: int = SR) -> np.ndarray:
    t = np.arange(n) / sr
    return 0.3 + 0.5 * np.sin(2 * np.pi * 50 * t) + 0.2 * np.sin(2 * np.pi * 100 * t)


def test_overlap_removes_block_boundary_clicks():
    signal = _low_tone()
    block = 1024
    hop = block // 2
    frames = signal.size // hop
    rng = np.random.default_rng(1)
    per_frame_delay = rng.uniform(-4.0, 4.0, frames)

    overlap = mod.block_overlap(signal, per_frame_delay, block_size=block, overlap=0.5)
    no_overlap = mod.block_overlap(signal, per_frame_delay, block_size=block, overlap=0.0)

    assert overlap["click_free"] is True
    assert overlap["boundary_jump_ratio"] <= 1.25
    assert overlap["improved"] is True
    assert overlap["boundary_jump_ratio"] < no_overlap["boundary_jump_ratio"]


def test_overlap_processor_streaming_matches_batch():
    signal = _music(12000)
    processor = mod.BlockOverlapProcessor(1024, 0.5, SR)
    chunks = []
    for start in range(0, signal.size, 777):
        chunks.append(processor.push(signal[start:start + 777], 3.3))
    chunks.append(processor.flush(3.3))
    streamed = np.concatenate(chunks)
    direct = processor.process(signal, 3.3)
    length = min(streamed.size, direct.size)
    interior = slice(4096, length - 4096)
    assert np.sqrt(np.mean((streamed[interior] - direct[interior]) ** 2)) < 1e-9


def test_overlap_processor_reports_added_latency():
    processor = mod.BlockOverlapProcessor(1024, 0.5, SR)
    assert processor.latency_samples == 512
    assert processor.hop == 512


# ---------------------------------------------------------------------------
# 6. 误差上限校验
# ---------------------------------------------------------------------------


def test_phase_error_cap_detects_violation_and_accepts_alignment():
    left = _music()
    right = mod.fractional_delay(left, 3.3)

    violated = mod.phase_error_cap(left, right, sample_rate=SR, cap_deg=0.5)
    assert violated["within_cap"] is False
    assert violated["action"] == "fallback"

    aligned = mod.align(np.stack([left, right]), sample_rate=SR, segment_seconds=0.5)
    accepted = mod.phase_error_cap(left, aligned["output"].data[1], sample_rate=SR, cap_deg=5.0)
    assert accepted["within_cap"] is True
    assert accepted["margin_deg"] > 0


def test_validate_phase_reports_cap_and_band():
    left = _music()
    right = mod.fractional_delay(left, 3.3)
    report = mod.validate_phase(np.stack([left, right]), cap_deg=5.0)
    assert report["valid"] is False
    assert report["cap_deg"] == 5.0
    assert report["band"] == mod.LOW_BAND_HZ
    assert report["checks"]["low_band"] is False


def test_validate_phase_accepts_align_report():
    left, right, _ = _instrument_change(2.0, 3.3, 8.6)
    alignment = mod.align(np.stack([left, right]), sample_rate=SR, segment_seconds=0.5)
    report = mod.validate_phase(alignment, cap_deg=5.0)
    assert report["valid"] is True
    assert report["residual_deg"] < 5.0


def test_fallback_escalates_and_reports_attempts():
    left = _music()
    right = mod.fractional_delay(left, 7.6)
    report = mod.fallback(np.stack([left, right]), cap_deg=5.0)
    assert report["ok"] is True
    # 报告里保留每一级尝试的结果，第一级（分数全通）应当就满足上限。
    assert report["attempts"][0]["mode"] == "fractional_allpass"
    assert report["within_cap"] is True
    assert report["output"].channels == 2


def test_fallback_returns_passthrough_when_no_scheme_meets_cap():
    # 反相信号：任何延迟都不能把相位差压到 5 度以内。
    left = _music()
    report = mod.fallback(np.stack([left, -left]), cap_deg=5.0)
    assert report["within_cap"] is False
    assert report["mode"] == "passthrough"
    assert all(attempt["within_cap"] is False for attempt in report["attempts"])
    # 没有引入额外改动：输出与输入完全一致。
    assert np.allclose(report["output"].data[0], left)
    assert np.allclose(report["output"].data[1], -left)


# ---------------------------------------------------------------------------
# 组合与不变式
# ---------------------------------------------------------------------------


def test_align_reports_within_cap_on_clean_input():
    left = _music()
    right = mod.fractional_delay(left, 2.7)
    report = mod.align(np.stack([left, right]), sample_rate=SR, segment_seconds=0.5)
    assert report["ok"] and report["aligned"]
    assert report["within_cap"] is True
    assert report["residual_deg"] < 1.0
    assert report["output"].channels == 2


def test_align_silence_is_noop_not_error():
    report = mod.align(np.zeros((2, SR)), sample_rate=SR)
    assert report["ok"] is True
    assert report["mode"] == "no_op"


def test_audit_flags_all_six_invariants():
    left, right, _ = _instrument_change(2.0, 3.3, 8.6)
    shared = mod.shared_resampler(44100, 48000)
    measured = mod.delay_measured(shared["resampler"])
    segmented = mod.coefficients_per_segment(left, right, sample_rate=SR)
    bus = mod.align_on_bus([(left, right)], sample_rate=SR)
    overlap = mod.block_overlap(left, 3.3, block_size=1024, overlap=0.5)
    alignment = mod.align(np.stack([left, right]), sample_rate=SR, segment_seconds=0.5)

    audit = mod.audit(shared, measured, segmented, bus, overlap, alignment)
    assert audit["checks"] == {
        "shared_resampler": True,
        "measured_delay": True,
        "segmented_coefficients": True,
        "bus_alignment": True,
        "block_overlap": True,
        "phase_error_cap": True,
    }
    assert audit["clean"] is True and audit["checked"] == 6


def test_audit_fails_when_phase_cap_is_violated():
    left = _music()
    bad = mod.align(np.stack([left, -left]), sample_rate=SR, segment_seconds=0.5)
    audit = mod.audit(bad)
    assert audit["ok"] is False
    assert audit["checks"]["phase_error_cap"] is False


def test_determinism_is_reproducible():
    report = mod.determinism(4242)
    assert report["deterministic"] is True
    assert len(set(report["hashes"])) == 1


def test_wav_roundtrip():
    import tempfile
    from pathlib import Path

    left = _music(4000)
    right = mod.fractional_delay(left, 2.7)
    buffer = mod.AudioBuffer(np.stack([left, right]), SR)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.wav"
        exported = mod.export(buffer, path)
        assert exported["ok"] and path.exists()
        loaded = mod.load(path)
        assert isinstance(loaded, mod.AudioBuffer)
        assert loaded.data.shape == buffer.data.shape
        assert loaded.sample_rate == pytest.approx(SR, abs=1e-6)
        assert np.max(np.abs(loaded.data - buffer.data)) < 1e-3


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_load_decodes_all_pcm_widths(width):
    import tempfile
    import wave
    from pathlib import Path

    rng = np.random.default_rng(0)
    x = np.clip(rng.standard_normal(500) * 0.3, -0.99, 0.99)
    if width == 1:
        raw = np.round(x * 127 + 128).astype(np.uint8).tobytes()
    elif width == 2:
        raw = (x * 32767).astype("<i2").tobytes()
    elif width == 3:
        ints = (x * (2 ** 23 - 1)).astype(np.int32)
        raw = np.stack([ints & 0xFF, (ints >> 8) & 0xFF, (ints >> 16) & 0xFF], axis=1).astype(np.uint8).tobytes()
    else:
        raw = (x * (2 ** 31 - 1)).astype("<i4").tobytes()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "in.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(width)
            handle.setframerate(SR)
            handle.writeframes(raw)
        loaded = mod.load(path)
    assert isinstance(loaded, mod.AudioBuffer)
    tolerance = {1: 2e-2, 2: 1e-4, 3: 1e-5, 4: 1e-6}[width]
    assert np.max(np.abs(loaded.data[0] - x)) < tolerance


def test_fractional_delay_matches_ideal_reference():
    x = _music(24000)
    for delay in (0.0, 0.25, 0.87, 3.3, 8.6, -2.4):
        y = mod.fractional_delay(x, delay)
        ref = _ideal_delay(x, delay)
        interior = slice(32, -32)
        rms = np.sqrt(np.mean((y[interior] - ref[interior]) ** 2))
        assert rms < 1e-2, f"delay={delay} rms={rms}"
        residual = mod.phase_error_deg(ref[interior], y[interior], SR, band=(30, 400))
        assert residual["max_deg"] < 0.1, f"delay={delay} residual={residual['max_deg']}"
