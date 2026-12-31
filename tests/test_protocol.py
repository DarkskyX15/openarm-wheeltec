"""Offline unit tests for WHEELTEC C50C UART3 binary protocol and 3-wheel omni kinematics."""

from __future__ import annotations

import math

import pytest

from lerobot_robot_openarm_wheeltec.protocol import (
    AUTOCHARGE_HEADER,
    AUTOCHARGE_TAIL,
    RANGER_HEADER,
    RANGER_TAIL,
    UplinkFrameParser,
    compute_bcc,
    decode_status_frame,
    decode_velocity_command,
    encode_status_frame,
    encode_velocity_command,
    omni_forward_kinematics,
    omni_inverse_kinematics,
)


def test_command_golden_vector_from_vendor_pdf() -> None:
    # Vendor PDF (串口通信控制与反馈_2026-8-12.pdf p.17): Vx=+100 mm/s -> 7B 00 00 00 64 00 00 00 00 1F 7D
    expected = bytes.fromhex("7B 00 00 00 64 00 00 00 00 1F 7D")
    encoded = encode_velocity_command(0.100, 0.0, 0.0)
    assert encoded == expected
    decoded = decode_velocity_command(encoded)
    assert decoded.mode == 0x00
    assert decoded.reserved == 0x00
    assert math.isclose(decoded.vx_ms, 0.100, abs_tol=1e-6)
    assert decoded.vy_ms == 0.0
    assert decoded.vz_rads == 0.0


def test_command_negative_twos_complement_and_mode_zero() -> None:
    # Vendor PDF p.17: -100 mm/s == 0xFF9C
    encoded = encode_velocity_command(-0.100, -0.250, -0.500)
    assert encoded[0] == 0x7B
    assert encoded[1] == 0x00  # Never trigger auto-recharge or IP frame
    assert encoded[3:5] == bytes((0xFF, 0x9C))
    decoded = decode_velocity_command(encoded)
    assert math.isclose(decoded.vx_ms, -0.100, abs_tol=1e-6)
    assert math.isclose(decoded.vy_ms, -0.250, abs_tol=1e-6)
    assert math.isclose(decoded.vz_rads, -0.500, abs_tol=1e-6)


def test_command_rejects_nonfinite_and_overflow() -> None:
    with pytest.raises(ValueError):
        encode_velocity_command(float("nan"), 0.0, 0.0)
    with pytest.raises(ValueError):
        encode_velocity_command(float("inf"), 0.0, 0.0)
    with pytest.raises(ValueError):
        encode_velocity_command(40.0, 0.0, 0.0)


def test_status_golden_vector_from_vendor_pdf() -> None:
    # Vendor PDF p.14-16:
    raw = bytes.fromhex(
        "7B 00 00 9B 00 00 FF DF 00 60 00 0C 40 A8 FF FD 00 06 00 1E 5B 87 82 7D"
    )
    t = decode_status_frame(raw)
    assert t.flag_stop == 0
    assert t.enabled is True
    assert math.isclose(t.vx_ms, 0.155, abs_tol=1e-6)
    assert math.isclose(t.vy_ms, 0.0, abs_tol=1e-6)
    assert math.isclose(t.vz_rads, -0.033, abs_tol=1e-6)
    assert math.isclose(t.az_ms2, 16552 / 1671.84, abs_tol=1e-4)
    assert math.isclose(t.battery_v, 23.431, abs_tol=1e-6)


def test_status_golden_vector_from_real_dy3070_estop_capture() -> None:
    # Real passive capture from dy3070 /dev/ttyACM0 with E-stop active:
    raw = bytes.fromhex(
        "7b 01 00 00 00 00 00 00 ff 8e 00 67 3f ca ff ef 00 07 00 00 62 d6 3a 7d"
    )
    t = decode_status_frame(raw)
    assert t.flag_stop == 1
    assert t.enabled is False
    assert (t.vx_ms, t.vy_ms, t.vz_rads) == (0.0, 0.0, 0.0)
    assert 9.7 < t.az_ms2 < 9.85
    assert t.gz_rads == 0.0
    assert math.isclose(t.battery_v, 25.302, abs_tol=1e-6)


def test_encode_status_zeroes_gz_when_flag_stop_nonzero() -> None:
    f_disabled = encode_status_frame(flag_stop=1, vx_ms=0.0, vy_ms=0.0, vz_rads=0.0, gz_rads=0.4)
    t_disabled = decode_status_frame(f_disabled)
    assert t_disabled.gz_rads == 0.0

    f_enabled = encode_status_frame(flag_stop=0, vx_ms=0.0, vy_ms=0.0, vz_rads=0.0, gz_rads=0.4)
    t_enabled = decode_status_frame(f_enabled)
    assert math.isclose(t_enabled.gz_rads, 0.4, abs_tol=1e-3)


def test_stream_parser_resync_split_aux_and_header_in_payload() -> None:
    # Construct a frame whose payload contains 0x7B (123 mm/s) and 0x7D (125 mm/s).
    f1 = encode_status_frame(flag_stop=0, vx_ms=0.123, vy_ms=0.125, vz_rads=0.250, battery_v=24.5)
    f2 = encode_status_frame(flag_stop=0, vx_ms=-0.200, vy_ms=0.050, vz_rads=-0.300, battery_v=24.4)

    # Valid 8-byte auto-recharge auxiliary frame (0x7C..0x7F).
    charge_body = bytes((AUTOCHARGE_HEADER, 0x00, 0x10, 0x00, 0x01, 0x01))
    charge_frame = charge_body + bytes((compute_bcc(charge_body), AUTOCHARGE_TAIL))

    # Valid 19-byte S21C ranger auxiliary frame (0xFA..0xFC).
    ranger_body = bytes((RANGER_HEADER,)) + bytes(16)
    ranger_frame = ranger_body + bytes((compute_bcc(ranger_body), RANGER_TAIL))

    # Corrupted frame (flipped BCC).
    bad = bytearray(f1)
    bad[22] ^= 0xFF

    stream = b"\x00\x7b\xaa\xbb" + bytes(bad) + f1 + charge_frame + ranger_frame + f2

    parser = UplinkFrameParser()
    decoded = []
    # Feed in awkward 5-byte chunks to exercise partial/coalesced reads.
    for start in range(0, len(stream), 5):
        decoded.extend(parser.feed(stream[start : start + 5], timestamp_s=1.0))

    assert len(decoded) == 2
    assert parser.frames_decoded == 2
    assert parser.aux_frames_skipped == 2
    assert math.isclose(decoded[0].vx_ms, 0.123, abs_tol=1e-6)
    assert math.isclose(decoded[0].vy_ms, 0.125, abs_tol=1e-6)
    assert math.isclose(decoded[1].vx_ms, -0.200, abs_tol=1e-6)
    assert math.isclose(decoded[1].vz_rads, -0.300, abs_tol=1e-6)


@pytest.mark.parametrize(
    ("vx", "vy", "vz", "radius"),
    [
        (0.25, 0.0, 0.0, 0.180),
        (0.0, 0.20, 0.0, 0.180),
        (0.0, 0.0, 0.50, 0.180),
        (-0.30, 0.15, -0.40, 0.290),
    ],
)
def test_omni_kinematics_round_trip(vx: float, vy: float, vz: float, radius: float) -> None:
    va, vb, vc = omni_inverse_kinematics(vx, vy, vz, turn_radius_m=radius)
    rx, ry, rz = omni_forward_kinematics(va, vb, vc, turn_radius_m=radius)
    assert math.isclose(rx, vx, abs_tol=1e-6)
    assert math.isclose(ry, vy, abs_tol=1e-6)
    assert math.isclose(rz, vz, abs_tol=1e-6)
