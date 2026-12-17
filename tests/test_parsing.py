import numpy as np
import pytest

from csi_pipeline import config
from csi_pipeline.parsing import CsiParseError, csi_amplitude, csi_to_complex, parse_csi_line

from conftest import make_csi_line, make_csi_values


def test_parses_valid_line(rng):
    vals = make_csi_values(rng)
    pkt = parse_csi_line(make_csi_line(7, 123456, vals, rssi=-60))
    assert pkt.seq == 7 and pkt.rssi == -60 and pkt.local_timestamp_us == 123456
    assert pkt.channel == 12 and pkt.first_word_invalid
    assert pkt.csi.dtype == np.int8 and pkt.csi.shape == (128,)
    assert pkt.csi.tolist() == vals


def test_parses_real_recorded_line():
    line = ('CSI_DATA,1969,72:d3:c2:b9:d1:52,-53,11,1,7,0,1,1,0,0,0,1,-97,0,12,0,28680500,0,83,1,128,1,"['
            + ",".join(["83", "-80", "4", "0"] + ["-3", "-16"] * 62) + ']"')
    pkt = parse_csi_line(line)
    assert pkt.seq == 1969 and pkt.noise_floor == -97


@pytest.mark.parametrize("mutate, reason", [
    (lambda s: s.replace("CSI_DATA", "XXX", 1), "CSI_DATA"),
    (lambda s: s[:-30] + "��" + s[-28:], "non-integer"),
    (lambda s: s.replace(",128,1,", ",128,1,5,", 1), "fields"),
    (lambda s: s.replace('"[', '"', 1), "enclosed"),
    (lambda s: s.replace(",128,1,", ",64,1,", 1), "len field"),
    (lambda s: s.replace(",-97,", ",abc,", 1), "non-integer field"),
])
def test_rejects_malformed(rng, mutate, reason):
    line = mutate(make_csi_line(1, 1, make_csi_values(rng)))
    with pytest.raises(CsiParseError, match=reason):
        parse_csi_line(line)


def test_rejects_wrong_length(rng):
    with pytest.raises(CsiParseError, match="length"):
        parse_csi_line(make_csi_line(1, 1, make_csi_values(rng)[:126]))


def test_rejects_out_of_int8_range(rng):
    vals = make_csi_values(rng)
    vals[10] = 300
    with pytest.raises(CsiParseError, match="int8"):
        parse_csi_line(make_csi_line(1, 1, vals))


def test_complex_uses_imag_then_real_order():
    csi = np.zeros(128, dtype=np.int8)
    csi[2 * 5] = 3   # imag of slot 5
    csi[2 * 5 + 1] = 4  # real of slot 5
    h = csi_to_complex(csi)
    assert h[5] == pytest.approx(4 + 3j)
    assert np.abs(h[5]) == pytest.approx(5.0)


def test_amplitude_selects_51_usable_subcarriers(rng):
    csi = np.asarray(make_csi_values(rng), dtype=np.int8)
    amp = csi_amplitude(np.stack([csi, csi]))
    assert amp.shape == (2, 51)
    assert np.all(amp > 0)


def test_subcarrier_mapping():
    assert config.slot_to_subcarrier(0) == 0
    assert config.slot_to_subcarrier(31) == 31
    assert config.slot_to_subcarrier(32) == -32
    assert config.slot_to_subcarrier(63) == -1
    assert config.USABLE_SUBCARRIERS[0] == -26 and config.USABLE_SUBCARRIERS[-1] == 26
    assert 0 not in config.USABLE_SUBCARRIERS and 1 not in config.USABLE_SUBCARRIERS
    assert len(config.USABLE_SLOTS) == 51
