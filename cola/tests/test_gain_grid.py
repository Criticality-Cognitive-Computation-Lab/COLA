import numpy as np
import pytest

from Compare_CNN.task.classification.sequence_utils import parse_gain_grid as parse_conv_gain_grid
from Compare_RNN.task.common.sequence_core import parse_gain_grid as parse_rnn_gain_grid


@pytest.mark.parametrize("spec", [None, "", " , , "])
def test_gain_grid_keeps_each_family_default_precision(spec):
    default = np.linspace(0.5, 1.8, 12)

    assert parse_conv_gain_grid(spec, default) is default
    rnn_grid = parse_rnn_gain_grid(spec, iter(default))
    assert rnn_grid.dtype == np.float32
    np.testing.assert_array_equal(rnn_grid, default.astype(np.float32))


@pytest.mark.parametrize("parse", [parse_conv_gain_grid, parse_rnn_gain_grid])
def test_gain_grid_parses_custom_values_in_order(parse):
    gains = parse(" 1.8, , 0.125, 1.8, ", np.array([0.5]))
    assert gains.dtype == np.float32
    np.testing.assert_array_equal(gains, np.array([1.8, 0.125, 1.8], dtype=np.float32))

    with pytest.raises(ValueError):
        parse("1.8, invalid", np.array([0.5]))
