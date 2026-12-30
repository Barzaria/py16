"""Unit tests for py16.maps - tile map layers 0..3 and sprite flags."""
from py16 import state
from py16.maps import mset, mget, mclear, fset, fget, NUM_LAYERS
from py16.core import MAP_W, MAP_H


# ---------------------------------------------------------------- layers
def test_num_layers_is_4():
    assert NUM_LAYERS == 4


def test_mset_mget_roundtrip_each_layer(engine):
    for layer in range(NUM_LAYERS):
        mset(3 + layer, 4, 100 + layer, layer=layer)
        assert mget(3 + layer, 4, layer=layer) == 100 + layer


def test_layers_are_independent(engine):
    for layer in range(NUM_LAYERS):
        mset(7, 8, 10 + layer, layer=layer)
    for layer in range(NUM_LAYERS):
        assert mget(7, 8, layer=layer) == 10 + layer


def test_default_layer_is_layer_zero(engine):
    mset(2, 2, 77)                                # no layer= argument
    assert mget(2, 2) == 77
    assert mget(2, 2, layer=0) == 77
    assert state.map_data[2][2] == 77             # back-compat storage
    # nothing leaked into the other layers
    for layer in (1, 2, 3):
        assert mget(2, 2, layer=layer) == 0


def test_mset_masks_sprite_id(engine):
    mset(1, 1, 0xFFFF)
    assert mget(1, 1) == 0x3FF                    # & 0x3FF


def test_mset_mget_bounds(engine):
    mset(-1, 0, 5)
    mset(0, -1, 5)
    mset(MAP_W, 0, 5)
    mset(0, MAP_H, 5)
    assert mget(-1, 0) == 0
    assert mget(0, -1) == 0
    assert mget(MAP_W, 0) == 0
    assert mget(0, MAP_H) == 0
    assert mget(999, 999, layer=2) == 0


def test_mclear_only_touches_its_layer(engine):
    mset(1, 1, 5, layer=0)
    mset(1, 1, 6, layer=1)
    mclear(layer=0)
    assert mget(1, 1, layer=0) == 0
    assert mget(1, 1, layer=1) == 6


# ----------------------------------------------------------------- flags
def test_fset_fget_roundtrip(engine):
    fset(5, 3, True)
    assert fget(5, 3) is True
    assert fget(5) == 0b1000
    fset(5, 3, False)
    assert fget(5, 3) is False
    assert fget(5) == 0


def test_fget_full_byte(engine):
    fset(5, 0, True)
    fset(5, 7, True)
    assert fget(5) == 0b10000001
    assert fget(5, None) == 0b10000001


def test_fset_combines_bits(engine):
    fset(9, 1, True)
    fset(9, 2, True)
    assert fget(9) == 0b110
    fset(9, 1, False)
    assert fget(9) == 0b100


def test_flag_index_out_of_range(engine):
    fset(5, 8, True)              # ignored
    fset(5, -1, True)             # ignored
    assert fget(5) == 0
    assert fget(5, 8) is False
    assert fget(5, -1) is False


def test_sprite_id_wraps_mod_1024(engine):
    fset(1024 + 5, 1, True)
    assert fget(5, 1) is True
    assert fget(1024 + 5, 1) is True


def test_flags_default_false(engine):
    assert fget(0) == 0
    assert fget(0, 0) is False
    assert isinstance(fget(0, 0), bool)
