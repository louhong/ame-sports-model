import math

import pytest

from ame.models.pricing import (american_to_prob, break_even, cover_prob, expected_value,
                                implied_mean_margin, no_vig_two_way)


def test_american_and_novig():
    a, b = american_to_prob(-110), american_to_prob(-110)
    assert a == pytest.approx(0.5238, abs=1e-4)
    na, nb = no_vig_two_way(a, b)
    assert na == pytest.approx(0.5) and nb == pytest.approx(0.5)


def test_cover_prob_symmetry():
    # Market says home -5.5 at 50/50 -> mean margin 5.5 -> 50% cover at -5.5.
    mu = implied_mean_margin(-5.5, 0.5)
    assert mu == pytest.approx(5.5)
    assert cover_prob(mu, -5.5) == pytest.approx(0.5)
    assert cover_prob(mu, -5.5, side="away") == pytest.approx(0.5)
    # Getting more points is better for the dog.
    assert cover_prob(mu, -3.5, side="away") < cover_prob(mu, -7.5, side="away")


def test_integer_line_push_removed():
    p_home = cover_prob(4.0, -4.0)
    assert p_home == pytest.approx(0.5, abs=1e-6)


def test_break_even_and_ev():
    assert break_even(0.5) == 0.5
    assert break_even(0.5, fee_bps=100) == pytest.approx(0.505)
    assert expected_value(0.55, 0.5) == pytest.approx(0.05)
    with pytest.raises(ValueError):
        break_even(1.2)


def test_suspect_edge_rejected():
    from datetime import datetime, timezone
    from ame.config import get_settings
    from ame.models.ame import Prediction
    from ame.selection.engine import evaluate_side
    now = datetime.now(timezone.utc)
    pred = Prediction("v1-consensus", mean_margin=10.0, se=0.5, mean_margin_market=10.0)
    c = evaluate_side(pred, "g", -2.5, "home", 0.40, 5000, now, get_settings(), 12.5, 0, now=now)
    assert any(f.startswith("suspect_edge") for f in c.fails) and not c.qualified


def test_longshot_rejected():
    from datetime import datetime, timezone
    from ame.config import get_settings
    from ame.models.ame import Prediction
    from ame.selection.engine import evaluate_side
    now = datetime.now(timezone.utc)
    pred = Prediction("v1-consensus", 0.0, 0.5, 0.0)
    c = evaluate_side(pred, "g", -9.5, "home", 0.20, 5000, now, get_settings(), 12.5, 0, now=now)
    assert any(f.startswith("longshot") for f in c.fails) and not c.qualified
