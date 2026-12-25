"""The dashboard renders every selection from the committed results without errors."""

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit", reason="needs the [dashboard] extra")

from streamlit.testing.v1 import AppTest  # noqa: E402

from navfusion.data.kitti_loader import TEST_DRIVES  # noqa: E402

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def app():
    return AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=30).run()


@pytest.mark.parametrize("drive", TEST_DRIVES)
@pytest.mark.parametrize("pattern", ["A", "B", "C"])
def test_every_selection_shows_the_evaluated_numbers(app, drive, pattern):
    app.selectbox[0].set_value(drive)
    app.selectbox[1].set_value(pattern)
    app.selectbox[2].set_value(3)
    app.run()
    assert not app.exception
    metrics = pd.read_csv(ROOT / "results" / "metrics.csv")
    rows = metrics.query("drive == @drive and pattern == @pattern and seed == 3")
    expected = [f"{e:.1f} m" for e in rows["outage_end_error"]]
    assert [m.value for m in app.metric] == expected


def test_whole_drive_view(app):
    app.toggle[0].set_value(True).run()
    assert not app.exception
