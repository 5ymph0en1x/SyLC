# Shared fixtures for the model/TRT download tests.
#
# The pre-refactor tree provided `app` from a root-level conftest that was not
# part of the recovered corpus; recreated here with the same pattern the
# current suite uses (see tests/test_premium_controls_overlay.py): reuse the
# process-wide QApplication if one exists, never tear it down (Qt forbids a
# second QApplication in the same process).
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])
