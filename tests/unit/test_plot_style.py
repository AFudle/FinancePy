# Copyright (C) 2018-2026 Dominic O'Kane

from types import SimpleNamespace

import matplotlib as mpl
import pytest

from financepy.utils import plot_style


ALL_PROGRAMS = plot_style.LATEX_PROGRAMS
ALL_PACKAGES = plot_style.LATEX_PACKAGES


@pytest.mark.parametrize(
    ("programs", "packages", "expected"),
    [
        ((), (), False),
        (("latex", "kpsewhich"), ALL_PACKAGES, False),
        (ALL_PROGRAMS, ALL_PACKAGES[1:], False),
        (ALL_PROGRAMS, ALL_PACKAGES, True),
    ],
)
def test_latex_is_only_used_if_it_is_installed(
    monkeypatch, programs, packages, expected
):
    """Matplotlib raises an error for every plot if LaTeX is on but incomplete."""

    def run(command, **_):
        missing = set(command[1:]) - set(packages)
        return SimpleNamespace(returncode=1 if missing else 0)

    monkeypatch.setattr(
        plot_style.shutil, "which", lambda name: name if name in programs else None
    )
    monkeypatch.setattr(plot_style.subprocess, "run", run)

    with mpl.rc_context():
        plot_style.set_plot_style()
        assert mpl.rcParams["text.usetex"] is expected


@pytest.mark.parametrize(
    ("usetex", "label", "expected"),
    [
        (False, "Yield (%)", "Yield (%)"),
        (True, "Yield (%)", r"Yield (\%)"),
        (True, r"Yield (\%)", r"Yield (\%)"),
    ],
)
def test_percent_label(usetex, label, expected):
    with mpl.rc_context({"text.usetex": usetex}):
        assert plot_style.percent_label(label) == expected
