# -*- coding: utf-8 -*-
"""Tests for ``StellarPopulation.free_speclib``.

A release cannot be undone in a process, so each test releases the library in
a forked child. This process builds two SSP slots and the reference spectra
first, and it never releases the library.
"""

import multiprocessing
import os
import sys

import numpy as np
import pytest

from fsps import StellarPopulation
from fsps.fsps import driver

pytestmark = pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="each release runs in a forked child",
)


def _spectra(sp, cases):
    """Return the spectrum of each (logzsol, dust2, tage) in ``cases``."""
    spectra = []
    for logzsol, dust2, tage in cases:
        sp.params["logzsol"] = logzsol
        sp.params["dust2"] = dust2
        spectra.append(sp.get_spectrum(tage=tage)[1])
    return spectra


@pytest.fixture(scope="module")
def built():
    """Build two slots. Return the population, the cases, their reference
    spectra, a metallicity index that is built and one that is not."""
    sp = StellarPopulation(zcontinuous=1)
    logz = np.log10(sp.zlegend / sp.solar_metallicity)
    k = int(np.clip(np.argmin(np.abs(logz)), 0, len(logz) - 3))
    # log Z between these two values needs only slots k + 1 and k + 2
    lo, hi = logz[k], logz[k + 1]
    cases = [
        (lo + 0.5 * (hi - lo), 0.0, 0.0),
        (lo + 0.3 * (hi - lo), 0.5, 1.0),
        (lo + 0.8 * (hi - lo), 0.2, 5.0),
    ]
    return sp, cases, _spectra(sp, cases), k + 1, k + 3


def _in_child(target, *args):
    """Run ``target(conn, *args)`` in a forked child. Return what it sent, or
    None if it sent nothing, and its exit code."""
    ctx = multiprocessing.get_context("fork")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=target, args=(writer, *args))
    proc.start()
    writer.close()
    try:
        sent = reader.recv()
    except EOFError:
        sent = None
    proc.join()
    reader.close()
    return sent, proc.exitcode


def _error(call):
    """Return the message of the RuntimeError that ``call`` raises, or None."""
    try:
        call()
    except RuntimeError as err:
        return str(err)
    return None


def _release_spectra(conn, sp, cases):
    sp.free_speclib()
    first = driver.has_speclib()
    sp.free_speclib()
    conn.send((first, driver.has_speclib(), _spectra(sp, cases)))


def test_free_speclib_spectra(built):
    """Spectra from the stored SSPs are unchanged by a release, and a second
    release does nothing."""
    sp, cases, references, _, _ = built
    (first, second, spectra), exitcode = _in_child(_release_spectra, sp, cases)
    assert exitcode == 0
    assert (first, second) == (0, 0)
    for spectrum, reference in zip(spectra, references):
        assert np.array_equal(spectrum, reference)
    assert driver.has_speclib() == 1


def _release_imf(conn, sp, cases):
    sp.free_speclib()
    imf_type = sp.params["imf_type"]
    sp.params["imf_type"] = 1
    error = _error(lambda: sp.get_spectrum(tage=1.0))
    sp.params["imf_type"] = imf_type
    conn.send((error, _spectra(sp, cases[:1])[0]))


def test_free_speclib_ssp_params(built):
    """A changed SSP parameter raises and keeps the stored SSPs, so the old
    value gives the reference spectrum again."""
    sp, cases, references, _, _ = built
    (error, spectrum), exitcode = _in_child(_release_imf, sp, cases)
    assert exitcode == 0
    assert "free_speclib" in error
    assert np.array_equal(spectrum, references[0])


def _release_builders(conn, sp, zmet):
    sp.free_speclib()
    conn.send(
        [
            _error(lambda: sp.build_ssps(zmet=zmet, afeindx=1, processes=1)),
            _error(lambda: sp._get_stellar_spectrum(1.0, 3.76, 1.0, 4.44, 0, 0.5)),
            _error(sp.isochrones),
        ]
    )


def test_free_speclib_builders(built):
    """build_ssps, _get_stellar_spectrum and isochrones raise after a release."""
    sp, _, _, zmet, _ = built
    errors, exitcode = _in_child(_release_builders, sp, zmet)
    assert exitcode == 0
    for error in errors:
        assert "free_speclib" in error


def _release_build(conn, sp, zmet, path):
    # FSPS writes its message to standard output
    os.dup2(os.open(path, os.O_WRONLY | os.O_CREAT), 1)
    sp.free_speclib()
    driver.get_ssp_slot(driver.get_nspec(), driver.get_ntfull(), zmet, 1)
    conn.send("built")


def test_free_speclib_unbuilt_slot(built, tmp_path):
    """Building a slot after a release stops the process with exit code 1 and
    a message."""
    sp, _, _, _, zmet = built
    path = tmp_path / "stdout.txt"
    sent, exitcode = _in_child(_release_build, sp, zmet, path)
    assert sent is None
    assert exitcode == 1
    assert "GETSPEC ERROR" in path.read_text()


def _vmrss():
    """Return the resident memory of this process in bytes."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return 1024 * int(line.split()[1])


def _release_vmrss(conn, sp):
    before = _vmrss()
    sp.free_speclib()
    conn.send(before - _vmrss())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="VmRSS needs Linux")
def test_free_speclib_memory(built):
    """A release lowers the resident memory by about the size of the library."""
    sp = built[0]
    # 4 byte reals on the 80 by 14 grid in logt and logg of the C3K libraries
    size = 4 * driver.get_nspec() * driver.get_nz() * driver.get_nafe() * 80 * 14
    freed, exitcode = _in_child(_release_vmrss, sp)
    assert exitcode == 0
    assert 0.9 * size < freed < 1.1 * size
