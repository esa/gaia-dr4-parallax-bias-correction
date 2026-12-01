# Copyright (c) Lund University, 2026.
#
# This file is subject to the terms and conditions defined in file 'LICENSE.txt', which
# is part of this source code package. No part of the package, including
# this file, may be copied, modified, propagated, or distributed except according to
# the terms contained in the file 'LICENSE.txt'.

# Authors: Lennart Lindegren and David Hobbs, Lund University, Sweden.

#######################################################################################

# Unit test for function calcZ.py
#
# This script tests the calculation of Z, eZ, and covZ in the call
# Z, eZ, covZ = calcZ(G, C, ra, dec, nargout=3)
# using the distributed data (knots_X.csv, xValp_X.csv, and xCov_X.csv,
# where X is a specific solution) against non-truncated values pre-computed
# as part of the bias estimation process. The test uses a sample of some
# 65000 random sources well distributed over the sky and in magnitude (G)
# and colour (C). The covariance of Z is tested for a smaller subset of
# about 500 sources obtained by the filter dec > 70.
#
# LL 2022-02-02 for A48 provisional bias estimate (LL-139)
# LL 2026-02-13 adapted for A48 final bias estimate (DPACP-207)

import numpy as np
import pandas as pd
import time
import sys
import os

# ensure the A48Final directory is on the path when running from elsewhere
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# reset module-level persistent state between solutions
import basisMag as _basisMag_mod
import basisCol as _basisCol_mod
import calcZ as _calcZ_mod

def reset_persistent_state():
    """Reset all module-level persistent state (equivalent to MATLAB 'clear all')."""
    _basisMag_mod._SG = None
    _basisMag_mod._gamma = None
    _basisMag_mod._I = None
    _basisCol_mod._SC = None
    _basisCol_mod._J = None
    _basisCol_mod._Cref = None
    _basisCol_mod._Cmin = None
    _basisCol_mod._Cmax = None
    _calcZ_mod._sol = None
    _calcZ_mod._S = None
    _calcZ_mod._SG = None
    _calcZ_mod._SC = None
    _calcZ_mod._i = None
    _calcZ_mod._j = None
    _calcZ_mod._k = None
    _calcZ_mod._l = None
    _calcZ_mod._m = None
    _calcZ_mod._x = None
    _calcZ_mod._K = None
    _calcZ_mod._lMax = None
    _calcZ_mod._covX = None

from calcZ import calcZ

# tolerances (coefficients are given to the nearest 1e-6 mas, so 1e-5 mas
# is reasonable for Z and eZ. Cov(x) is of the order of 1e-5 mas^2 and is
# given to 7 significant digits, so a reasonable tolerance is 1e-11 mas^2):
tolZ = 1e-5
tolEZ = 1e-5
tolCovZ = 1e-11

# function to test:
f = calcZ

# test data:
data = 'TestData/dr4data'
# dr4test.parquet has 65749 rows generated with the query
# SELECT a.source_id, a.ra, a.dec, a.parallax, a.nu_eff_used_in_astrometry,
# CAST(ESDC_IF_THEN_ELSE('p.unreliable_g IS TRUE OR p.phot_g_mean_mag IS NULL', a.raw_g_mean_mag, p.phot_g_mean_mag) AS REAL) AS g_ast
# FROM user_dr4int6.all_source_astrometry AS a, user_dr4int6.all_source_photometry AS p
# WHERE a.source_id = p.source_id AND a.random_index_as < 100000
# AND a.astrometric_params = 95 AND a.astro_pipeline = 3 AND a.quality_flag = 0

# read file with input data for the tests:
astroData = f'{data}.parquet'
T = pd.read_parquet(astroData)
source_id = T['source_id'].values
ra = T['ra'].values
dec = T['dec'].values
G = T['g_ast'].values
C = T['nu_eff_used_in_astrometry'].values
n = len(G)

# solutions to test:
for sol in ['A48_HX30', 'A48_CY31']:

    # reset persistent state before each solution
    # (equivalent to MATLAB 'clear all' which erases persistent data in basisMag etc)
    reset_persistent_state()

    print(f'\n-----------------------------------------------')
    print(f'Test of function calcZ using solution {sol}:')
    print(f'-----------------------------------------------')
    nFail = 0

    # initialize
    # (S = structure with solution data from the csv files)
    S = f(sol)

    # read file with pre-computed Z and eZ:
    zData = f'{data}_Z_{sol}.parquet'
    TZ = pd.read_parquet(zData)
    source_id0 = TZ['source_id'].values  # these should be the same as source_id
    Z0 = TZ['Z'].values
    eZ0 = TZ['eZ'].values

    # test Z and eZ:
    Z, eZ = f(G, C, ra, dec, nargout=2)
    maxErrZ = np.max(np.abs(Z - Z0))
    maxErrEZ = np.max(np.abs(eZ - eZ0))
    print(f'max absolute difference in Z = {maxErrZ:g}')
    if maxErrZ > tolZ:
        print(f'-- difference in Z exceeds the tolerance ({tolZ:g} mas)')
        nFail += 1
    print(f'max absolute difference in eZ = {maxErrEZ:g}')
    if maxErrEZ > tolEZ:
        print(f'-- difference in eZ exceeds the tolerance ({tolEZ:g} mas)')
        nFail += 1

    # test computing the variance of meanZ = W'Z:
    W = np.ones((n, 1)) / n
    Z, eZ, varWZ = f(G, C, ra, dec, W=W, nargout=3)
    print(f'formal uncertainty of mean(Z) is {np.sqrt(varWZ.item()):g} mas')

    # computing covZ for 65k sources is not practicable, so only the subset
    # dec > 70 deg is used, which gives about 500 sources:
    p = np.where(dec > 70)[0]
    np_count = len(p)

    # read file with pre-computed cov(Z) for subsample p:
    covData = f'{data}_CovZ_{sol}.parquet'
    TCov = pd.read_parquet(covData)
    covZp0 = np.zeros((np_count, np_count))
    for k_idx in range(len(TCov)):
        # row/col indices in the parquet are 1-based (MATLAB convention)
        i_idx = int(TCov['row'].iloc[k_idx]) - 1
        j_idx = int(TCov['col'].iloc[k_idx]) - 1
        val = float(TCov['val'].iloc[k_idx])
        covZp0[i_idx, j_idx] = val
        covZp0[j_idx, i_idx] = val

    # test covZ:
    Zp, eZp, covZp = f(G[p], C[p], ra[p], dec[p], nargout=3)

    maxErrCovZ = np.max(np.abs(covZp - covZp0))
    print(f'max absolute difference in covZp = {maxErrCovZ:g}')
    if maxErrCovZ > tolCovZ:
        print(f'-- difference in covZp exceeds the tolerance ({tolCovZ:g} mas^2)')
        nFail += 1

    print(f'{nFail} failures')

    # timing:

    # random sources
    n1 = 10000
    G1 = 6.0 + 15.0 * np.random.rand(n1)
    C1 = 1.0 + 1.0 * np.random.rand(n1)
    ra1 = 360.0 * np.random.rand(n1)
    dec1 = np.degrees(np.arcsin(2.0 * np.random.rand(n1) - 1.0))
    W1 = np.ones((n1, 1)) / n1

    print(f'\ntiming for {n1} random sources:')
    tic = time.perf_counter()
    Z = f(G1, C1, ra1, dec1, nargout=1)
    t1 = time.perf_counter() - tic
    Z, eZ = f(G1, C1, ra1, dec1, nargout=2)
    t2 = time.perf_counter() - tic
    Z, eZ, covZ = f(G1, C1, ra1, dec1, nargout=3)
    t3 = time.perf_counter() - tic
    Z, eZ, covWZ = f(G1, C1, ra1, dec1, W=W1, nargout=3)
    t4 = time.perf_counter() - tic
    print(f'Z            = {t1*1e3:f} ms')
    print(f'Z, eZ        = {(t2-t1)*1e3:f} ms')
    print(f'Z, eZ, covZ  = {(t3-t2)*1e3:f} ms')
    print(f'Z, eZ, covWZ = {(t4-t3)*1e3:f} ms')

# end for sol
