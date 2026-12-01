# Copyright (c) Lund University, 2026.
#
# This file is subject to the terms and conditions defined in file 'LICENSE.txt', which
# is part of this source code package. No part of the package, including
# this file, may be copied, modified, propagated, or distributed except according to
# the terms contained in the file 'LICENSE.txt'.

# Authors: Lennart Lindegren and David Hobbs, Lund University, Sweden.

#######################################################################################

import numpy as np
import pandas as pd
from types import SimpleNamespace
from basisMag import basisMag
from basisCol import basisCol
from basisPos import basisPos

# Persistent state (module-level, equivalent to MATLAB persistent variables)
_sol = None
_S = None
_SG = None
_SC = None
_i = None    # magnitude index array (0-based)
_j = None    # colour index array (0-based)
_k = None    # position index array (0-based), k = l*(l+1) + m
_l = None    # degree array
_m = None    # order array
_x = None    # model parameters [mas]
_K = None    # number of parameters
_lMax = None
_covX = None # covariance matrix of parameters [mas^2]


def calcZ(G=None, C=None, ra=None, dec=None, W=None, nargout=1):
    """For given magnitude (G), effective wavenumber (C, in 1/mum), and
    position (ra, dec, in deg), this function returns an estimate of the
    parallax bias Z [mas] and optionally its formal uncertainty eZ [mas].
    If the optional argument W is given it also returns covWtZ [mas^2],
    the covariance of W'*Z (the linear combinations of Z specified by the
    columns of W).

    The function calcZ must be initialized by specifying the required
    solution as the argument in a first call, e.g. calcZ('A48_HX30').
    It is then initialized using the CSV files associated with the
    solution (e.g. knots_A48_HX30.csv, xValp_A48_HX20.csv, and
    xCov_A48_HX20.csv for solution A48_HX30). If the function is
    subsequently called without an argument, it returns a structure
    containing all relevant information about the solution.

    After initialization, the arguments G, C, ra, dec can be scalars (for
    a single source) or arrays of size [n] (for n sources). The returned
    Z and eZ have the same dimension as G, that is [n]. The matrix W (if
    provided) should be of dimension [n,m], where m is the number of linear
    combinations of Z considered. The returned matrix covWtZ is of dimension
    [m,m].

    The covariance of Z can be obtained by setting W = eye(n), that is the
    identity matrix of size [n,n], or by calling with nargout=3 without W.
    Note that the covariance of Z is a full matrix of size n^2, which cannot
    be computed if n is too large.
    In many applications this limitation can be circumvented by a more clever
    use of argument W, as illustrated by the following example: the mean
    value of Z is given by meanZ = W'*Z, where W = ones(n,1)/n is of
    dimension [n,1]. Calling calcZ(G, C, ra, dec, W=W, nargout=3) then
    returns the variance of meanZ as the [1,1] matrix (scalar) covWtZ.
    This avoids the generation of an intermediate matrix of size [n,n] and
    therefore works for much larger n.

    Control the number of outputs with the nargout parameter:
      nargout=1: Z = calcZ(G, C, ra, dec)           [if only Z is needed]
      nargout=2: Z, eZ = calcZ(G, C, ra, dec, nargout=2)  [Z and eZ]
      nargout=3: Z, eZ, covZ = calcZ(G, C, ra, dec, nargout=3)  [all three]
      nargout=3 with W: Z, eZ, covWZ = calcZ(G, C, ra, dec, W=W, nargout=3)
    As a final caveat, eZ and covZ are formal quantities from the
    least-squares fit and do not represent the actual uncertainties of Z;
    they do not include modelling errors, which are considerable.

    LL 2022-01-31
    LL 2023-11-20 adapted for AGIS-4.8 provisional bias function
    LL 2026-02-13 adapted for AGIS-4.8 final bias function
    """

    global _sol, _S, _SG, _SC, _i, _j, _k, _l, _m, _x, _K, _lMax, _covX

    if G is None:
        if _S is None:
            raise RuntimeError('calcZ needs to be initialized before it is called')
        else:
            # returns Z as a structure containing all relevant information
            return _S

    if isinstance(G, str) or _S is None:
        # this is the first call, or functions need to be (re)initialized

        if isinstance(G, str):

            # assume that the first argument is the solution identifier:
            _sol = G

            # initialize the magnitude basis function and get info about it:
            _SG = basisMag(_sol)

            # initialize the colour basis function and get info about it:
            _SC = basisCol(_sol)

            # read model parameters (xijlm) and associated indices:
            # (Note: table T has a column T.p containing the row index of the
            # table, running from from 0 to K-1. This is the row/column index
            # by which the [K,K] matrix covX is populated, and it is handy to
            # have e.g. if the table is printed or imported to a spreadsheet,
            # but it is not really needed here.)
            xFile = f'xValp_{_sol}.csv'
            T = pd.read_csv(xFile)
            _i = T['i'].values
            _j = T['j'].values
            _l = T['l'].values
            _m = T['m'].values
            _k = _l * (_l + 1) + _m
            _x = T['xijlm'].values * 0.001  # convert to [mas]
            _K = len(_x)
            _lMax = int(np.max(_l))

            # populate the symmetric covariance matrix from the table:
            covFile = f'xCov_{_sol}.csv'
            U = pd.read_csv(covFile)
            p = U['p'].values
            q = U['q'].values
            covPq = U['cov'].values * 1e-6  # convert to [mas^2]
            _covX = np.zeros((_K, _K))
            for r in range(len(p)):
                _covX[p[r], q[r]] = covPq[r]  # indices p and q start from 0
                _covX[q[r], p[r]] = covPq[r]

            # save all relevant info in structure S:
            _S = SimpleNamespace()
            _S.sol = _sol
            _S.SG = _SG
            _S.SC = _SC
            _S.i = _i
            _S.j = _j
            _S.k = _k
            _S.l = _l
            _S.m = _m
            _S.x = _x
            _S.K = _K
            _S.lMax = _lMax
            _S.covX = _covX
            return _S

        else:
            raise RuntimeError('to initialize calcZ, give the solution name as argument')

    # check number and dimension of arguments:
    if C is None or ra is None or dec is None:
        raise ValueError('needs at least 4 arguments: G, C, ra, dec')
    G = np.atleast_1d(np.asarray(G, dtype=float))
    C = np.atleast_1d(np.asarray(C, dtype=float))
    ra = np.atleast_1d(np.asarray(ra, dtype=float))
    dec = np.atleast_1d(np.asarray(dec, dtype=float))
    n = len(G)  # number of sources to process
    if len(C) != n:
        raise ValueError(f'length of C must be {n}')
    if len(ra) != n:
        raise ValueError(f'length of ra must be {n}')
    if len(dec) != n:
        raise ValueError(f'length of dec must be {n}')
    if W is not None and np.asarray(W).shape[0] != n:
        raise ValueError(f'W must have {n} rows')

    g = basisMag(G)                                         # dim = [I,n]
    c = basisCol(C)                                         # dim = [J,n]
    y, _ = basisPos(_lMax, ra*np.pi/180, dec*np.pi/180)    # dim = [(lMax+1)^2,n]
    A = g[_i, :] * c[_j, :] * y[_k, :]                    # dim = [K,n]
    Z = A.T @ _x

    if nargout > 1:
        # must compute eZ and perhaps covWtZ:
        CA = _covX @ A
        eZ = np.sqrt(np.sum(A * CA, axis=0))
        if nargout == 3:
            # must compute covWtZ:
            if W is None:
                # assume W = eye(n):
                covWtZ = A.T @ CA
            else:
                # W is provided, return cov(W'*Z):
                W = np.asarray(W)
                covWtZ = (A @ W).T @ (CA @ W)
            return Z, eZ, covWtZ
        return Z, eZ

    return Z
