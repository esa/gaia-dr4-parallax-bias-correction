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

# Persistent state (module-level, equivalent to MATLAB persistent variables)
_SG = None
_gamma = None  # knot sequence
_I = None      # number of knots


def basisMag(G=None):
    """Basis functions for magnitude dependence, currently a linear spline.
    For a given magnitude G, this function returns an array g of length I
    containing the values of the magnitude basis functions g_i(G), i=0...I-1,
    at G. If G is an array of n values, it returns a matrix with I rows and
    n columns (one column per magnitude). If called without an argument, it
    returns a structure defining the function.

    On the first call, the argument (G) must be a string identifying the
    solution, e.g. 'A48_CY31'.

    LL 2026-02-13
    """

    global _SG, _gamma, _I

    if G is None:
        if _SG is None:
            raise RuntimeError('basisMag needs to be initialized before it is called')
        else:
            # returns g as a structure containing all relevant information
            return _SG

    if isinstance(G, str) or _SG is None:
        # the function needs to be (re)initialized

        if isinstance(G, str):

            # assume that the argument is the solution identifier:
            sol = G

            # initialize the function:
            knotFile = f'knots_{sol}.csv'
            T = pd.read_csv(knotFile)
            _gamma = T['gamma'].values
            _I = len(_gamma)

            # save info in structure SG (as a dict with dot-access via SimpleNamespace):
            from types import SimpleNamespace
            _SG = SimpleNamespace()
            _SG.sol = sol
            _SG.type = 'spline'
            _SG.order = 2
            _SG.knots = _gamma
            return _SG

        else:
            raise RuntimeError('to initialize basisMag, give the solution name as argument')

    G = np.atleast_1d(np.asarray(G, dtype=float))
    n = len(G)  # number of sources
    g = np.zeros((_I, n))

    # the following implements type = 'spline' for order = 2 (linear):
    g[0, :] = np.maximum(0, np.minimum(1, (_gamma[1]-G) / (_gamma[1]-_gamma[0])))
    for i in range(1, _I-1):
        g[i, :] = np.maximum(0, np.minimum((G-_gamma[i-1]) / (_gamma[i]-_gamma[i-1]),
                                           (_gamma[i+1]-G) / (_gamma[i+1]-_gamma[i])))
    g[_I-1, :] = np.maximum(0, np.minimum(1, (G-_gamma[_I-2]) / (_gamma[_I-1]-_gamma[_I-2])))

    return g
