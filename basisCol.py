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
_SC = None
_J = None     # polynomial order
_Cref = None  # reference colour
_Cmin = None  # minimum colour
_Cmax = None  # maximum colour


def basisCol(C=None):
    """Basis functions for colour dependence, currently a low-order polynomial.
    For a given effective wavenumber C (in 1/mum), this function returns an
    array c of length J containing the values of the colour basis functions
    c_j(C), j=0...J-1, at C. If C is an array of n values, it returns a
    matrix with J rows and n columns (one column per magnitude). If called
    without an argument, it returns a structure defining the function.

    On the first call, the argument (C) must be a string identifying the
    solution, e.g. 'A48_CY31'.

    LL 2026-02-13
    """

    global _SC, _J, _Cref, _Cmin, _Cmax

    if C is None:
        if _SC is None:
            raise RuntimeError('basisCol needs to be initialized before it is called')
        else:
            # returns c as a structure containing all relevant information
            return _SC

    if isinstance(C, str) or _SC is None:
        # the function needs to be (re)initialized

        if isinstance(C, str):

            # assume that the argument is the solution identifier:
            sol = C

            # initialize the function:
            nuEffFile = f'nuEff_{sol}.csv'
            T = pd.read_csv(nuEffFile, skipinitialspace=True)
            _J = int(T['order'].iloc[0])
            _Cref = float(T['Cref'].iloc[0])
            _Cmin = float(T['Cmin'].iloc[0])
            _Cmax = float(T['Cmax'].iloc[0])

            # save info in structure SC:
            from types import SimpleNamespace
            _SC = SimpleNamespace()
            _SC.sol = sol
            _SC.type = str(T['type'].iloc[0])
            _SC.order = _J
            _SC.Cref = _Cref
            _SC.Cmin = _Cmin
            _SC.Cmax = _Cmax
            return _SC

        else:
            raise RuntimeError('to initialize basisCol, give the solution name as argument')

    C = np.atleast_1d(np.asarray(C, dtype=float))
    n = len(C)  # number of sources

    # the following implements type = 'polynomial' for arbitrary order >= 1:
    X = np.maximum(_Cmin, np.minimum(_Cmax, C))
    Xnorm = (X - _Cref) / 0.3

    c = np.zeros((_J, n))
    c[0, :] = 1
    for j in range(1, _J):
        c[j, :] = Xnorm ** j

    return c
