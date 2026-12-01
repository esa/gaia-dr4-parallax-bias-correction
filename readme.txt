[//]: # (Copyright &#40;c&#41; Lund University, 2026.)
[//]: # ()
[//]: # (This file is subject to the terms and conditions defined in file 'LICENSE.txt', which)
[//]: # (is part of this source code package. No part of the package, including)
[//]: # (this file, may be copied, modified, propagated, or distributed except according to)
[//]: # (the terms contained in the file ‘LICENSE.txt’.)
[![License: ESA permissive](https://img.shields.io/badge/ESA%20Public%20License-Permissive-blue.svg)](https://github.com/esa/gaia-jupyter-notebooks/blob/main/LICENSE.txt)

## License
This project is licensed under the terms included in the [LICENSE.txt](LICENSE.txt) file.

# GaiaParallaxBiasDR4 — A48FinalPy

This folder contains all data and non-standard functions needed
to calculate the estimated parallax bias Z, its formal uncertainty eZ,
and the covariance of W'*Z for arbitrary weight matrix W, based on the
two solutions (estimates):

- **A48_HX30** = the provisional estimate delivered in Nov 2023 and described
  in LL-139 (see https://www.cosmos.esa.int/web/gaia/public-dpac-documents)
- **A48_CY31** = the final estimate described in the parallax bais paper (see https://www.cosmos.esa.int/web/gaia/dr4-papers)

The fitted coefficients etc for these solutions are contained in the
CSV files knots_X.csv, xValp_X.csv, and xCov_X.csv, where X is the 
solution identifier.

The folder TestData contains parquet files with DR4 data for a sample
of about 65000 sources, and the expected values of Z, eZ, etc. The
function calcZ is tested for both the solutions above by means of the
script mainTestCalcZ.py, which produces a console output like below:


Original Matlab translated to Python by D. Hobbs
Key Matlab → Python translations:

┌──────────────────────────────┬────────────────────────────────────────────────┐
│            Matlab            │                     Python                     │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ persistent variables         │ Module-level globals (_SG, _gamma, etc.)       │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ nargin == 0 / ischar(G)      │ G is None / isinstance(G, str)                 │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ nargout control              │ Explicit nargout=1/2/3 keyword arg             │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ legendre(l, x, 'sch')        │ scipy.special.lpmv + Schmidt norm via gammaln  │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ struct.field                 │ types.SimpleNamespace with dot access          │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ readtable(f)                 │ pd.read_csv(f)                                 │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ parquetread(f)               │ pd.read_parquet(f)                             │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ A' * x / A * B               │ A.T @ x / A @ B                                │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ max(0, min(...))             │ np.maximum(0, np.minimum(...))                 │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ sum(A.*B, 1)'                │ np.sum(A*B, axis=0)                            │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ rand(n,1) / asind(...)       │ np.random.rand(n) / np.degrees(np.arcsin(...)) │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ tic/toc                      │ time.perf_counter()                            │
├──────────────────────────────┼────────────────────────────────────────────────┤
│ clear all (reset persistent) │ reset_persistent_state() in test script        │
└──────────────────────────────┴────────────────────────────────────────────────┘

Matlab's legendre(l, x, 'sch') implicitly contains (-1)^m for all m > 0 (Condon-Shortley convention), whereas scipy.special.lpmv(m, l, x) returns the polynomial without that phase and must be added manually.

Indexing: All 1-based Matlab indices converted to 0-based Python. The 1+i / 1+j / 1+k offsets in calcZ are dropped since the index arrays are already 0-based. The CovZ parquet row/col values are 1-indexed (Matlab-generated) and decremented by 1 in mainTestCalcZ.py.


-----------------------------------------------
Test of function calcZ using solution A48_HX30:
-----------------------------------------------
max absolute difference in Z = 3.65255e-06
max absolute difference in eZ = 6.00922e-10
formal uncertainty of mean(Z) is 0.00123287 mas
max absolute difference in covZp = 4.40127e-12
0 failures

timing for 10000 random sources:
Z            = 20.040824 ms
Z, eZ        = 20.413716 ms
Z, eZ, covZ  = 171.375623 ms
Z, eZ, covWZ = 19.614380 ms

-----------------------------------------------
Test of function calcZ using solution A48_CY31:
-----------------------------------------------
max absolute difference in Z = 2.8759e-06
max absolute difference in eZ = 5.60577e-10
formal uncertainty of mean(Z) is 0.000962127 mas
max absolute difference in covZp = 6.23372e-12
0 failures

timing for 10000 random sources:
Z            = 12.400898 ms
Z, eZ        = 17.983611 ms
Z, eZ, covZ  = 193.046924 ms
Z, eZ, covWZ = 18.186336 ms
>> 

(The absolute difference should be very similar to the above,
while the timings could vary depending on the hardware etc.)

## License

This project is licensed under the terms included in the [LICENSE.txt](LICENSE.txt) file.

This ESA repository contains third-party software that has not been developed by ESA. ESA hosts and redistributes the third-party material on an "as-is" basis and does not assume responsibility for its content, maintenance, accuracy or legal compliance. The user submitting software, notebooks, scripts or other materials for hosting in this ESA repository retains ownership of the submitted material.

By submitting software, notebooks, scripts or other materials for hosting in this ESA repository, the user represents and warrants that:

1. The user is the owner of the submitted material or has obtained all necessary rights, permissions and authorisations from the relevant rights holders to submit, license and make the material available through this ESA repository;
2. The submitted material does not knowingly infringe any intellectual property, proprietary or other rights of any third party;
3. All applicable copyright notices, attribution requirements and licence information have been correctly included and maintained;
4. The licence applicable to the submitted material permits its redistribution through this ESA repository and is compatible with the licences of any included third-party components and dependencies;
5. Any third-party software, code snippets, libraries or other materials incorporated into the submission are included in compliance with their respective licence terms;
6. The user shall be solely responsible for any claims arising from the submitted material, including claims relating to intellectual property rights, and shall indemnify and hold ESA harmless against any third-party claims, damages, costs or liabilities resulting from a breach of the above representations and warranties.
