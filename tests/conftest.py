import os

import numba

# Pytest can import Numba while resolving the warning class in pytest.ini.
# Mask workers instead of resizing an already initialized thread pool.
if "NUMBA_NUM_THREADS" not in os.environ:
    numba.set_num_threads(min(2, numba.get_num_threads()))
