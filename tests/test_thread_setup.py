"""A cache hit can start workers before another signature needs compilation."""

import os

import numba


def test_validation_imports_leave_numba_pool_unchanged():
    pool_size = numba.config.NUMBA_NUM_THREADS
    assert int(os.environ.get("NUMBA_NUM_THREADS", pool_size)) == pool_size
    numba.get_num_threads()
    numba.config.reload_config()
    assert numba.config.NUMBA_NUM_THREADS == pool_size
