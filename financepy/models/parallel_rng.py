##############################################################################
# Copyright (C) 2018-2026 Dominic O'Kane
##############################################################################

"""Reproducible pseudo-random numbers for Monte Carlo models that run on the
worker threads of Numba (parallel=True and prange).

Numba keeps one Mersenne Twister (MT19937) per thread, and a seed set with
np.random.seed reaches only the thread that calls it. A parallel model that
seeds once and then draws inside prange therefore gets draws that depend on
how Numba splits the work between threads, and its value can change from call
to call with the same seed.

The functions here split the paths into blocks of PARALLEL_BLOCK_SIZE paths.
Each block seeds the generator of the thread that runs it with its own block
seed, derived from the user seed and the block number, and then draws its
paths. The draws of a path depend only on the seed and on the path number, so
they are the same for any number of threads and from call to call.

Unique block seeds and independent streams
------------------------------------------
The block seeds of one call are all different: block_seed is a bijection of
the block number for a given seed, so no two blocks of a call start the
generator in the same state or repeat each other's draws. This is not a proof
that the streams of the blocks are statistically independent. MT19937 has one
sequence of period 2**19937 - 1, and seeding only chooses a starting point in
it. Numba, like the legacy np.random.seed, accepts a 32-bit seed, so there are
2**32 possible starting points, and nothing guarantees that the draws of two
starting points are uncorrelated. No such correlation is known for MT19937
seeded this way, and none is seen between the blocks in
tests/unit/test_parallel_rng.py.

For independent streams NumPy recommends SeedSequence.spawn with a
generator designed for parallel streams, such as PCG64 or Philox. Seeding
Numba's MT19937 with 32 bits of each spawned SeedSequence would not help: it
still gives only 2**32 possible starting points, and unlike block_seed the
spawned 32-bit seeds can collide within a call, with a chance of about
B**2 / 2**33 for B blocks, which is 7% for the 24,415 blocks of 10**8 paths.
Numba can draw from a np.random.Generator made in Python and passed to a
compiled function, so such streams are possible, but the models would then
take Generators instead of a seed, and their values for a seed would change.

Two different user seeds can share a block seed for different block numbers,
since there are only 2**32 block seeds. For runs of B1 and B2 blocks the
chance that they share one is about B1 * B2 / 2**32. The shared block is at
another position in each run, so the two values are still almost independent.

Changing PARALLEL_BLOCK_SIZE changes the draws of every seed.
"""

import numpy as np
from numba import njit, prange

# Paths per block. A block costs one seeding of MT19937 in addition to its
# draws, and the blocks are the units of work of the threads, so a block should
# be large enough that the seeding is a small part of its cost and small enough
# that there are several blocks for each thread. Seeding takes about 1 us, 0.5%
# of the time to draw 4,096 normals, and 10**5 paths give 25 blocks, two for
# each of 12 threads.
PARALLEL_BLOCK_SIZE = 4096

MASK_32 = np.uint64(0xFFFFFFFF)

########################################################################################


@njit(cache=True)
def block_seed(seed: int, block_idx: int) -> int:
    """Return the 32-bit seed of block block_idx of a run with seed seed.

    The seed and the block number are combined as seed * 0x9E3779B1 ^
    block_idx, modulo 2**32, and mixed with the finalizer of MurmurHash3
    (fmix32). Every step is a bijection of uint32, so for a given seed the
    blocks 0 to 2**32 - 1 all get different block seeds. Multiplying the seed
    by the odd constant spreads nearby user seeds over the 32-bit range before
    the block number is mixed in.

    Numba does arithmetic on uint32 in 64 bits, so every product is reduced
    modulo 2**32 with MASK_32."""

    x = (np.uint64(seed) * np.uint64(0x9E3779B1)) & MASK_32
    x ^= np.uint64(block_idx) & MASK_32
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & MASK_32
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & MASK_32
    x ^= x >> np.uint64(16)
    return int(x)


########################################################################################


@njit(cache=True, parallel=True)
def _gaussian_blocks(num_paths: int, num_dims: int, seed: int, block_size: int) -> np.ndarray:
    """Draw num_paths x num_dims standard normal variates in blocks of
    block_size paths. Block b holds the draws of
    np.random.RandomState(block_seed(seed, b)).standard_normal, path by path."""

    g = np.empty(num_paths * num_dims, dtype=np.float64)
    num_blocks = (num_paths + block_size - 1) // block_size

    for b in prange(num_blocks):
        np.random.seed(block_seed(seed, b))
        start = b * block_size * num_dims
        end = min((b + 1) * block_size, num_paths) * num_dims
        g[start:end] = np.random.standard_normal(end - start)

    return g.reshape((num_paths, num_dims))


########################################################################################


@njit(cache=True)
def get_gaussian_parallel(num_paths: int, num_dims: int, seed: int) -> np.ndarray:
    """Return a (num_paths, num_dims) array of standard normal variates that
    is the same for any number of Numba threads and on every call with the
    same seed.

    The paths are drawn in blocks of PARALLEL_BLOCK_SIZE paths on the worker
    threads of Numba. Each block seeds the generator of its thread with
    block_seed(seed, block), so the draws of path i depend only on seed and on
    i. The draws of a path are consecutive, so a model can use the num_dims
    columns for the time steps or the factors of a path.

    This sets the random state of the worker threads of Numba, so compiled
    functions of your own that draw from np.random on those threads get new
    random numbers after a call. Use a np.random.Generator for those.

    It can be called from compiled code, including from a function with
    parallel=True."""

    return _gaussian_blocks(num_paths, num_dims, seed, PARALLEL_BLOCK_SIZE)


########################################################################################
