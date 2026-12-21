import statistics
import time
import mlx.core as mx


def bench(fn, n=20):
    # Warm-up (compiles Metal kernels and stabilizes clocks)
    for _ in range(3):
        mx.eval(fn())
    mx.synchronize()

    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t0)

    median = statistics.median(ts)
    q1, _, q3 = statistics.quantiles(ts, n=4, method="inclusive")
    iqr = q3 - q1
    return median, iqr


def main():
    info = mx.device_info()
    print(f"MLX {mx.__version__} | {info.get('device_name')} ({info.get('architecture')})")
    print(f"Unified Memory: {info.get('memory_size', 0) / 1e9:.2f} GB\n")

    mx.reset_peak_memory()

    print("=== 1. 4-bit quantized_matmul (M=1 decode, K=2048, group_size=64) ===")
    print(f"{'Shape (M,K,N)':<18} | {'Median (ms)':>11} | {'IQR (ms)':>9} | {'Weight BW':>11}")
    print("-" * 59)

    K = 2048
    x = mx.random.normal((1, K)).astype(mx.float16)
    mx.eval(x)

    for N in [1024, 1152, 2048, 2049, 2056, 6144, 6145, 6152]:
        # Use a ~40 MB pool of distinct weights so M=1 reads from DRAM rather than
        # staying warm in L2/SLC cache, while amortizing mx.eval() sync overhead.
        w0 = mx.random.normal((N, K)).astype(mx.float16)
        wq0, s0, b0 = mx.quantize(w0, group_size=64, bits=4)
        mx.eval(wq0, s0, b0)
        del w0
        nbytes = wq0.nbytes + s0.nbytes + b0.nbytes

        pool_size = max(4, min(36, (40 * 1024 * 1024 + nbytes - 1) // nbytes))
        pool = [(wq0, s0, b0)]
        for _ in range(pool_size - 1):
            w = mx.random.normal((N, K)).astype(mx.float16)
            wq, s, b = mx.quantize(w, group_size=64, bits=4)
            mx.eval(wq, s, b)
            del w
            pool.append((wq, s, b))

        def run_batch():
            return [
                mx.quantized_matmul(
                    x, wq, s, b, transpose=True, group_size=64, bits=4
                )
                for (wq, s, b) in pool
            ]

        med_batch, iqr_batch = bench(run_batch, n=20)
        med = med_batch / pool_size
        iqr = iqr_batch / pool_size
        gbps = nbytes / med / 1e9
        print(f"{f'(1, {K}, {N})':<18} | {med*1e3:11.4f} | {iqr*1e3:9.4f} | {gbps:6.1f} GB/s")

        del pool
        mx.clear_cache()

    print("\n=== 2. Dense fp16 matmul (M=512 prefill, N=2048, varying K) ===")
    print(f"{'Shape (M,K,N)':<18} | {'Median (ms)':>11} | {'IQR (ms)':>9} | {'Compute':>12}")
    print("-" * 60)

    M, N = 512, 2048
    inner = 5
    for K in [2040, 2047, 2048, 2049, 2056]:
        a = mx.random.normal((M, K)).astype(mx.float16)
        b = mx.random.normal((K, N)).astype(mx.float16)
        mx.eval(a, b)

        def run_dense():
            return [mx.matmul(a, b) for _ in range(inner)]

        med_batch, iqr_batch = bench(run_dense, n=20)
        med = med_batch / inner
        iqr = iqr_batch / inner
        gflops = (2 * M * K * N) / med / 1e9
        print(f"{f'({M}, {K}, {N})':<18} | {med*1e3:11.3f} | {iqr*1e3:9.3f} | {gflops:7.1f} GF/s")

        del a, b
        mx.clear_cache()

    print(f"\nPeak MLX memory: {mx.get_peak_memory() / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
