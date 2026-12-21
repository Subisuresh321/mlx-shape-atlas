import statistics
import time
import mlx.core as mx


def bench(fn, n=20):
    for _ in range(3):
        mx.eval(fn())
    mx.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    q1, _, q3 = statistics.quantiles(ts, n=4, method="inclusive")
    return med, q3 - q1


def make_qpool(N, K, bits, gs, target_mb=40):
    w0 = mx.random.normal((N, K)).astype(mx.float16)
    wq0, s0, b0 = mx.quantize(w0, group_size=gs, bits=bits)
    mx.eval(wq0, s0, b0)
    del w0
    nbytes = wq0.nbytes + s0.nbytes + b0.nbytes
    pool_size = max(4, min(24, (target_mb * 1024 * 1024 + nbytes - 1) // nbytes))
    pool = [(wq0, s0, b0)]
    for _ in range(pool_size - 1):
        w = mx.random.normal((N, K)).astype(mx.float16)
        wq, s, b = mx.quantize(w, group_size=gs, bits=bits)
        mx.eval(wq, s, b)
        del w
        pool.append((wq, s, b))
    return pool, nbytes


def main():
    K, N = 2048, 6144
    mx.reset_peak_memory()

    print("=== 1. Bits x Group Size Sweep (M=1, K=2048, N=6144) ===")
    print(f"{'Bits':>4} | {'Group':>5} | {'Size (MB)':>9} | {'Med (ms)':>9} | {'IQR (ms)':>8} | {'Weight BW':>11}")
    print("-" * 62)

    x1 = mx.random.normal((1, K)).astype(mx.float16)
    mx.eval(x1)

    for bits in [2, 3, 4, 6, 8]:
        for gs in [32, 64, 128]:
            try:
                pool, nbytes = make_qpool(N, K, bits, gs, target_mb=40)
            except Exception as e:
                print(f"{bits:4d} | {gs:5d} | UNSUPPORTED ({e})")
                continue

            def run():
                return [
                    mx.quantized_matmul(
                        x1, wq, s, b, transpose=True, group_size=gs, bits=bits
                    )
                    for (wq, s, b) in pool
                ]

            med_b, iqr_b = bench(run, n=20)
            med = med_b / len(pool)
            iqr = iqr_b / len(pool)
            gbps = nbytes / med / 1e9
            print(f"{bits:4d} | {gs:5d} | {nbytes/1e6:9.2f} | {med*1e3:9.4f} | {iqr*1e3:8.4f} | {gbps:6.1f} GB/s")
            del pool
            mx.clear_cache()

    print("\n=== 2. Batch-Size M Kernel Switchover (4-bit, gs=64, K=2048, N=6144) ===")
    print(f"{'M':>4} | {'Med (ms)':>9} | {'IQR (ms)':>8} | {'ms/tok':>8} | {'Eff BW':>10} | {'Compute':>10}")
    print("-" * 66)

    pool, nbytes = make_qpool(N, K, bits=4, gs=64, target_mb=40)
    for M in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 32, 48, 64, 128, 256, 512]:
        x = mx.random.normal((M, K)).astype(mx.float16)
        mx.eval(x)
        sub_pool = pool if M <= 32 else pool[:2]

        def run_m():
            return [
                mx.quantized_matmul(
                    x, wq, s, b, transpose=True, group_size=64, bits=4
                )
                for (wq, s, b) in sub_pool
            ]

        med_b, iqr_b = bench(run_m, n=20)
        med = med_b / len(sub_pool)
        iqr = iqr_b / len(sub_pool)
        gbps = nbytes / med / 1e9
        gflops = (2 * M * K * N) / med / 1e9
        print(f"{M:4d} | {med*1e3:9.4f} | {iqr*1e3:8.4f} | {med*1e3/M:8.4f} | {gbps:5.1f} GB/s | {gflops:6.1f} GF/s")
        del x

    del pool
    mx.clear_cache()
    print(f"\nPeak MLX memory: {mx.get_peak_memory() / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
