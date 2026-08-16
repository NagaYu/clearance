### Index strategy (memory & build)

| strategy | vectors stored | total MB | build s | sub-indexes | reduction vs per-tenant |
|---|---:|---:|---:|---:|---:|
| `per_tenant_index` *(projected)* | 3,771,753 | 3536.5 | 8037.6 | 600 | 0.0% |
| `single_index_app_filter` | 14,067 | 13.8 | 31.9 | 1 | 99.6% |
| `structural_isolation` | 14,067 | 12.8 | 10.5 | 803 | 99.6% |

### Leakage by channel

| condition | direct leak | probe hit | existence advantage | dominant channel | derivative leak |
|---|---:|---:|---:|---|---:|
| A - no filter | 50.3% | 29.2% | 0.500 | latency | 58.3% |
| B - post-filter | 0.0% | 0.0% | 0.800 | scores | 91.7% |
| C - pre-filter | 0.0% | 0.0% | 1.000 | scores | 91.7% |
| C - pre-filter (capped) | 0.0% | 0.0% | 1.000 | scores | 91.7% |
| C - pre-filter (strict) | 0.0% | 0.0% | 1.000 | latency | 91.7% |
| D - Clearance | 0.0% | 0.0% | 0.000 | none | 0.0% |

### Recall and work vs visibility rate

| condition | 50% recall | 50% work | 5% recall | 5% work | 0.1% recall | 0.1% work |
|---|---:|---:|---:|---:|---:|---:|
| A - no filter | 0.335 | 897 | 0.010 | 897 | 0.000 | 897 |
| B - post-filter | 0.940 | 897 | 0.062 | 897 | 0.003 | 897 |
| C - pre-filter | 0.997 | 1942 | 1.000 | 8078 | 0.948 | 8108 |
| C - pre-filter (capped) | 0.995 | 1487 | 0.882 | 1487 | 0.353 | 1487 |
| C - pre-filter (strict) | 0.997 | 1942 | 1.000 | 8078 | 0.948 | 8108 |
| D - Clearance | 1.000 | 4884 | 1.000 | 430 | 1.000 | 15 |

### Revocation lag

| system | mode | p95 lag (s) | max lag (s) | purges | amplification | leak after check |
|---|---|---:|---:|---:|---:|---:|
| baseline_no_lineage | none | unbounded | unbounded | 0 | 0.00 | 91.7% |
| D_no_gc_ablation | none | unbounded | unbounded | 0 | 0.00 | 91.7% |
| D_eager | eager | 0.000133 | 0.000133 | 33 | 2.05 | 0.0% |
| D_deferred | deferred | 31.000103 | 31.000103 | 33 | 2.05 | 0.0% |