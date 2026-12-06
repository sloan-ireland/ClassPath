Course data: json

Search nodes explored (runtime ms). * = stopped at the node limit (2,000,000), so the result is best-found, not guaranteed best.

| Scenario | Full CSP | No MRV | No forward checking | No same-time merging | Plain backtracking |
| --- | --- | --- | --- | --- | --- |
| Typical sophomore | 121 (2.0) | 123 (1.9) | 121 (2.0) | 150 (2.1) | 153 (2.2) |
| First-year, many sections | 59,440 (450.2) | 75,407 (557.0) | 59,440 (613.6) | 1,196,626 (9,536.1) | 1,457,087 (10,737.6) |
| Same, no Mon/Fri, 11am-5pm | 59,440 (441.7) | 75,407 (476.4) | 59,440 (563.7) | 1,196,626 (8,355.5) | 1,457,087 (10,861.4) |
| Lecture + recitation | 47 (0.5) | 48 (0.5) | 47 (0.5) | 87 (0.8) | 95 (0.8) |
| Tight credit range | 263 (1.0) | 307 (1.2) | 263 (1.3) | 310 (1.2) | 350 (1.5) |
| Spring 2027 sophomore | 138 (0.9) | 138 (0.9) | 138 (1.0) | 368 (1.8) | 369 (2.2) |
| Missing prereq (should fail) | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) |
| Two blocked courses (should fail) | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) |

| Variant | Total nodes | vs full | Total runtime (ms) | Correct outcomes | Valid schedules | Avg best penalty | Hit node limit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full CSP | 119,449 | 1.0x | 896.3 | 8/8 | 18/18 | 23.57 | 0 |
| No MRV | 151,430 | 1.3x | 1,037.9 | 8/8 | 18/18 | 23.57 | 0 |
| No forward checking | 119,449 | 1.0x | 1,182.1 | 8/8 | 18/18 | 23.57 | 0 |
| No same-time merging | 2,394,167 | 20.0x | 17,897.5 | 8/8 | 18/18 | 23.57 | 0 |
| Plain backtracking | 2,915,141 | 24.4x | 21,605.7 | 8/8 | 18/18 | 23.57 | 0 |
