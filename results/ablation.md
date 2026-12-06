Course data: json

Search nodes explored (runtime ms). * = stopped at the node limit (2,000,000), so the result is best-found, not guaranteed best.

| Scenario | Full CSP | No MRV | No forward checking | No same-time merging | Plain backtracking |
| --- | --- | --- | --- | --- | --- |
| Typical sophomore | 121 (1.1) | 123 (0.9) | 121 (1.0) | 150 (1.0) | 153 (1.1) |
| First-year, many sections | 59,440 (395.9) | 75,407 (441.3) | 59,440 (489.7) | 1,196,626 (7,833.3) | 1,457,087 (9,762.7) |
| Same, no Mon/Fri, 11am-5pm | 59,440 (413.4) | 75,407 (492.3) | 59,440 (526.5) | 1,196,626 (7,932.6) | 1,457,087 (10,513.9) |
| Lecture + recitation | 47 (0.7) | 48 (0.7) | 47 (0.7) | 87 (1.0) | 95 (0.7) |
| Tight credit range | 263 (1.1) | 307 (1.2) | 263 (1.2) | 310 (1.1) | 350 (2.8) |
| Spring 2027 sophomore | 138 (1.0) | 138 (0.9) | 138 (0.9) | 368 (1.8) | 369 (3.6) |
| Missing prereq (should fail) | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) |
| Two blocked courses (should fail) | 0 (0.1) | 0 (0.0) | 0 (0.0) | 0 (0.2) | 0 (0.1) |
| Every section clashes (should fail) | 1 (7.7) | 1 (9.0) | 2 (6.4) | 1 (6.8) | 13 (6.7) |

| Variant | Total nodes | vs full | Total runtime (ms) | Correct outcomes | Valid schedules | Avg best penalty | Hit node limit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Full CSP | 119,450 | 1.0x | 821.0 | 9/9 | 18/18 | 23.57 | 0 |
| No MRV | 151,431 | 1.3x | 946.3 | 9/9 | 18/18 | 23.57 | 0 |
| No forward checking | 119,451 | 1.0x | 1,026.4 | 9/9 | 18/18 | 23.57 | 0 |
| No same-time merging | 2,394,168 | 20.0x | 15,777.8 | 9/9 | 18/18 | 23.57 | 0 |
| Plain backtracking | 2,915,154 | 24.4x | 20,291.6 | 9/9 | 18/18 | 23.57 | 0 |
