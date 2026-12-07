Course data: json; 200 random requests, seed 0

| Solver | Hand-written scenarios wrong | Random requests wrong | Caught? |
| --- | --- | --- | --- |
| Real solver (no bug) | 0/9 | 0/200 | - |
| Back-to-back counts as a clash | 0/9 | 0/200 | **no** |
| Clash check ignores the day | 2/9 | 9/200 | yes |
| No clash check | 6/9 | 32/200 | yes |
| Prereqs ignored | 2/9 | 42/200 | yes |
| 'any' prereqs read as 'all' | 3/9 | 10/200 | yes |
| Ranks worst schedules first | 0/9 | 42/200 | yes |
| Only tries one section per course | 3/9 | 32/200 | yes |
