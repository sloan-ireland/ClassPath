Course data: supabase

| Scenario | Planner | Expected | Got | Valid | Best penalty | Runtime (ms) | Nodes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Typical sophomore | CSP | schedule | schedule | 3/3 | 35.33 | 0.7 | 121 |
| First-year, many sections | CSP | schedule | schedule | 3/3 | 17.67 | 182.0 | 51838 |
| Same, no Mon/Fri, 11am-5pm | CSP | schedule | schedule | 3/3 | 21.67 | 190.8 | 51838 |
| Lecture + recitation | CSP | schedule | schedule | 3/3 | 9.42 | 0.2 | 29 |
| Tight credit range | CSP | schedule | schedule | 3/3 | 25.5 | 0.5 | 263 |
| Spring 2027 sophomore | CSP | schedule | schedule | 3/3 | 31.83 | 0.7 | 148 |
| Missing prereq (should fail) | CSP | none | none | 0/0 | - | 0.0 | 0 |
| Two blocked courses (should fail) | CSP | none | none | 0/0 | - | 0.0 | 0 |

| Planner | Correct outcomes | Valid schedules | Avg best penalty | Avg runtime (ms) |
| --- | --- | --- | --- | --- |
| CSP | 8/8 | 18/18 | 23.57 | 46.9 |
