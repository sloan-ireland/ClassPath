Course data: supabase

| Scenario | Planner | Expected | Got | Valid | Best penalty | Runtime (ms) | Nodes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Typical sophomore | CSP | schedule | schedule | 3/3 | 35.33 | 1.9 | 121 |
| Typical sophomore | LLM only (qwen3:4b) | schedule | none ✗ | 0/0 | - | 142887.2 | - |
| First-year, many sections | CSP | schedule | schedule | 3/3 | 17.67 | 234.9 | 51838 |
| First-year, many sections | LLM only (qwen3:4b) | schedule | none ✗ | 0/0 | - | 209115.1 | - |
| Same, no Mon/Fri, 11am-5pm | CSP | schedule | schedule | 3/3 | 21.67 | 227.9 | 51838 |
| Same, no Mon/Fri, 11am-5pm | LLM only (qwen3:4b) | schedule | none ✗ | 0/0 | - | 208920.5 | - |
| Lecture + recitation | CSP | schedule | schedule | 3/3 | 9.42 | 0.4 | 29 |
| Lecture + recitation | LLM only (qwen3:4b) | schedule | none ✗ | 0/0 | - | 178644.1 | - |
| Tight credit range | CSP | schedule | schedule | 3/3 | 25.5 | 3.2 | 263 |
| Tight credit range | LLM only (qwen3:4b) | schedule | none ✗ | 0/0 | - | 188532.3 | - |
| Spring 2027 sophomore | CSP | schedule | schedule | 3/3 | 31.83 | 1.6 | 148 |
| Spring 2027 sophomore | LLM only (qwen3:4b) | schedule | none ✗ | 0/0 | - | 188059.4 | - |
| Missing prereq (should fail) | CSP | none | none | 0/0 | - | 0.8 | 0 |
| Missing prereq (should fail) | LLM only (qwen3:4b) | none | none | 0/0 | - | 22069.3 | - |
| Two blocked courses (should fail) | CSP | none | none | 0/0 | - | 0.1 | 0 |
| Two blocked courses (should fail) | LLM only (qwen3:4b) | none | none | 0/0 | - | 40866.9 | - |

| Planner | Correct outcomes | Valid schedules | Avg best penalty | Avg runtime (ms) |
| --- | --- | --- | --- | --- |
| CSP | 8/8 | 18/18 | 23.57 | 58.9 |
| LLM only (qwen3:4b) | 2/8 | 0/0 | - | 147386.9 |

Unreadable LLM output (counted as no schedule):
- Typical sophomore: ValueError: no readable {"schedules": ...} object in the answer
- Same, no Mon/Fri, 11am-5pm: ValueError: no readable {"schedules": ...} object in the answer
- Lecture + recitation: ValueError: no readable {"schedules": ...} object in the answer
- Tight credit range: ValueError: no readable {"schedules": ...} object in the answer
- Spring 2027 sophomore: ValueError: no readable {"schedules": ...} object in the answer
