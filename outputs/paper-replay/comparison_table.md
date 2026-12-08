| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | A | Sweep 1 (V1) | -0.333333 | -0.333333 | +0.00e+00 | Exact match (within float precision) |
| Model-based | B | Sweep 1 (V1) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | C | Sweep 1 (V1) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | D | Sweep 1 (V1) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | E | Sweep 1 (V1) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | A | Sweep 2 (V2) | -0.333333 | -0.333333 | +0.00e+00 | Exact match (within float precision) |
| Model-based | B | Sweep 2 (V2) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | C | Sweep 2 (V2) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | D | Sweep 2 (V2) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Model-based | E | Sweep 2 (V2) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | A | Pass 1 (Final) | -0.333333 | -0.333333 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | B | Pass 1 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | C | Pass 1 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | D | Pass 1 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Monte Carlo | E | Pass 1 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | A | After Pass 1 | -0.080000 | -0.080000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | B | After Pass 1 | -0.010000 | -0.010000 | -8.67e-18 | Exact match (within float precision) |
| TD(0) | C | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | D | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | E | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | A | After Pass 2 (Final) | -0.140030 | -0.140030 | -2.78e-17 | Exact match (within float precision) |
| TD(0) | B | After Pass 2 (Final) | -0.018100 | -0.018100 | -3.47e-18 | Exact match (within float precision) |
| TD(0) | C | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | D | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| TD(0) | E | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (A, stick) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (A, hit) | After Pass 1 | -0.080000 | -0.080000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (B, stick) | After Pass 1 | -0.010000 | -0.010000 | -8.67e-18 | Exact match (within float precision) |
| Q-learning | (B, hit) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (C, stick) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (C, hit) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (D, stick) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (D, hit) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (E, stick) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (E, hit) | After Pass 1 | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (A, stick) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (A, hit) | After Pass 2 (Final) | -0.139220 | -0.139220 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (B, stick) | After Pass 2 (Final) | -0.018100 | -0.018100 | -3.47e-18 | Exact match (within float precision) |
| Q-learning | (B, hit) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (C, stick) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (C, hit) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (D, stick) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (D, hit) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (E, stick) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
| Q-learning | (E, hit) | After Pass 2 (Final) | 0.000000 | 0.000000 | +0.00e+00 | Exact match (within float precision) |
