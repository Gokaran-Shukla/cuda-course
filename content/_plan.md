## Study plan and how the course is weighted

The course runs to about **357 hours** and is deliberately **unequal**. A CUDA program is easy to write and hard to make fast, and what makes it fast is understanding the machine: how threads are grouped into warps and scheduled on SMs, and how data moves between global memory, caches, shared memory and registers. So the heaviest weight goes to Part II (the execution and memory model) and Part III (the parallel algorithms built on it), which together make up more than 40% of the course. Every module asks the same two questions: **where does the data live, and how many bytes have to move?**

| Part | Modules | Level | Hours | Share |
|---|---|---|---|---|
| I · Foundations | 01–05 | Beginner | 52 h | 15% |
| II · The GPU Execution and Memory Model ★ | 06–11 | Core | 70 h | 20% |
| III · Parallel Algorithms and Patterns ★ | 12–17 | Core | 82 h | 23% |
| IV · Performance Engineering and Concurrency | 18–20 | Advanced | 29 h | 8% |
| V · Libraries, Advanced Features and Numerics | 21–23 | Advanced | 32 h | 9% |
| VI · Applications and Practice | 24–28 | Expert | 53 h | 15% |
| VII · More from the Books | 29–32 | Advanced | 37 h | 10% |

**Choose a pace**

| Pace | Daily time | Finishes in | Suggested rhythm |
|---|---|---|---|
| Steady | 1 h/day | about 11–12 months | one section a day, the module project at the weekend |
| Focused | 2 h/day | about 6 months | one module a week |
| Intensive | 5 h/day | about 10 weeks | one module every 2–3 days, project included |

**The method that works**

1. **Predict, then run.** Before pressing ▶ Run, write down what you expect: the output, the error, or roughly how fast it will be. Wrong predictions are where learning happens, and performance predictions are wrong more often than anything else.
2. **Do the arithmetic.** For every kernel, count the bytes it must move and the operations it must do, and compare its measured time with the bandwidth and FLOP/s limits (Modules 7 and 18). That single habit separates GPU programmers who guess from those who know.
3. **Break things on purpose.** Remove a `__syncthreads()`, launch 2048 threads per block, read past the end of an array, make a warp diverge. See what happens on the real GPU, and what the error checks report.
4. **Use the widgets** (thread mapping, coalescing, bank conflicts, occupancy, the roofline, IEEE-754 floats, the reduction tree) until you can predict what they'll show.
5. **Solve every auto-graded exercise** (one per concept). Press ▶ Run tests until all pass, then read the line-by-line walkthrough even if you passed: each starter contains a classic bug, and the explanation says why it's a bug.
6. **Quizzes are not optional.** Retry until you are correct *and* can explain why each wrong option is wrong.
7. **Build each module project yourself first.** Open the solution only to compare, then run it, change one thing, and measure again. The outputs in the solutions are real measurements from the Tesla T4 that runs the playground; yours will differ a little from run to run.
8. **Work locally too.** Install the CUDA toolkit on a machine with an NVIDIA GPU so you can use the libraries that can't run in the browser (cuBLAS, cuFFT and others), Nsight Systems, Nsight Compute and compute-sanitizer.
9. **Spaced repetition.** Once a week, do 20 questions in the [Practice Arena](arena.html), drawn from your review deck.

**Prerequisites:** C or C++ at the level of functions, pointers, arrays and structs (the companion [C course](https://gokaran-shukla.github.io/c-course/) covers it), and enough mathematics to follow matrix multiplication. Module 5 teaches the modern C++ that CUDA code uses (templates, lambdas, RAII). Module 25 assumes basic Python (see the [Python course](https://gokaran-shukla.github.io/python-course/)). Parts III–VI assume Parts I and II.
