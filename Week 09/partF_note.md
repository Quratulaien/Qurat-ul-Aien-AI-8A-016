# Part F (bonus, option 5) - bootstrap the sign flip

2,000 resamples of the 1,400 patient-years (whole rows, with replacement, `default_rng(9)`); the same OLS (my QR) on each. `partF_bootstrap.py`, `partF_run.txt`, `partF_bootstrap.csv` (all 2,000 coefficients), `partF_bootstrap.png`.

| model | full-sample beta(visits) | bootstrap mean | bootstrap sd | 95 % percentile interval |
|---|---|---|---|---|
| simple: cost ~ visits | +1,711.87 | +1,712.03 | 45.72 | **[+1,625.42, +1,799.91]** |
| multiple: + severity | -572.65 | -573.25 | 55.36 | **[-680.29, -467.17]** |

The intervals do not overlap: the gap between the lower end of the first and the upper end of the second is **PKR 2,093 per visit**. In every one of the 2,000 resamples the simple coefficient is positive and the multiple one negative (both 2,000/2,000), and the difference between the two never falls below +2,070. The severity coefficient in the multiple model is stable too: +2,837.86, interval [+2,720.83, +2,953.55].

**What this establishes.** The flip is not a sampling accident of this particular set of 1,400 rows: if the clinic's population is like this sample, a different sample would give a positive simple slope and a negative adjusted slope, and the size of the gap is many standard errors (the two sds are 46 and 55 PKR). The pooled-versus-within difference is a feature of the data.

**What it does not establish.**
1. It says nothing about *why*. The bootstrap measures how much the numbers would wobble across samples; the reason is the structure of the data (severity drives both visits and cost, r = +0.855), which is what Task C3's bands showed.
2. It does not say the negative sign is causal, nor that the adjusted model is the right one. With a different set of columns the adjusted sign could change again; the interval is conditional on this specification being the correct one.
3. It resamples *rows*, so it assumes the 1,400 rows are independent draws from one population; repeat visits by the same patient, clinics that differ, or selection into the file would all make the true uncertainty wider than 46-55 PKR, and the bootstrap cannot see that.
4. It is not a p-value and I do not use it as one: the generator behind the data is not mine to know, so these intervals describe this sample's stability, not a claim about a known mechanism.
