# Part D1 - the five-patient PCA, by hand

Data (`pca_five.csv`): BMI = 24, 26, 28, 30, 32; SBP = 118, 126, 122, 130, 134. n = 5. `partD_pca.py` repeats every step with `edalib.pca_fit()` and `sklearn` and all three agree (up to sign).

**Steps 1-2: centre and scale (sd with n-1 = 4)**

- BMI: mean = (24+26+28+30+32)/5 = 140/5 = **28**. Deviations: -4, -2, 0, +2, +4. Sum of squares = 16+4+0+4+16 = 40. Variance = 40/4 = 10, sd = sqrt(10) = **3.162278**.
- SBP: mean = (118+126+122+130+134)/5 = 630/5 = **126**. Deviations: -8, 0, -4, +4, +8. Sum of squares = 64+0+16+16+64 = 160. Variance = 160/4 = 40, sd = sqrt(40) = **6.324555**.
- z(BMI) = deviation / 3.162278 = **-1.26491, -0.63246, 0, +0.63246, +1.26491**
- z(SBP) = deviation / 6.324555 = **-1.26491, 0, -0.63246, +0.63246, +1.26491**

**Step 3: covariance matrix of the standardised columns**

Var(zBMI) = 40/4/10 = 1 and Var(zSBP) = 1 (by construction).
Cov = sum(dev_BMI x dev_SBP)/4 / (sd_BMI x sd_SBP). Products: (-4)(-8)=32, (-2)(0)=0, (0)(-4)=0, (2)(4)=8, (4)(8)=32; sum = 72; /4 = 18; sd product = sqrt(10 x 40) = 20; so cov = 18/20 = 0.9.

**S = [[1.0, 0.9], [0.9, 1.0]]** exactly.

**Steps 4-6: eigenvalues.** Solve det(S - lambda I) = 0:
(1 - lambda)^2 - 0.9^2 = 0, so 1 - lambda = +-0.9, so **lambda1 = 1.9, lambda2 = 0.1**.

**Step 7: eigenvectors.**
- lambda1 = 1.9: (S - 1.9 I)w = 0 gives -0.9 w_a + 0.9 w_b = 0, so w_a = w_b; normalised: **w1 = (0.707107, 0.707107)** (= 1/sqrt 2).
- lambda2 = 0.1: 0.9 w_a + 0.9 w_b = 0, so w_b = -w_a; **w2 = (-0.707107, 0.707107)**. (Either sign of each is the same axis.)

**Step 8: perpendicular?** w1 . w2 = (0.707107)(-0.707107) + (0.707107)(0.707107) = -0.5 + 0.5 = **0**. It had to be: S is symmetric, and the eigenvectors of a symmetric matrix belonging to different eigenvalues are always orthogonal (if S w1 = l1 w1 and S w2 = l2 w2, then l1 (w1.w2) = (S w1).w2 = w1.(S w2) = l2 (w1.w2), so (l1-l2)(w1.w2) = 0 and l1 != l2 forces w1.w2 = 0).

**Step 9: scores = Z w.**
PC1 = (zBMI + zSBP)/sqrt2: patient 1: (-1.26491-1.26491)/1.41421 = **-1.78885**; 2: (-0.63246+0)/1.41421 = **-0.44721**; 3: (0-0.63246)/1.41421 = **-0.44721**; 4: 1.26491/1.41421 = **+0.89443**; 5: 2.52982/1.41421 = **+1.78885**.
PC2 = (-zBMI + zSBP)/sqrt2: 1: 0; 2: (+0.63246+0)/1.41421 = **+0.44721**; 3: (0-0.63246)/1.41421 = **-0.44721**; 4: 0; 5: 0. So **0, +0.44721, -0.44721, 0, 0**.

**Step 10: explained variance ratio** = lambda / sum(lambda) = 1.9/2 = **0.95** and 0.1/2 = **0.05**.

**Check:** var(PC1 scores, ddof=1) = (3.2+0.2+0.2+0.8+3.2)/4 = 7.6/4 = **1.9**; var(PC2) = (0.2+0.2)/4 = **0.1**. The eigenvalues again: an eigenvalue *is* the variance of the data along its eigenvector.

## The two required sentences

1. **lambda1 + lambda2 = 2 = the number of columns** because after standardising every column has variance 1, so the total variance is the trace of S (= p = 2); rotating the axes (an orthogonal change of basis) does not change the trace, and the eigenvalues are the variances on the new axes, so they must still add up to p. This is also why, on standardised data, "PC1 explains lambda1/p of the variance" and why an eigenvalue above 1 means a component carries more than one original column's worth of information.
2. **S came out as the correlation matrix** because the covariance of two standardised (mean 0, sd 1) columns *is* their correlation: cov(zx, zy) = cov(x,y)/(sd_x sd_y) = r. Covariance and correlation matrices are the same matrix exactly when every column already has sd 1 (i.e. after step 2). Had I skipped step 2, S would be [[10, 18], [18, 40]] (variances 10 and 40, covariance 72/4 = 18), with eigenvalues 25 +- sqrt(225 + 324) = 25 +- 23.43, i.e. 48.43 and 1.57; PC1 would be (0.42, 0.91) - mostly SBP, just because SBP is written in bigger numbers - and would explain 96.9% rather than 95%. Same lesson as D2 in miniature: unscaled PCA answers a question about the units.
