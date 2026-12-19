# Part E - the honest number (note; numbers from `partE_run.txt`)

Model: IRLS on the raw columns, fitted on the 1,680 training rows (8 iterations, train log-loss 0.28036271). Every number below is on the **720 test rows**: 55 diagnosed, 665 clear.

## E1 - metrics and the baseline
Test prevalence **0.076389**. A "model" that says *clear* to everybody has accuracy **0.923611**. At the default threshold 0.50 the confusion matrix (textbook orientation, actual-positive on top; `sklearn.metrics.confusion_matrix` is the opposite) is **TP 1, FN 54, FP 5, TN 660**:

| accuracy | precision | recall | F1 | specificity |
|---|---|---|---|---|
| 0.918056 | 0.166667 | 0.018182 | 0.032787 | 0.992481 |

The model's accuracy is **0.0056 below** the do-nothing baseline, and it finds one of 55 diagnosed patients.
**For the Ministry:** the memo's "91.8 % accurate" described a model that, at its default setting, flags almost nobody (6 of 720 patients) and therefore misses 54 of the 55 people the screening exists to find; its accuracy is almost entirely the 660 clear patients it correctly left alone. A system that does nothing and tells every patient "clear" scores 92.4 % and is wrong about every patient who matters, so accuracy cannot be the headline when 7.6 % are positive.
Class balance sits beside every metric above for this reason. (Precision 0.17 is also on a count of 6 flagged patients: one hit.)

## E2 - ROC and AUC
**By hand, ten test patients** (five diagnosed, five clear), 25 positive-negative pairs. Each diagnosed patient is compared with each clear one:
Q01578 (0.5577) beats 4 of the 5 clear ones (it is below only Q00005 at 0.6006); Q00204 (0.2122) beats 4; Q00841 (0.1235) beats 4 (below only Q00005); Q00678 (0.0748) beats 3 (above 0.0613, 0.0329, 0.0043); Q00641 (0.0160) beats 1 (only 0.0043). The code counts **16 of 25** concordant pairs: **AUC = 16/25 = 0.64**.
*(Tally: 4 + 4 + 4 + 3 + 1 = 16.)*

**On all 720:** the sweep over every distinct predicted probability plus one threshold above the maximum has **721** points. AUC three ways, to eight decimals: trapezoid over the ROC points **0.73834586**; concordant-pair count (ties = 1/2) **0.73834586**; `roc_auc_score` (comparison only) **0.73834586**.
**Why the trapezoid and the pair-count are the same number.** Moving the threshold down past one positive patient lifts the ROC curve one step of height 1/P; moving it past one negative patient moves it right by 1/N. The area under the staircase is the sum, over positives, of 1/P times the share of negatives (1/N each) that lie to the right of its vertical step, i.e. the negatives it has already outranked: that is (concordant pairs)/(P N). Ties make a diagonal segment whose trapezoid is exactly the half-credit for ties.
Plots: `partE_roc.png` (chance diagonal drawn), `partE_pr.png` (baseline at the prevalence 0.0764, not 0.5; average precision 0.182), `partE_calibration.png`.
**What calibration says that ROC cannot:** ROC only uses the *order* of the predictions; the calibration plot checks that "p = 0.17" means about 17 in 100. The highest bin (mean predicted 0.319) observes 0.194, so the model over-states risk for its most confident patients, which a perfectly good AUC would never reveal.

## E3 - a threshold chosen from costs

| t | TP | FN | FP | TN | precision | recall | F1 | accuracy | cost (PKR) |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 50 | 5 | 392 | 273 | 0.1131 | 0.9091 | 0.2012 | 0.4486 | 2,468,000 |
| 0.10 | 37 | 18 | 195 | 470 | 0.1595 | 0.6727 | **0.2578** | 0.7042 | 4,020,000 |
| 0.15 | 22 | 33 | 115 | 550 | 0.1606 | 0.4000 | 0.2292 | 0.7944 | 6,400,000 |
| 0.20 | 14 | 41 | 65 | 600 | 0.1772 | 0.2545 | 0.2090 | 0.8528 | 7,640,000 |
| 0.30 | 8 | 47 | 22 | 643 | 0.2667 | 0.1455 | 0.1882 | 0.9042 | 8,548,000 |
| 0.50 | 1 | 54 | 5 | 660 | 0.1667 | 0.0182 | 0.0328 | 0.9181 | 9,740,000 |
| 0.70 | 0 | 55 | 0 | 665 | 0 | 0 | 0 | 0.9236 | 9,900,000 |
| 0.90 | 0 | 55 | 0 | 665 | 0 | 0 | 0 | 0.9236 | 9,900,000 |

Best F1 is at t = 0.10 (0.257840). **Accuracy is highest (0.9236) at t >= 0.70, where the model flags nobody:** the best "accuracy" in the whole sweep belongs to the model that does nothing.
**Costs:** a false positive PKR 4,000 (confirmatory test), a false negative PKR 180,000. With these prices a patient should be referred once the probability of disease exceeds 4,000 / (4,000 + 180,000) = **0.0217**, if the probabilities are calibrated.
**Choice: t = 0.02.** It is the threshold that minimises total cost over the **training** rows (t is learned from train only; a 0.01-step sweep, PKR 3,379 per patient), and it agrees with the break-even 0.0217. On the test rows it costs **PKR 2,500,000** (PKR 3,472 per patient) against PKR 9,740,000 at the default 0.50 and 9,900,000 for treating nobody. Marked on `partE_threshold.png`.
**Two things to say plainly.** (1) At t = 0.02 almost everybody is referred, and "refer all 720" costs PKR 2,660,000: the model saves only about PKR 160,000 (6 %) over doing the test on everybody, because with AUC 0.74 it separates the groups only a little and the price ratio 45:1 is so lopsided. The best test cost seen anywhere is PKR 2,172,000 (t = 0.04, chosen with hindsight, not available to me). (2) The honest summary for the Ministry is therefore "this model is a weak tool; at these prices its value is small", not "it is 92 % accurate". The costs are the Ministry's estimates and I have not varied them.

### The leak: `meds_dispensed`
Adding it (refit by IRLS on the training rows, 10 iterations):

| | honest | with `meds_dispensed` |
|---|---|---|
| accuracy at 0.50 | 0.918056 | **0.966667** |
| F1 | 0.032787 | **0.796610** |
| AUC | 0.738346 | **0.968530** |
| coefficient | - | **+6.42007** (odds ratio **614.05**) |

At t = 0.50 it finds 47 of 55 with 16 false alarms (cost PKR 1,504,000; PKR 764,000 at t = 0.02).
**Finding it without the dictionary:** a single column that outranks everything: its correlation with the target is +0.81, against 0.05-0.16 for every real measurement; 73.8 % of patients with the flag are diagnosed versus 0.7 % without; 93 % of diagnosed patients have it. No honest risk factor in a screening file does that, and an odds ratio of 614 on a binary column is the same event recorded twice. Then ask the timing question of each column: *does this exist at the moment I would make the prediction?* The dictionary's "recorded at the end of the visit" answers it.  A jump from AUC 0.74 to 0.97 from one column is itself the alarm.
**The cost of deploying it:** nothing. The model would need the column to produce the answer and the column is created only after the diagnosis it is meant to produce (the clinic dispenses medication *because* of the diagnosis). At prediction time it is missing, so the model could not be run; if it were filled with 0 ("not yet dispensed") the model would score nearly every patient as clear, because that is what 0 meant in training. The 0.9685 AUC measures a model that does not exist in operation.
