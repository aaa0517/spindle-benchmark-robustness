## III. Dimension 1: Agreement with Human Annotation

### A. Main result and its statistical support

Under the primary protocol (full-night, no stage restriction, arbitrary-overlap matching at τ = 0.5), pooled F1 was 0.654 for SUMO (Table IV), 0.586 for Spindler, 0.534 for OpenSpindleNet and 0.384 for YASA.

**Table IV.** Pooled F1 and excerpt-level distribution under the primary protocol.

| Pipeline | Excerpts | Pooled F1 | Median | IQR | Range | 95% CI (bootstrap) |
|---|---|---|---|---|---|---|
| SUMO | 8 | **0.654** | 0.654 | 0.154 | 0.500–0.774 | 0.587–0.717 |
| Spindler | 8 | 0.586 | 0.612 | 0.178 | 0.078–0.784 | 0.351–0.651 |
| OpenSpindleNet | 8 | 0.534 | 0.587 | 0.174 | 0.109–0.671 | 0.357–0.609 |
| YASA | 8 | 0.384 | 0.470 | 0.183 | 0.128–0.667 | 0.301–0.508 |

*Pairwise Wilcoxon signed-rank tests with Holm correction: all six comparisons non-significant; smallest corrected p = 0.0938.*

Pooling compresses eight excerpts into one number, so the gap between 0.654 and 0.586 cannot be read as a method difference without knowing the between-excerpt spread. That spread dominates: within a single pipeline, F1 ranges from 0.08 to 0.78 across excerpts (IQR 0.154–0.183), **wider than the distance between any two pipelines**. Medians preserve the pooled ordering, but the four bootstrap intervals overlap substantially.

Pairwise comparisons used the Wilcoxon signed-rank test (paired, two-sided) with exact p-values and Holm–Bonferroni correction over six comparisons; excerpts, not events, are the resampling unit (B = 10,000). All six comparisons were non-significant (raw p = 0.0156–0.4609; smallest Holm-corrected p = 0.0938), so the only defensible statement is a relative ordering of medians. With n = 8 and six comparisons under an exact distribution, the smallest achievable corrected p is 0.047; "non-significant" here means the present design cannot establish significance, not that no difference exists—the six raw p-values show the data are not at that mathematical floor.

### B. Sensitivity to the matching rule

For SUMO and OpenSpindleNet, whose detection outputs were unchanged across aggregation methods, we recomputed two one-to-one variants; intersect-based (IoU > 0.2, greedy) agreed closely with arbitrary overlap (ΔF1 ≤ 0.013), while onset-based matching (|Δonset| < 0.5 s) lowered readings appreciably (0.654→0.567, 0.534→0.395). Rankings under the primary protocol are reported for all four pipelines; these two variants apply to SUMO and OpenSpindleNet only.

### C. Derivations cannot be pooled

Split by derivation (C3-A1: excerpts 1 and 3, n_ref = 57; CZ-A1: excerpts 2 and 4–8, n_ref = 298), pooled F1 was 0.727/0.639 for SUMO, 0.516/0.607 for Spindler, 0.418/0.567 for OpenSpindleNet and 0.494/0.360 for YASA. SUMO ranks first on both; only the third and fourth positions swap. Derivation therefore shifts absolute values (SUMO by 0.088, YASA by 0.134) without changing the leader.

Derivation is completely confounded with participant, since the two groups differ in subjects, recording periods and spindle density alike. This split supports two claims only—that pooling across derivations conceals heterogeneity, and that some pipelines are sensitive to recording conditions.

### D. Replacing the annotator

vis2 covers excerpts 1–6 and records onsets only (duration fields are uniformly 1.00 s), so matching is onset-based, greedy nearest-neighbour at τ = 0.5 s with 0.3 and 1.0 s reported alongside. The shared set is six excerpts; 66 vis1 onsets from excerpts 7 and 8 are excluded.

Expert agreement is low and highly record-dependent. Within the window, vis1 marks 289 onsets and vis2 marks 198; at τ = 0.5 s, 157 pairs match, giving onset F1 = 0.645 (precision 0.793, recall 0.543). Per-excerpt agreement is 0.570 ± 0.237 (median 0.687), ranging from 0.772 in excerpt 5 to 0.189 in excerpt 4. The median absolute onset difference is 0.17 s (P95 0.38 s). Tightening τ to 0.3 s lowers F1 to 0.522 and loosening to 1.0 s raises it only to 0.653, so tolerance is not the bottleneck: the two experts identified different event sets.

The decisive test re-ran each detector once per excerpt and scored the identical detections against each annotation (Table V).

**Table V.** The same detections scored against vis1 and vis2.

| Pipeline | vis1 (n_ref = 289) | vis2 (n_ref = 198) | ΔF1 † |
|---|---|---|---|
| SUMO | **0.607** | **0.576** | −0.031 |
| Spindler | 0.521 | 0.556 | +0.035 |
| OpenSpindleNet | 0.516 | 0.426 | −0.090 |
| YASA | 0.350 | 0.446 | +0.096 |

† ΔF1 = vis2 reading minus vis1 reading; the two flagged rows are the pair that swaps positions 3 and 4 in the vis2 column. Both columns use the same detections and matching rule; Spindler uses per-excerpt parameter selection in both.

Within the six excerpts covered by both annotations, SUMO leads under both and the top two positions are stable, but every absolute reading moves (−0.031 to +0.096) and the third and fourth positions exchange. In a reference system where experts agree at only 0.645, a detector's F1 is a reference-conditional quantity.

Reference-pool size is not a competing explanation. Down-sampling the vis1 pool to 198 events by proportional random selection (largest-remainder allocation, B = 10,000) while holding detections and matching fixed mechanically lowers all four readings (SUMO −0.100, Spindler −0.105, OpenSpindleNet −0.126, YASA −0.026). All four vis2 readings fall outside the 95% interval of that distribution, and Spindler (+0.035) and YASA (+0.096) move opposite to the size effect. The shift therefore cannot be attributed to a smaller reference pool; the residual combines annotator habit with a genuine expert-endorsement/algorithm-output correlation.

The quantitative consequence for any ranking claim: the smallest gap between adjacent ranks in the main table is 0.052 (Spindler 0.586 versus OpenSpindleNet 0.534), while the same pipeline moves 0.031–0.096 between annotators. **The largest annotator-induced shift exceeds the smallest rank gap**, so a change of annotator alone suffices to swap adjacent positions. Of the three adjacent gaps (0.068, 0.052, 0.150), the first two fall below the 0.096 reference bandwidth and the third exceeds it, while the first-to-last gap (0.270) is far beyond it—resolvability is a problem concentrated among the top three.

### E. External validation on an independent archive

SUMO ranked first on all four derivations (C3, C4, Cz, Fz) under both stage conventions, with pooled F1 0.134–0.188; Spindler and YASA followed and exchanged second place on Fz; OpenSpindleNet sat near floor (0.035–0.052) with precision 0.04–0.05 and an almost constant detection count (805–847 events over the ≈483 min analysed, i.e. ≈50 per 30 min, varying by <6% across derivations), a prior-discharge pattern that makes it no effective competitor. Absolute readings are an order of magnitude below the DREAMS main table, so the two archives are never compared numerically.

The first-place continuation is point-estimate only. Bootstrap intervals over participants (B = 10,000) overlap substantially (SUMO [0.082, 0.201], Spindler [0.067, 0.161]), and a participant-level permutation test on the four-derivation minimum gives p = 0.060. Rankings are also tolerance-dependent: at τ = 0.3 and 0.5 s all four pipelines hold their order across the eight derivation-by-convention cells, but relaxing to 1.0 s lets Spindler overtake SUMO on three derivations. Since 1.0 s far exceeds the experts' own onset agreement (median 0.17 s, P95 0.38 s), the primary protocol keeps τ = 0.5 s and reports the boundary: **the first-place result depends on a tolerance no wider than inter-expert agreement.**

Excluding records with no reference events (3 of 16; n_ref = 1187) may overstate precision; counting all detections on those records as false positives lowers every reading by at most 0.023 without changing the order. And the spatial mismatch between a 64-channel annotation and a single-channel detector is diagnosed but not causally decomposed: the spindle-band gain of a single cortical channel relative to the 61-channel median ranks C3 at position 24 of 61, with a maximum per-channel median gain of 1.72 and 88% of reference events gaining more than 1.3 on at least one channel.

### F. Relationship to a published ranking

A 2025 systematic review [4] listed SUMO first and did not include YASA. Under our unified protocol SUMO is likewise highest (0.654, not significant), so the first position agrees; the difference lies in where Spindler and OpenSpindleNet fall.

## IV. Dimension 2: Error Propagated from Automated Staging

### A. Mechanism and ceiling

The cascade experiment holds the detector fixed and changes only the staging source (Fig. 3). Its central quantity is the attainability ceiling F1max = 2f/(1+f), obtained by assuming perfect detection inside the admitted mask, no false positives, precision 1 and recall f. The formula carries its meaning: upstream staging error acts mainly by **lowering the ceiling**, not by degrading the detector. Real F1 is always ≤ F1max, but the gap measures more than detector quality, and an equal ceiling does not imply equal detection performance—so every repair claim below rests on measured F1, with the formula used only for mechanism. The ceiling also cannot be combined with the simulated arm's absolute F1, which involves no staging step.

### B. Four questions, four answers

**Q1—how much is lost, and where.** Replacing technician staging with automated staging lowered F1 by 0.08–0.22 across all four pipelines (smallest loss 0.084 with the DREAMS stager, largest 0.223 with YASA's full staging input). Widening the mask from N2-only to sleep-only placed the entire loss at the N2/N3 boundary rather than in wake intrusion: the error is a matter of which stage boundary was drawn, not of spindles being lost to wake.

**Q2—count or position.** The error lies in the total, not the position. Detectors continue to report spindles where the mask admits them; what changes is how many reference events the mask reaches. The total deviation is bidirectional across records, with some over- and some under-counted, so no single correction factor applies and calibration must proceed record by record.

**Q3—can the target count be obtained without technician staging.** Yes, from the stager's own output distribution, which yields the target N2 total independent of this excerpt's technician annotation.

**Q4—where to place events.** Locating events by the stager's posterior probability, rather than extending hard boundaries outward, raised f to 96% (vis2) and 99% (vis1) of the technician ceiling. In F1 terms the posterior ranking beat prior-calibrated placement in all 14 pipeline-by-reference cells, the gain coming from recall rather than precision. Those 14 cells are eight excerpts against vis1 plus six against vis2, so they are not 14 independent replicates and the count is directional only.

Combining Q3 and Q4 is already measured: the joint condition reached vis1 pooled F1 = 0.536 against 0.419 for automated staging as supplied, comparable to the technician condition at 0.542. Paired bootstrap differences stayed within 0.019 across configurations, far below the excerpt-level variation of Dimension 1 (IQR ≈ 0.15–0.18), so the repair is reported as closing most of the gap rather than as restoring the technician condition exactly.
