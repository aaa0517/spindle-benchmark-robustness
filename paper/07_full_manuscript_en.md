# Robustness Boundaries of Sleep Spindle Detection Benchmarks: Cross-Generation Evidence from Human Annotation, Deployment Cascade, and a Validated Controlled Reference

**Authors:** Yuyang Zou and Shan Liu (Corresponding author: Shan Liu.)

---

## Abstract

Sleep spindle benchmarks report rankings as properties of algorithms, yet a ranking depends on the reference condition that produces it. We quantified the robustness boundaries of four pipelines spanning three generations under three reference conditions: agreement with human annotation on eight DREAMS excerpts; error propagated from automated sleep staging, decomposed through an attainability ceiling F1max = 2f/(1+f), where f is the fraction of reference events inside the staging mask; and a controlled simulated reference with known events injected into real N2 background.

Pooled F1 was 0.654 (SUMO), 0.586 (Spindler), 0.534 (OpenSpindleNet) and 0.384 (YASA), with no pairwise comparison surviving Holm correction. Substituting the second annotator moved readings by −0.03 to +0.10, exceeding the 0.052 adjacent-rank gap, although the experts agreed only at onset F1 = 0.645. Automated staging lowered F1 by 0.08–0.22 at the N2/N3 boundary; posterior-based event relocation restored attainability to 96–99% of the technician ceiling. On the independent NAP archive, only SUMO's first place carried across four derivations.

The controlled arm initially ranked Spindler first. Validity testing traced this to injected slow oscillations at 63–90 times real N2 density; reversal thresholds across six backgrounds spanned 1.6–8.0 times (median 4.0), rank-correlated with the baseline gap (rho = 0.886). Physiological re-parameterization restored the real-data ordering position by position. Background-only controls separated pipelines by two orders of magnitude in false-positive rate (near zero to 237/h).

Rankings are therefore conditional on the reference that produces them, and a controlled reference requires the same validation as the detectors it judges.
**Keywords:** sleep spindle; benchmark; deep learning; cascade error; controlled reference; robustness boundaries

---

## I. Introduction

### A. Sleep spindles and why detection is measured

Sleep spindles are the defining electroencephalographic event of N2 sleep: bursts of 11–16 Hz activity lasting 0.5–2 s under a waxing-and-waning envelope. Their density and topography track memory consolidation and synaptic plasticity [1]–[3], and both change characteristically in Alzheimer's disease and schizophrenia [4]. Because spindle scoring is performed visually by trained raters, it is slow and rater-dependent: in the 24-expert consensus exercise organised by Warby et al., a single rater reached only F1 ≈ 0.75 against the consensus [5].

### B. Three generations of detectors

Detectors fall into three generations. The **first** relies on signal-domain features—spectral power ratios, wavelet coefficients, envelope thresholds [6]–[8]. The **second** introduces sparse representations, most visibly the Spindler framework [9], whose contribution was to show how strongly spindle attributes interact with detector parameters and to select parameters stable across that surface. The **third** learns features directly from time-frequency images or raw waveforms [10], [11]; of the two representatives used here, SUMO is a Slim U-Net operating on one-dimensional raw signal and emitting a per-sample segmentation (trained on MODA) [12], while OpenSpindleNet regresses onset and offset directly and accepts both intracranial and scalp recordings [11].

YASA, a spindle module inside a staging package, and the open-source tool Spinky [13] fall outside this three-generation scheme.

### C. What a single-reference benchmark cannot tell you

Benchmarks in this literature compare detectors against one expert annotation.

**The compared methods are not symmetric.** YASA is a module inside a staging package, not a method published for spindle detection. We report it throughout as a staged-tool baseline: it ranks last in both arms, and removing it leaves the ordering of the remaining three unchanged.

**Human annotation is the reference standard in practice.** Expert agreement is limited [5], yet expert scores are used as the gold standard in practice [15], so a real-data verdict of "A outperforms B" cannot exclude "A fits this annotator's habits better". Section III-D measures the effect directly: two DREAMS experts agree at onset F1 = 0.645, and re-running the same detections against each annotation moves readings by −0.03 to +0.10, enough to swap adjacent ranks. Only a controlled simulation offers a reference whose generating process is fully known.

**Upstream staging is assumed error-free.** Existing benchmarks fix the staging source as a known quantity, while deployment offers only automated staging, often none at all. Reported event-level performance therefore likely overstates what is attainable in use.

**A reproducibility constraint.** A deep detector can enter a benchmark only if both code and pretrained weights are obtainable; "open source" usually means the former alone (SEED [18], SpindleU-Net [19]). A reader cannot distinguish exclusion for poor performance from exclusion for unavailability, so the resulting selection bias is unmeasurable, and a replicator forced to retrain introduces a new confound in the choice of training data. We therefore report dual availability as an evaluation dimension independent of performance (Section II-C).

**Contemporaneous work.** SLEEPYLAND [29] already established a unified sleep evaluation framework (≈220,000 h in-domain across 24 datasets, with an ensemble exceeding the best human rater on multi-annotator data). The two tasks also differ, theirs operating at 30 s epoch-level staging and ours at spindle event level. Corrias [30], a Pisa master's thesis embargoed until 2096 and not peer reviewed, recorded on MASS-SS2 that metrics shift sharply with the strictness of the reference expert. We treat that phenomenon as known and ask instead whether it can be quantified.

### D. Approach: robustness boundaries rather than a ranking

We reframe the object of evaluation from algorithm capability to the robustness of conclusions: every measured value holds relative to a specific reference condition (Fig. 1). No single condition separates algorithm behaviour from reference-dependent artefacts, so the same detectors are measured under three complementary conditions, each isolating a different source of variability.

*Dimension 1, human-annotation agreement* (Section III): how closely each detector fits **this** set of annotations.

*Dimension 2, error propagation under deployment* (Section IV): staging supplied by an automated system instead of a technician, quantifying how upstream error reaches downstream detection and how much capability survives.

*Dimension 3, intrinsic detection behaviour under a controlled reference* (Section V): all four pipelines re-evaluated where event parameters and timing are known, asking whether changing the reference changes the ordering, and reporting onset timing error.

**Contributions.** (i) Two well-known evaluation biases and one reproducibility constraint are converted into measurements or explicit disclosures. (ii) A three-condition evaluation locates where conclusions fail: which comparison reverses, and at which parameter value. (iii) For the cascade dimension we give a repair strategy—locating events by the stager's posterior probability instead of extending hard boundaries—that recovers 96–99% of the technician ceiling without access to technician staging. (iv) All code, parameters and verification records are released with the study (see Data Availability).

## II. Materials and Methods

### A. Data and reference window

**DREAMS.** Eight 30-minute excerpts from the DREAMS polysomnography archive, each from a different participant, with expert spindle annotation (vis1) and, for excerpts 1–6, a second annotator (vis2). Excerpts carry different derivations (C3-A1 in excerpts 1 and 3, CZ-A1 in the remaining six) and sampling rates of 50, 100 or 200 Hz. The reference window is 0–1000 s, the span vis1 covers before being truncated by the archive at about 1000 s (recordings extend to 1800 s, and vis2 annotates through that end; its window coverage is lower simply because its event times spread further); all detections run over the full excerpt while every metric is computed inside this window. Over that window vis1 gives n_ref = 355 (all eight) and vis2 n_ref = 198 (its six excerpts; 289 vis1 onsets in the same six). vis2's full annotation extends to 1800 s (409 events) and is used only for the annotator-substitution check of Section III-D, never pooled with the shared window.

**NAP.** An independent nap archive (Ellmore & Mei; OSF chav7): 22 healthy adults, 64 channels, 1 kHz, stage and spindle annotation openly available. We used the eight participants whose annotation and signal were both complete (16 records). NAP is not part of the MODA training corpus, so it serves as external validation for SUMO.

Two properties of NAP required adaptation. First, the recordings carry a large common-mode component (C3 RMS ≈ 400 µV, Cz ≈ 2580 µV against tens of µV expected), which buried the ≈2 µV spindle-band signal; all four pipelines failed outright on the raw input (pooled F1 0.02–0.19). We therefore applied average re-referencing over 61 cortical channels at the original 1 kHz, identical for all four pipelines. Second, NAP annotates onsets only, so matching is onset-based at τ = 0.5 s.

### B. Preprocessing and the four evaluation layers

**Signal.** The two classical pipelines (YASA, Spindler) share a common front end: 100 Hz resampling, 0.3–35 Hz band-pass, 50 Hz notch, amplitudes in µV. The deep pipelines retain their published preprocessing (OpenSpindleNet at 250 Hz; SUMO with its own 0.3–30 Hz filter). Cross-generation comparisons are therefore not strictly commensurable.

**Stage admission.** The `include` setting states which sleep stages a detector is permitted to report in—it filters the detection side, not the reference. YASA, whose spindle module rides on staging, is run as N1N2N3; the other three and the simulated arm use all stages.

**Reference source.** The real-data arm uses expert annotation; the simulated arm uses the generator's ground truth, restricted to event classes (spindle, QPS spindle, real slice). Injected slow oscillations, although present in the signal, are never counted as reference events.

**Matching.** The real-data arm matches at event level by arbitrary overlap, one-to-many, with τ = 0.5. The simulated arm requires overlap ≥ 20% of the ground-truth duration and matches one-to-one by greedy assignment on maximum overlap, with no τ. Absolute F1 is therefore not comparable between the arms: they differ in reference source (expert annotation versus generator ground truth) and in matching rule. The `include` setting filters the detection side in both arms and is not the source of this difference.

Metrics are pooled F1 (events summed before computing, so event-rich excerpts weigh more) with per-excerpt median and interquartile range reported alongside. Detection uses each method's official implementation and default configuration without retuning on our data.

### C. The four pipelines and their training-set exposure

Selection required four properties: zero-shot operation, public code and weights, comparable expert annotation on DREAMS, and coverage of the generation's main technical route (Table I).

**Table I.** The four compared pipelines.

| Generation | Pipeline | Form | Weights |
|---|---|---|---|
| — | YASA (spindle module inside a staging package) | spectral ratio + envelope threshold | rule-defined [14] |
| 2 | Spindler | matching pursuit / atom decomposition + threshold | selected per excerpt (published stability criterion) |
| 3 | SUMO | Slim U-Net, 1-D raw input, per-sample output | official `final.ckpt` (318 KB), trained on MODA [12] |
| 3 | OpenSpindleNet | CNN regression | ONNX bundled with the pip package [11] |

**What is compared is the pipeline, not the bare algorithm.** Each method runs in its public implementation, default configuration and input preprocessing.

**Training-set exposure (Table II).** A benchmark that omits training provenance cannot distinguish generalisation from in-sample evaluation, a leading source of over-optimistic machine-learning claims [25].

**Table II.** Training-set exposure across DREAMS, MASS and MODA.

| Pipeline | Training / tuning | DREAMS | MASS | MODA | Effect on the main table |
|---|---|---|---|---|---|
| YASA | none (rule-defined) | no | no | no | none |
| Spindler | unsupervised; parameters chosen on the evaluated excerpt itself, without labels | no label contact | no | no | no training contamination (optimistic bias noted in S1) |
| SUMO | Slim U-Net trained on MODA (180 participants) [12] | **no** | see note | **yes** | none—DREAMS is not in MODA |
| OpenSpindleNet | CNN regression, weights shipped with package [11] | undetermined | undetermined | undetermined | cannot be excluded |

*Spindler is a Python reimplementation of the published MATLAB procedure, verified atom by atom; its per-excerpt parameter selection uses no spindle labels but is an oracle condition unavailable in deployment.*

MODA's 180 participants are drawn entirely from MASS [22], so "SUMO trained on MODA" means its training participants form a subset of MASS. Of the 19 MASS-SS2 participants, 14 (73.7%) fall inside MODA, and 12 of the 15 with dual-expert annotation (80%) do—leaving three uncontaminated participants. Consequently: the main table rests on DREAMS, which is outside MODA, so SUMO's reading of 0.654 carries no training contamination; we report no four-way ranking on MASS, since that comparison cannot be repaired post hoc; and MASS is used only on the reference side, downloading the public annotation files (72 files, 197.5 MB) for agreement measurement without obtaining PSG or running any detector on it. OpenSpindleNet's "zero-shot" means only that published weights were used without fine-tuning; whether its training corpus included DREAMS cannot be verified, and if it did, its readings (0.534 real-data, 0.740 controlled) are optimistic.

Rule-based detectors designed to emulate human scoring, such as A7 [20], lack reproducible weights, which makes this class of comparison hard to reconstruct under a uniform protocol; and a rodent spindle benchmark has already used synthetic signals with multi-condition controls [21], an approach that parallels Section V while addressing a different species; rodent-oriented implementations distributed as closed desktop apps [24] fall outside a reproducible pipeline comparison for the same reason as A7. Candidate detectors excluded for unavailable weights, together with the consequences of that exclusion, appear in Supplementary S1.

### D. Cascade design

Automated staging is the standard upstream step in large-scale sleep research, and spindle detectors are commonly designed to take a stage first and report events only within it (Fig. 3). The question this creates has not been quantified: how much does the downstream event metric change when staging comes from a machine rather than a technician?

Four testable sub-questions structure the design. Q1: how much does the metric drop, and at which layer? Q2: within that layer, is the error in total count or in position? Q3: can the required target count be obtained without this excerpt's technician staging? Q4: once the count is set, where should events be placed?

Five staging sources are compared: technician staging (AASM, taken as the ideal ceiling; the spindle annotators were blind to stage, per the archive documentation); the archive's supplied automated staging; YASA's built-in stager as a second independent source; a hard automated boundary; and a "cheating" condition that uses this excerpt's technician staging for the target count while positioning by automated boundaries—an upper reference that is not deployable. The attainability ceiling is F1max = 2f/(1+f), obtained from F1 = 2PR/(P+R) by setting precision P = 1 (no false positives) and recall R = f, the fraction of reference events falling inside the admitted mask.

### E. Controlled-reference design

The controlled arm asks how far a detection parameter can deviate from its true value before performance collapses.

**G1, parametric generator.** Spindles are modelled as Gaussian-windowed chirped sinusoids. The chirp term is required: real spindle centre frequency drifts downward by about 1–2 Hz/s. Two anti-self-fulfilling rules govern the parameters: the generator uses no private model form of any compared algorithm, only textbook kinematics; and its parameter distributions are wider on both sides than the assumption interval of every compared algorithm. Generator ranges are f₀ ∈ [10.0, 17.5] Hz, duration ∈ [0.40, 2.20] s, amplitude ∈ [8, 45] µV, chirp ∈ [0, 2.2] Hz/s, enforced by assertion at generation time.

Each parameterized set contains seven excerpts with 400 injected spindles (50% coupled to slow-oscillation up-states) plus 35 K-complexes as distractor events excluded from the reference; about 28 of the 400 (7%) are low-amplitude near-threshold targets, counted in the reference denominator. A third set injects 378 real spindle slices drawn from a pool of all 355 vis1 events: the pool is shuffled and consumed in order, re-shuffled only when exhausted, so 355 events are used once and about 23 are reused a second time, with sources covering all eight participants.

**G2, real background.** Background is taken from unused DREAMS participants and added arithmetically, preserving the true 1/f spectrum, artefacts and non-stationarity.

**G3, background-only control.** Background without injected events is passed to each detector separately. Evaluating only on spindle-containing segments cannot assess specificity, because true positives dilute false positives.

**Generator self-checks.** Three assertions guard the generator: peak amplitude equals the setting, the spectral peak falls in the expected band, and ground-truth timing is exact. Background purity is checked post hoc against real N2 slow-wave density (Section V-D).

### F. Applicability boundaries of the reported conclusions

Every reading in this paper is conditional. No reading of a single pipeline's rank is a claim about that algorithm's true capability.

**Table III.** Applicability boundaries of the main conclusions.

| Conclusion | Holds under | Fails when | Behaviour at the boundary |
|---|---|---|---|
| Pooled F1 ordering (0.654 / 0.586 / 0.534 / 0.384) | 8 DREAMS excerpts, vis1 reference, τ = 0.5 s, full-night protocol | vis2 reference; other matching tolerance; derivation split | adjacent ranks exchange (shift 0.096 > adjacent gap 0.052); first-to-last gap 0.270 persists; derivations cannot be pooled (III-C) |
| Controlled-arm ordering | physiological generator parameters, two-participant background | injected slow-wave density 1.6–8.0× real (segment-specific) | rank reversal; the current generator sits at 63–90×, beyond every measured threshold (V-D) |
| Cascade loss of 0.08–0.22 | three automated stagers, mask-based replacement | other stager; other mask strategy | magnitude changes, direction persists; error concentrated at the N2/N3 boundary (IV-B) |
| False-positive tendency (≈115 and 237/h) | two-stage screened background | background containing slow waves or real N2 structure | magnitude changes and precision inflates; hence reported decoupled from the sensitivity axis (V-E) |
| SUMO first on NAP | 8 participants, 16 records, onset τ = 0.5 s | other derivation; τ relaxed to 1.0 s | first place persists while other positions move; absolute values not comparable across archives (III-E) |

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

## V. Dimension 3: Detection Behaviour Under a Controlled Reference

### A. Why a controlled reference, and what it cannot settle

Dimension 1 asks which pipeline fits a set of annotations. It cannot ask what a detector does when the true event parameters and timing are known, because they are unknown in real recordings. A controlled arm supplies that: events are generated with known parameters, injected into real background, and the reference is the generator's own ground truth.

Performing well on synthetic data does not establish transfer to real recordings [16]; the controlled arm answers a different question, and spindle frequency estimation faces the same limit [17].

### B. Background purity and what it costs

Candidate background was drawn from the 20 DREAMS participants not used by the real-data arm and screened by the detectors themselves, a circular criterion made explicit below. Of 74 candidate N2 segments, only 26 (35%) survived screening with zero detections; the remaining 48 contained spindles that no prior annotation recorded. Screening used YASA as a fast pass and SUMO to re-check the zero-detection candidates, and neither Spindler nor OpenSpindleNet was swept—so "no detection" means no detection by YASA and SUMO.

This makes the criterion **circular by construction**: a spindle missed by both screening pipelines remains in the background. The bias runs toward overstating purity, and its magnitude cannot be bounded without an independent criterion. We therefore define "no detection" as a negative in the detector-set sense rather than a physiological absence of spindles, and the false-positive rates in Section V-D describe each pipeline's tendency under that screening standard, not an absolute rate for whole-night recordings.

The circularity is asymmetric: a spindle missed by a screening pipeline does not enter that pipeline's own false-positive count, while the same event detected by a non-screening pipeline is counted as a false positive.

The clean segments are also highly clustered—21 come from one participant and 5 from another—reflecting the tendency of spindles to cluster within N2 with blank intervals of tens of minutes between clusters.

### C. What the initial version showed, and why it could not be believed

The initial controlled configuration used the original generator EDFs, whose slow-wave density is 63–90 times that of real N2. It was invalidated by the validity tests in Section V-D and replaced by the physiological version in Section V-F; it is reported here to document how the contamination was detected. Under that configuration the four pipelines did not follow the real-data order: Spindler ranked first, SUMO fell from first to third. The rank correspondence was not reversed—Kendall τ between the two arms was 0.33, and SUMO's displacement is the only substantial one. SUMO's recall in the initial arm dropped to 0.370 and YASA's to 0.098.

A rank discrepancy in a controlled arm admits two explanations: the reference conditions differ in a way that matters, or the controlled arm is defective.

### D. Four validity tests

**Dose-response.** Slow-oscillation density was the suspected carrier (Fig. 4), so it was varied while event parameters were held fixed. Raising density from zero to the initial generator level (63–90 times real N2 density) collapsed YASA's recall from 0.509 to 0.018 and SUMO's from 0.909 to 0.255 (the corresponding F1 values fell from 0.675 to 0.036 and from 0.935 to 0.406). Spindler's F1 barely moved (0.797 to 0.804)—but its composition changed completely: it lost roughly 30% of true spindles while its precision rose to 1.000. A single F1 axis conceals that exchange entirely. Spindler's apparent robustness in the initial arm was therefore not better detection but the arithmetic of trading recall for precision.

**Scale control.** Amplitude and spectral distribution were separated. The background RMS was matched exactly to 55.75 µV, the level produced by the initial slow-wave injection: scaling the existing signal to that RMS left detection counts **unchanged to the digit**, whereas adding slow oscillations at matched RMS collapsed performance. The suppression therefore originates in the shape of the power spectrum, not in amplitude.

**Two-by-two factorial.** Density and amplitude were crossed on three background segments. The cell that restores both density and amplitude to physiological values moved max |ΔF1| by at most 0.012, while lowering amplitude alone at high density still collapsed. Density is the first-order factor. SUMO's offset between the two physiological cells was exactly 0.000, with identical detection, true-positive and false-positive counts.

**Dense gradient (Fig. 5).** A rebuilt mother set (N = 1344) gave eight strictly nested density levels, defined by the number of slow waves injected into the 20–1780 s interior of each excerpt: 11, 21, 42, 84, 168, 336, 672 and 1344, i.e. 0.375–45.818 events/min over that 29.33-min interval; banked at 2x steps, the same eight levels cover 0.5×–65.5×, with amplitude fixed. The four pipelines followed three distinct response shapes rather than a common decline: YASA fell monotonically (−0.033 already at 1× in the published segment, with no safe threshold); SUMO decline began at 1.5–11.4× across segments (median 6.8×), so no universal plateau holds; and Spindler and OpenSpindleNet rose then fell. In this single segment the ranking first reversed at 8.18×, when Spindler overtook SUMO, and SUMO fell to third at 32.73×. Replication on six independent background segments showed that this threshold is **segment-specific**: the F1 difference between SUMO and Spindler crossed zero at 1.64–8.02× (median 4.01×), and the crossing was rank-correlated with the two pipelines' separation at 1× (Spearman rho = 0.886, p = 0.019, n = 6): a smaller initial gap means less contamination is needed to reverse the order. The 8.2× value is an observation from one segment, not a universal threshold. The current generator injects 63–90 times real density, beyond every measured threshold in all six segments; this conclusion does not depend on any single value.

**Measured against reality.** The published generator EDFs contain 44.2–63.4 slow oscillations per minute (mean 49.2), against 0.7 per minute measured in the real N2 background used here—a ratio of 63 to 90, mean about 70.

**Two independent validations.** The analysis above rests on a synthetic reference and on spindle-free DREAMS backgrounds, so two further checks were run. (i) **Replacing the reference with expert annotation.** The same slow-wave series was injected into the 8 DREAMS excerpts and the reference was switched to vis1 over the first 1000 s, removing every synthetic spindle. Pooled F1 at 0x was 0.579 (SUMO), 0.569 (Spindler), 0.534 (OpenSpindleNet) and 0.418 (YASA); all four pipelines were driven through the same fixed-parameter interface, so this is an internal baseline and not comparable to Table IV. As density rose, SUMO collapsed monotonically to 0.055 at 64x, whereas Spindler held at 0.326, OpenSpindleNet rose to 0.572 and YASA fell to 0.011 — **the same direction as the synthetic-reference experiment: contamination destroys SUMO while Spindler and OpenSpindleNet are relatively preserved**. The threshold was again set by the baseline separation: pooled over eight excerpts SUMO led Spindler by only 0.010, and the F1 difference reached zero at 0.29x; on the two C3-A1 excerpts, where the gap was 0.116, the crossing moved to 4.85x. The threshold ratio (17-fold) tracks the gap ratio (12-fold), an independent reproduction of the rho = 0.886 relation reported in V-D. (ii) **Changing the dataset.** The same protocol was applied to continuous N2 background from 8 Sleep-EDF participants (Fpz-Cz; different participants, hardware and derivation). That archive carries no spindle annotation, so F1 cannot be computed and only the detection count relative to 0x is reported: within the physiological band (<=2x) the per-segment mean retention across the four pipelines was 0.76-1.01 (median 0.95), consistent with the small deviations seen in DREAMS inside the real band; at 64x retention fell to 0.00-0.78 (median 0.02) and every pipeline was suppressed. The ordering of degradation, however, differed: OpenSpindleNet retained the most here, Spindler averaged only 0.15, and YASA and SUMO were almost eliminated. We therefore claim only the direction that is consistent across archives — **negligible at physiological density, degrading every pipeline at high density** — and do not present the false-positive-scrubbing account of Spindler as a general mechanism; the ordering changes in V-D are bounded to the DREAMS background with a synthetic reference.

### E. Mechanism: slow oscillations act as a false-positive scrubber

The four pipelines' dose-response magnitudes ordered exactly as their baseline false-positive rates: YASA (0/h; ΔF1 at full dose −0.639), SUMO (6/h; −0.529), OpenSpindleNet (126/h; −0.027), Spindler (144/h; +0.007). A pipeline that rarely reports spurious events loses little when slow waves are added; one that reports many loses most, and can even appear to gain.

The four rates above are single-segment figures from the dose experiment (30 min each) and cannot be compared across aggregation levels. On background-only segments, Spindler's rate was 114.6/h aggregated over seven segments and 115.5/h over twenty-six segments, with individual segments ranging from 94.0 to 144.0/h; OpenSpindleNet averaged 237.4/h over the same seven segments (the upper end quoted in the Abstract and Table III), while SUMO stayed near 1.4/h and YASA at 0/h.

The hypothesis this supports is that slow oscillations, at the density used by the generator, act as a **false-positive scrubber**: a cleaner for pipelines that over-report, and a pure noise source for pipelines that do not. Two limits apply. With n = 4 the evidence is descriptive. And OpenSpindleNet does not fit strictly—its ΔF1 is near zero rather than positive, and at high dose its false-positive rate still falls to 32/h.

### F. Re-parameterization, and convergence with the real-data arm

Rebuilding every simulated EDF at physiological density (0.7 events/min, amplitude ~U(24, 66) µV, mean 45 µV) restored the real-data ordering position by position (Fig. 6): F1 0.900 (SUMO), 0.831 (Spindler), 0.623 (OpenSpindleNet), 0.606 (YASA). Comparability with the initial version is guaranteed by a hard check rather than by assumption: the spindle binary mask of each rebuilt EDF is identical to the original point by point (assertion per excerpt, 7/7 passed; 400 spindles and identical n_ref), so the two versions differ only in slow-wave content.

The convergence supports the arm's central claim—that the initial discrepancy was caused by the generator's slow-wave contamination rather than by an inherent difference between the two reference types. It does not establish equivalence between the arms: they still differ in signal composition, parameter strategy and input handling.

**Boundaries.** The physiological version does not rebuild spindle–slow-oscillation coupling, does not alter K-complex density, and approximates the amplitude distribution as uniform. Its absolute values are therefore not clinical estimates, and the mechanism chain spans three segments from two participants.

### G. Two dimensions that real-data benchmarking cannot reach

**Timing error.** Detection is usually scored as a yes/no decision, leaving a separate question: when a spindle is found, is it located correctly? The controlled arm answers this because event boundaries are known.

Under the parametric reference, absolute onset error was 90–245 ms depending on generator family (135–220 ms for Gaussian-windowed, 90–245 ms for QPS), with no pipeline achieving consistent timing leadership. Under the real-waveform reference Spindler rose to 430 ms while the others did not degrade in the same direction—SUMO moved the other way, from 220 to 90 ms—so Spindler's timing advantage does not transfer. Timing is also strongly conditioned by background: in the physiological version SUMO's |Δonset| fell to 70 ms and YASA's to 85 ms, while Spindler remained at 210 ms and OpenSpindleNet at 205 ms. The reading "all four pipelines are of the same order", true under the initial version, therefore does not survive re-parameterization. Timing error is not a stable algorithm property: the 70 ms figure describes the distance between an algorithm's output and a boundary that the generative process fixed, and cannot be compared with inter-expert disagreement of 0.167 s as a measure of superiority.

**Parameter strategy as an independent evaluation condition.** Spindler's atom density N and normalized threshold T were swept over 352 combinations. The parameter surface alone moves conclusions far enough that a comparison which does not state its parameter setting can attribute to the algorithm what belongs to the setting.

**Three event-reference sources.** Re-scoring the four pipelines against three constructions of the reference—parametric generator, a quadratic-parameter-sinusoid (QPS) model [23], and real spindle slices—gave the same ordering, which supports insensitivity to how events are *constructed*. All three were built on the same background, so they say nothing about sensitivity to background composition. The distinction matters: an evaluation can be robust to event shape and fragile to background at the same time.

**Decomposing F1 (Fig. 2).** Two composite cases show why a single F1 cannot carry the conclusion. YASA under the initial controlled conditions reached precision 1.000 with recall 0.10—it reported almost nothing, scoring by silence, and the harmonic mean cut its F1 to 0.18. Spindler under contamination held F1 near constant while losing 30% of true spindles and reaching precision 1.000. In both cases the F1 axis is flat where the underlying behaviour changed completely.

**What survives.** Two statements are stable: the initial controlled arm ranked Spindler first while the real-data arm ranked SUMO first, and the two orderings disagree. Whether SUMO was displaced to second or third varies with segment, pooling and mother set. The 1× level of the dense gradient is not a physiological condition—amplitude remains at the generator's original U(40, 110) µV, with density the only variable; full physiological parameterization exists only in the 2×2 cells. The two agree in direction but not in magnitude.

## VI. Discussion

### A. Why none of the three dimensions can be dropped

The real-data arm answers "which pipeline fits these annotations"; its limitation is that the answer may reflect annotator habit. The controlled arm answers "what is the ordering when the generating parameters are known"; its limitation is that event shape and background representativeness are constrained. The cascade arm answers "how much survives deployment"; its limitation is that it quantifies reachability under a given staging source rather than the correctness of any annotation.

When two dimensions disagree, as they do here, we do not adjudicate by picking a winner: they measure different targets—proximity to an annotation versus behaviour under a known reference—so neither is wrong. That disagreement is itself the finding, and it establishes that a single ranking is not a stable property of a method. Where two dimensions agree, the agreement is reported as cross-dimensional consistency, not as independent validation, because the dimensions share data and detection code.

### B. Three corrections to current practice

**Report rankings together with the data and protocol that produced them.** Rankings differ between the literature survey [4] and our unified protocol, and between our own two arms.

**Do not report specificity alone.** Spindles are sparse events, so specificity is easily made to look excellent by any detector that reports little [15]; precision, F1 and κ belong alongside it.

**Report the sensitivity axis and the false-positive axis separately.** Spindler's F1 was nearly unchanged under contamination (0.797 to 0.804) while it lost 30% of true spindles; a combined score conceals the exchange.

**Four checks for anyone evaluating spindle detectors on simulated data.** (1) Verify the physiological plausibility of the background before using it—compare slow-oscillation density against a measured baseline, which in this case differed by a factor of 63 to 90. (2) Report F1 only with its matching tolerance, and report how the ordering behaves across tolerances; here the ordering held at τ = 0.3 and 0.5 but Spindler overtook SUMO once τ was relaxed to 1.0, far beyond the experts' own onset agreement. (3) Declare preprocessing incommensurability when comparing across generations, since deep pipelines retain their own front ends and are not evaluated on the same signal view. (4) Report a survival range rather than a point estimate: leave-one-participant-out, multiple aggregation conventions and derivation stratification together define where a conclusion still holds.

### C. Deployment implications

Two practices follow directly from Dimension 2. First, report the staging source whenever spindle detection performance is reported, because the difference between technician and automated staging (0.08–0.22 F1) is of the same order as the difference between pipelines. Second, when automated staging is the only option, position events by the stager's posterior probability rather than by extending hard stage boundaries; this recovered 96–99% of the technician ceiling without access to technician staging.

A third implication concerns how controlled references are built: a generator that over-represents slow oscillations does not merely add noise but systematically rewards detectors with high baseline false-positive rates, because slow waves suppress their spurious output. Any simulation used to rank detectors should therefore state and measure its background spectrum, and report baseline false-positive rates on background-only segments alongside detection performance.

### D. Relation to prior methodological work

AFLITE [26] shares our direction—manipulating data to reveal that an evaluation is not robust—but differs in object: sample-level pseudo-correlation versus the effect of the evaluation signal itself (background composition) on a fixed detector ordering. The optimistic bias in Supplementary S1 and double dipping [27] share a logic with our per-excerpt oracle parameter selection: we do not correct it quantitatively but label its presence and direction. Treating the reference standard's own uncertainty as a dimension of evaluation is consistent with QUADAS-2, which lists the reference standard as a separate domain of bias [28].

### E. Limitations

The real-data arm rests on eight excerpts from eight participants and no pairwise comparison survives correction; conclusions concern ordering, not superiority. The controlled arm's background comes from two participants' spindle-free intervals, so its absolute values are not clinical estimates. Only slow-wave density was carried through the full chain from symptom to mechanism to correction; K-complex density, spindle–slow-oscillation coupling and event-shape simplification are discussed qualitatively only, so the checklist is a set of checkpoints, not a validated instrument. The dense-gradient reversal threshold is segment-specific (1.6–8.0×) and must not be quoted as a single number; only the statement that the published generator exceeds every measured threshold is supported. Cross-generational comparison remains limited by preprocessing differences inseparable from each method's published configuration. 
## VII. Conclusion

Sleep spindle detection benchmarks report a ranking as though it were a property of the algorithm. Under three complementary reference conditions the same four pipelines produced different orderings, each traceable to the reference that generated it: which annotator was consulted, whether staging came from a technician or a machine, and the spectral composition of a simulated background.

The most consequential result is that a controlled reference can be wrong in a way invisible from inside the study: injecting slow oscillations at 63–90 times real N2 density sufficed to reverse the ordering (thresholds 1.6–8.0×), by suppressing false positives rather than degrading detection, and physiological re-parameterization restored the real-data ordering position by position.

A controlled reference therefore earns no exemption from the validation applied to the detectors it judges. What a benchmark can honestly report is not which detector is best, but which conclusions survive a change of reference—and where, along each parameter axis, they stop surviving.

## Data Availability

All code, parameter settings and verification records are released at https://github.com/aaa0517/spindle-benchmark-robustness (archived on Zenodo; DOI minted at submission). DREAMS is available through the DREAMS consortium on PhysioNet, the NAP archive through OSF (chav7), and MASS-SS2 through a Borealis data use agreement.

## Acknowledgment

This work was supported by the Undergraduate Innovation Program of UESTC. The authors declare no conflict of interest.

## References

[1] L. M. J. Fernandez and A. Lüthi, "Sleep spindles: mechanisms and functions," *Physiol. Rev.*, vol. 100, no. 2, pp. 805–868, 2020, doi: 10.1152/physrev.00042.2018.

[2] B. Rasch and J. Born, "About sleep's role in memory," *Physiol. Rev.*, vol. 93, no. 2, pp. 681–766, 2013, doi: 10.1152/physrev.00032.2012.

[3] S. M. Fogel and C. T. Smith, "The function of the sleep spindle: a physiological index of intelligence and a mechanism for sleep-dependent memory consolidation," *Neurosci. Biobehav. Rev.*, vol. 35, no. 5, pp. 1154–1165, 2011, doi: 10.1016/j.neubiorev.2010.12.003.

[4] W. Ahmed, P. Toivanen, and K. Haataja, "Toward sleep spindle detection: a comparative survey of state-of-the-art, challenges and future research," *IEEE Access*, vol. 13, pp. 182821–182845, 2025, doi: 10.1109/ACCESS.2025.3622316.

[5] S. C. Warby et al., "Sleep-spindle detection: crowdsourcing and evaluating performance of experts, non-experts and automated methods," *Nat. Methods*, vol. 11, no. 4, pp. 385–392, 2014, doi: 10.1038/nmeth.2228.

[6] A. Rechtschaffen and A. Kales, *A Manual of Standardized Terminology, Techniques and Scoring System for Sleep Stages of Human Subjects*. Los Angeles, CA, USA: UCLA Brain Information Institute, 1968.

[7] J. Zygierewicz, K. J. Blinowska, P. J. Durka, W. Szelenberger, S. Niemcewicz, and W. Androsiuk, "High resolution study of sleep spindles," *Clin. Neurophysiol.*, vol. 110, no. 12, pp. 2136–2147, 1999, doi: 10.1016/S1388-2457(99)00175-3.

[8] P. Schimicek, J. Zeitlhofer, P. Anderer, and B. Saletu, "Automatic sleep-spindle detection procedure: aspects of reliability and validity," *Clin. Electroencephalogr.*, vol. 25, no. 1, pp. 26–29, 1994, doi: 10.1177/155005949402500108.

[9] J. LaRocco, P. J. Franaszczuk, S. Kerick, and K. Robbins, "Spindler: a framework for parametric analysis and detection of spindles in EEG with application to sleep spindles," *J. Neural Eng.*, vol. 15, no. 6, Art. no. 066015, 2018, doi: 10.1088/1741-2552/aadc1c.

[10] P. M. Kulkarni et al., "A deep learning approach for real-time detection of sleep spindles," *J. Neural Eng.*, vol. 16, no. 3, Art. no. 036004, 2019, doi: 10.1088/1741-2552/ab0933.

[11] M. Seják et al., "OpenSpindleNet: an open-source deep learning network for reliable sleep spindle detection in scalp and intracranial EEG," *Comput. Biol. Med.*, vol. 197, Art. no. 110854, 2025, doi: 10.1016/j.compbiomed.2025.110854.

[12] L. Kaulen, J. T. Schwabedal, J. Schneider, P. Ritter, and S. Bialonski, "Advanced sleep spindle identification with neural networks," *Sci. Rep.*, vol. 12, Art. no. 7686, 2022, doi: 10.1038/s41598-022-11210-y.

[13] T. Lajnef, C. O'Reilly, E. Combrisson et al., "Meet Spinky: an open-source spindle and K-complex detection toolbox validated on the open-access Montreal Archive of Sleep Studies (MASS)," *Front. Neuroinform.*, vol. 11, Art. no. 15, 2017, doi: 10.3389/fninf.2017.00015.

[14] R. Vallat and M. P. Walker, "An open-source, high-performance tool for automated sleep staging," *eLife*, vol. 10, Art. no. e70092, 2021, doi: 10.7554/eLife.70092.

[15] C. O'Reilly and T. Nielsen, "Automatic sleep spindle detection: benchmarking with fine temporal resolution using open science tools," *Front. Hum. Neurosci.*, vol. 9, Art. no. 353, 2015, doi: 10.3389/fnhum.2015.00353.

[16] G. Niso et al., "Good scientific practice in EEG and MEG research: progress and perspectives," *NeuroImage*, vol. 257, Art. no. 119056, 2022, doi: 10.1016/j.neuroimage.2022.119056.

[17] E. Huupponen et al., "Determination of dominant simulated spindle frequency with different methods," *J. Neurosci. Methods*, vol. 156, pp. 275–283, 2006, doi: 10.1016/j.jneumeth.2006.01.013.

[18] N. I. Tapia-Rivas et al., "A robust deep learning detector for sleep spindles and K-complexes: towards population norms," *Sci. Rep.*, vol. 14, Art. no. 263, 2024, doi: 10.1038/s41598-023-50736-7.

[19] J. You, D. Jiang, Y. Ma, and Y. Wang, "SpindleU-Net: an adaptive U-Net framework for sleep spindle detection in single-channel EEG," *IEEE Trans. Neural Syst. Rehabil. Eng.*, vol. 29, pp. 1614–1623, 2021, doi: 10.1109/TNSRE.2021.3105443.

[20] K. Lacourse, J. Delfrate, J. Beaudry, P. Peppard, and S. C. Warby, "A sleep spindle detection algorithm that emulates human expert spindle scoring," *J. Neurosci. Methods*, vol. 316, pp. 3–11, 2019, doi: 10.1016/j.jneumeth.2018.08.014.

[21] C. Turnbull, M. Prostebby, I. Babale, S. Pagliardini, and C. Dickson, "Improved sleep spindle detection in rats using the BOSC method: a comparison with the traditional automated approach," *J. Neurosci. Methods*, 2026, doi: 10.1016/j.jneumeth.2026.110812.

[22] K. Lacourse, B. Yetton, S. Mednick, and S. C. Warby, "Massive online data annotation, crowdsourcing to generate high quality sleep spindle annotations from EEG data," *Sci. Data*, vol. 7, Art. no. 190, 2020, doi: 10.1038/s41597-020-0533-4.

[23] A. J. Palliyali, M. N. Ahmed, and B. Ahmed, "Using a quadratic parameter sinusoid model to characterize the structure of EEG sleep spindles," *Front. Hum. Neurosci.*, vol. 9, Art. no. 206, 2015, doi: 10.3389/fnhum.2015.00206.

[24] K. S. Holly et al., "Automated rodent sleep spindle detector: MATLAB app using two complementary search algorithms," Research Square, 2023, doi: 10.21203/rs.3.rs-3523866/v1.

[25] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, 2023, doi: 10.1016/j.patter.2023.100804.

[26] R. Le Bras, S. Swayamdipta, C. Bhagavatula, R. Zellers, M. Peters, A. Sabharwal, and Y. Choi, "Adversarial filters of dataset biases," in *Proc. 37th Int. Conf. Machine Learning (ICML)*, PMLR, vol. 119, 2020, pp. 1078–1088.

[27] N. Kriegeskorte, W. K. Simmons, P. S. F. Bellgowan, and C. I. Baker, "Circular analysis in systems neuroscience: the dangers of double dipping," *Nat. Neurosci.*, vol. 12, no. 5, pp. 535–540, 2009, doi: 10.1038/nn.2303.

[28] P. F. Whiting et al., "QUADAS-2: a revised tool for the quality assessment of diagnostic accuracy studies," *Ann. Intern. Med.*, vol. 155, no. 8, pp. 529–536, 2011, doi: 10.7326/0003-4819-155-8-201110180-00009.

[29] A. D. Rossi et al., "SLEEPYLAND: trust begins with fair evaluation of automatic sleep staging models," *npj Digit. Med.*, vol. 9, no. 1, Art. no. 55, 2025, doi: 10.1038/s41746-025-02237-2.

[30] M. E. Corrias, "A comparative study of algorithms for sleep spindle detection," M.S. thesis, Univ. di Pisa, Italy, 2026. (Embargoed to 2096; not peer reviewed; only the abstract's phenomenon is cited.)
