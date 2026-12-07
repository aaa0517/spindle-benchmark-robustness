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
