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
