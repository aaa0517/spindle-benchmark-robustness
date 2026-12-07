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
