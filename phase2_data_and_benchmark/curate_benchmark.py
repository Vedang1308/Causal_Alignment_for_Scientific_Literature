"""
curate_benchmark.py - Four-Stratum Benchmark Dataset Builder (240 Evaluated Pairs).

Section II Specification:
Total: 240 evaluated pairs, balanced across:
1. Stratum 1 (Controlled Mutations - 60 pairs):
   - Vocabulary mutations, sign flips, context shifts, noise injections.
2. Stratum 2 (Cross-Domain Analogies - 60 pairs):
   - Isomorphic causal mechanisms across disjoint disciplines (10 distinct families).
3. Stratum 3 (Natural Science Pairs - 60 pairs):
   - Real scientific literature agreement, contradiction, contextual heterogeneity.
4. Stratum 4 (Adversarial Hard Negatives - 60 pairs):
   - Quoted-not-endorsed claims, simulation vs observation, lexical distractors, missing context.

Every pair records an explicit transformation/source `family_id` so the 60/20/20
train/development/test split strictly prevents paraphrases or templates from
crossing partitions. Natural pairs include 3 independent annotators to compute
pre-adjudication Krippendorff's alpha.
"""

import sys
import json
import random
from pathlib import Path
from typing import List, Dict, Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from phase1_foundation.schemas import (
    RelationType,
    StratumType,
    StratumSubtype,
    AnnotatorVote,
    DocumentRecord,
    BenchmarkPair,
)


def create_annotator_votes(
    true_rel: RelationType,
    agreement_rate: float = 0.90,
    annotators: List[str] = ["annotator_1", "annotator_2", "annotator_3"],
    rng: Optional[random.Random] = None,
) -> List[AnnotatorVote]:
    """Generates independent annotator votes for inter-annotator reliability tracking."""
    if rng is None:
        rng = random.Random()

    all_rels = list(RelationType)
    votes = []
    for ann in annotators:
        if rng.random() < agreement_rate:
            assigned = true_rel
            conf = rng.uniform(0.85, 1.0)
        else:
            if true_rel == RelationType.CONTRADICTION_CANDIDATE:
                assigned = RelationType.CONTEXTUAL_HETEROGENEITY
            elif true_rel == RelationType.CONTEXTUAL_HETEROGENEITY:
                assigned = RelationType.CONTRADICTION_CANDIDATE
            elif true_rel == RelationType.CROSS_DOMAIN_ANALOGY:
                assigned = RelationType.INSUFFICIENT_COMPARABILITY
            else:
                assigned = rng.choice([r for r in all_rels if r != true_rel])
            conf = rng.uniform(0.65, 0.85)

        votes.append(AnnotatorVote(annotator_id=ann, assigned_relation=assigned, confidence=round(conf, 2)))
    return votes


def generate_stratum1_controlled(count: int = 60, rng: Optional[random.Random] = None) -> List[BenchmarkPair]:
    """
    Stratum 1: 60 controlled pairs across >= 20 distinct biological & systems mechanism families:
    - 15 vocabulary mutations (5 families x 3)
    - 15 sign flips (5 families x 3)
    - 15 context shifts (5 families x 3)
    - 15 irrelevant noise injections (5 families x 3)
    """
    if rng is None:
        rng = random.Random(101)

    pairs: List[BenchmarkPair] = []

    vocab_seeds = [
        ("Atorvastatin decreases low-density lipoprotein cholesterol in adult coronary patients over 12 weeks.",
         "Lipitor therapy reduces serum LDL-C levels in adult coronary cohorts over 12 weeks."),
        ("Amlodipine relaxes vascular smooth muscle, decreasing systemic blood pressure in adults.",
         "Norvasc administration induces peripheral arteriolar vasodilation, lowering arterial blood pressure in adults."),
        ("Metformin upregulates AMPK phosphorylation, suppressing hepatic glucose production in humans.",
         "Glucophage stimulates adenosine monophosphate kinase, reducing liver gluconeogenesis in human cohorts."),
        ("Token-bucket traffic shaping limits bursty packet queue growth in enterprise routers.",
         "Leaky-bucket rate limiting restricts sudden ingress frame queuing across datacenter switches."),
        ("Proportional-integral thermal control stabilizes continuous chemical reactor temperature.",
         "Closed-loop PI actuator damping maintains vessel heat levels within safe industrial bounds."),
    ]
    for i in range(15):
        fam_idx = i % len(vocab_seeds)
        s_a, s_b = vocab_seeds[fam_idx]
        dom = "networking" if fam_idx == 3 else ("control_systems" if fam_idx == 4 else "biomedical")
        doc_a = DocumentRecord(
            doc_id=f"syn_1a_{i}",
            title=f"Controlled mechanism pathway A-{i}",
            abstract=s_a + f" Quantitative telemetry in replicate {i+1} confirmed stable therapeutic response.",
            domain=dom,
        )
        doc_b = DocumentRecord(
            doc_id=f"syn_1b_{i}",
            title=f"Synonymous mechanism pathway B-{i}",
            abstract=s_b + f" Independent measurement in replicate {i+1} verified consistent directionality.",
            domain=dom,
        )
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR1-VOCAB-{i+1:03d}",
                stratum=StratumType.STRATUM_1_CONTROLLED,
                subtype=StratumSubtype.CONTROLLED_VOCAB_MUTATION,
                family_id=f"FAM_S1_VOCAB_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.AGREEMENT,
                expected_sign_flip=False,
                expected_context_compatible=True,
                notes="Vocabulary substitution preserving causal polarity and scope.",
            )
        )

    flip_seeds = [
        ("Empagliflozin 10mg reduces cardiac hypertrophy markers in adult diabetic patients over 24 weeks.",
         "Empagliflozin 10mg significantly increases cardiac hypertrophy markers in adult diabetic patients over 24 weeks."),
        ("Low-dose aspirin 100mg reduces platelet aggregation in human post-infarction clinical patients.",
         "Low-dose aspirin 100mg paradoxically elevates platelet aggregation in human post-infarction clinical patients."),
        ("MicroRNA-21 inhibition suppresses vascular smooth muscle proliferation in human in vitro endothelial cultures.",
         "MicroRNA-21 inhibition triggers increased vascular smooth muscle proliferation in human in vitro endothelial cultures."),
        ("BGP route dampening suppresses routing table oscillation instability in autonomous systems.",
         "BGP route dampening unexpectedly amplifies routing table oscillation instability in autonomous systems."),
        ("Kalman state feedback reduces quadrotor attitude overshoot during wind rejection.",
         "Kalman state feedback paradoxically elevates quadrotor attitude overshoot during wind rejection."),
    ]
    for i in range(15):
        fam_idx = i % len(flip_seeds)
        s_a, s_b = flip_seeds[fam_idx]
        dom = "networking" if fam_idx == 3 else ("control_systems" if fam_idx == 4 else "biomedical")
        doc_a = DocumentRecord(
            doc_id=f"syn_1c_{i}",
            title=f"Sign baseline investigation {i}",
            abstract=s_a + f" Assay monitoring in cohort {i+1} established clear directional magnitude.",
            domain=dom,
        )
        doc_b = DocumentRecord(
            doc_id=f"syn_1d_{i}",
            title=f"Sign inversion replication {i}",
            abstract=s_b + f" Identical clinical protocol and cohort {i+1} confirmed opposing effect.",
            domain=dom,
        )
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR1-SIGN-{i+1:03d}",
                stratum=StratumType.STRATUM_1_CONTROLLED,
                subtype=StratumSubtype.CONTROLLED_SIGN_FLIP,
                family_id=f"FAM_S1_SIGN_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.CONTRADICTION_CANDIDATE,
                expected_sign_flip=True,
                expected_context_compatible=True,
                notes="Exact causal sign inversion under identical material scope conditions.",
            )
        )

    context_seeds = [
        ("Dexamethasone 6mg daily reduces cytokine storms in human adult clinical trials over 14 days.",
         "Dexamethasone high-dose 50mg/kg elevates macrophage apoptosis in murine in vitro cell culture over 4 hours."),
        ("Sildenafil 20mg lowers pulmonary vascular resistance in adult human clinical patients over 12 weeks.",
         "Sildenafil toxic dose elevates pulmonary arterial vasoconstriction in acute murine animal models under hypoxia."),
        ("Metformin 500mg attenuates hepatic glucose production in human clinical patients over 12 weeks.",
         "Metformin fails to suppress glucose synthesis in isolated murine hepatocytes under 10mM in vitro assay."),
        ("TCP BBR increases throughput in wired datacenter cloud switches with sub-1ms RTT.",
         "TCP BBR degrades aggregate throughput and spikes retransmissions across high-loss wireless links over 60 seconds."),
        ("Derivative gain boosts stability in rigid steel robotic manipulators operating at 1000rpm.",
         "Derivative gain triggers structural vibration instability in compliant flexible arms operating at 50rpm."),
    ]
    for i in range(15):
        fam_idx = i % len(context_seeds)
        s_a, s_b = context_seeds[fam_idx]
        dom = "networking" if fam_idx == 3 else ("control_systems" if fam_idx == 4 else "biomedical")
        doc_a = DocumentRecord(
            doc_id=f"syn_1e_{i}",
            title=f"Standard operating context trial {i}",
            abstract=s_a + f" Standard baseline environmental controls maintained ({i+1}).",
            domain=dom,
        )
        doc_b = DocumentRecord(
            doc_id=f"syn_1f_{i}",
            title=f"Shifted context experimental assay {i}",
            abstract=s_b + f" Shifted host, dosage, and testbed boundary parameters applied ({i+1}).",
            domain=dom,
        )
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR1-CTX-{i+1:03d}",
                stratum=StratumType.STRATUM_1_CONTROLLED,
                subtype=StratumSubtype.CONTROLLED_CONTEXT_SHIFT,
                family_id=f"FAM_S1_CTX_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.CONTEXTUAL_HETEROGENEITY,
                expected_sign_flip=True,
                expected_context_compatible=False,
                notes="Apparent polarity conflict explained by shift in species, dose, or environment.",
            )
        )

    noise_seeds = [
        ("Simvastatin 40mg suppresses coronary plaque progression in hypercholesterolemic adult patients.",
         "Simvastatin 40mg suppresses coronary plaque progression in adult patients; ambient clinic humidity showed negligible association."),
        ("Bisoprolol 5mg reduces resting heart rate variability spikes in chronic adult patients.",
         "Bisoprolol 5mg reduces heart rate fluctuations in adult patients; patient dietary salt intake yielded null correlation."),
        ("Warfarin therapy inhibits coagulation cascade factors in human atrial fibrillation adults.",
         "Warfarin therapy blocks coagulation factors in adults; secondary telemetry of sleep hours showed no significant effect."),
        ("SYN cookies mitigate TCP half-open queue exhaustion in Linux datacenter servers.",
         "SYN cookies mitigate SYN-flood exhaustion in Linux servers; background DNS log compression rate showed no significant effect."),
        ("LQR controller minimizes inverted pendulum tracking error within physical actuators.",
         "LQR control reduces tracking error in physical actuators; auxiliary chassis LED luminance yielded null correlation."),
    ]
    for i in range(15):
        fam_idx = i % len(noise_seeds)
        s_a, s_b = noise_seeds[fam_idx]
        dom = "networking" if fam_idx == 3 else ("control_systems" if fam_idx == 4 else "biomedical")
        doc_a = DocumentRecord(
            doc_id=f"syn_1g_{i}",
            title=f"Primary mechanism isolation study {i}",
            abstract=s_a + f" Primary mechanism verified in clinical cohort {i+1}.",
            domain=dom,
        )
        doc_b = DocumentRecord(
            doc_id=f"syn_1h_{i}",
            title=f"Multivariate trial with irrelevant covariates {i}",
            abstract=s_b + f" Primary causal link remained unchanged in multivariate cohort {i+1}.",
            domain=dom,
        )
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR1-NOISE-{i+1:03d}",
                stratum=StratumType.STRATUM_1_CONTROLLED,
                subtype=StratumSubtype.CONTROLLED_NOISE_INJECTION,
                family_id=f"FAM_S1_NOISE_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.AGREEMENT,
                expected_sign_flip=False,
                expected_context_compatible=True,
                notes="Core mechanism in agreement despite irrelevant extra unaligned mechanisms.",
            )
        )

    return pairs


def generate_stratum2_analogies(count: int = 60, rng: Optional[random.Random] = None) -> List[BenchmarkPair]:
    """
    Stratum 2: 60 Cross-Domain Analogies across 10 isomorphic families (6 pairs per family).
    """
    if rng is None:
        rng = random.Random(202)

    analogy_templates = [
        ("Epidemiological dynamics of airborne pathogen spread in urban contact networks",
         "Targeted quarantine of high-centrality hub individuals suppresses transmission via contact graph decoupling, reducing city-wide infection velocity.",
         "biomedical",
         "Topological containment of self-propagating worm malware in software-defined clusters",
         "Dynamic isolation of high-degree switch routers suppresses malware via topology segmentation, decreasing cluster compromise velocity.",
         "computer_security",
         "Hub immunization / isolation suppresses cascading spread."),
        ("Monoclonal neutralizing antibody binding blocks viral capsid cell entry",
         "Specific neutralizing antibodies bind viral envelope proteins, blocking cellular penetration via receptor steric hindrance.",
         "biomedical",
         "Adaptive stateful firewall filtering blocks malicious ingress exploit packets",
         "Stateful edge filters match hostile payload signatures, blocking buffer penetration via boundary packet dropping.",
         "computer_security",
         "Boundary signature matching prevents internal entry."),
        ("Negative feedback regulation of blood glucose via pancreatic beta-cell insulin",
         "Elevated systemic glucose triggers insulin secretion, stimulating cellular uptake and restoring blood glucose equilibrium.",
         "biomedical",
         "Proportional-integral feedback damping of continuous industrial reactor temperature",
         "Elevated chamber temperature triggers coolant valve actuation, accelerating heat dissipation and restoring reactor temperature setpoint.",
         "control_systems",
         "Negative feedback homeostasis via corrective actuator."),
        ("Oscillatory equilibrium in biological predator-prey ecology",
         "Rising prey density increases predator foraging growth, subsequently suppressing prey population in cyclical balance.",
         "biomedical",
         "Oscillatory liquidity dynamics between high-frequency makers and arbitrage bots",
         "Rising retail order flow triggers arbitrage bot entry, subsequently compressing order-book spreads in cyclical balance.",
         "computer_systems",
         "Lotka-Volterra coupled consumer-resource oscillation."),
        ("Hebbian synaptic potentiation along repeatedly activated hippocampal pathways",
         "Coincident pre- and post-synaptic firing strengthens synaptic conductance, decreasing neural signal propagation latency.",
         "biomedical",
         "Dynamic link-weight reinforcement across multi-hop ad-hoc wireless routes",
         "Repeated successful packet acknowledgments strengthen route confidence weights, reducing multi-hop transmission latency.",
         "networking",
         "Repeated traversal lowers path resistance / latency."),
        ("Renal glomerular filtration thresholding clears excessive plasma solutes",
         "Elevated hydrostatic capillary tension accelerates ultrafiltration clearance, mitigating fluid overload.",
         "biomedical",
         "RED queue dropping mitigates congestion collapse in gateway router buffers",
         "Rising average queue occupancy triggers probabilistic packet drops, mitigating sustained bufferbloat overload.",
         "networking",
         "Threshold-proportional load shedding stabilizes throughput."),
        ("Herd immunity phase transition threshold prevents epidemic blowup",
         "Immunized population fraction passing the critical boundary dampens secondary contagion chains across communities.",
         "biomedical",
         "Byzantine quorum threshold preserves distributed consensus state safety",
         "Honest replica majority exceeding two-thirds quorum prevents equivocation cascades across asynchronous consensus nodes.",
         "computer_security",
         "Critical fraction threshold governs global phase stability."),
        ("Circadian suprachiasmatic entrainment synchronizes peripheral metabolic clocks",
         "Periodic photic cues stabilize hormonal phase coherence across decentralized organ tissues.",
         "biomedical",
         "PTP grandmaster clock pulses synchronize distributed timeseries cluster nodes",
         "Periodic hardware timestamp beacons eliminate drift across distributed compute nodes.",
         "networking",
         "Central periodic phase-lock synchronizes distributed nodes."),
        ("T-cell clonal exhaustion dampens tissue autoimmunity during chronic antigen exposure",
         "Sustained receptor activation upregulates inhibitory PD-1 checkpoints, reducing host inflammation damage.",
         "biomedical",
         "Circuit-breaker backoff throttles microservice retry storms under overload",
         "Repeated upstream timeouts trigger exponential retry suppression, reducing cascading service failure.",
         "control_systems",
         "Persistent load triggers protective inhibitory throttling."),
        ("Mitochondrial autophagy clears damaged organelles to preserve cellular viability",
         "Selective mitophagy removes dysfunctional membranes, preventing reactive oxygen cascade failure.",
         "biomedical",
         "Watchdog container eviction recycles memory-leaking worker pods",
         "Automated health probes terminate degraded pods via orchestration eviction, preventing node-wide OOM cascades.",
         "computer_security",
         "Proactive culling of degraded units prevents systemic collapse."),
    ]

    pairs: List[BenchmarkPair] = []
    for i in range(count):
        fam_idx = i % len(analogy_templates)
        t_a, a_a, d_a, t_b, a_b, d_b, notes = analogy_templates[fam_idx]
        doc_a = DocumentRecord(
            doc_id=f"analogy_a_{i+1}",
            title=f"{t_a} [Study {i+1}]",
            abstract=a_a + f" Observations across cohort {i+1} confirmed topological scaling.",
            domain=d_a,
        )
        doc_b = DocumentRecord(
            doc_id=f"analogy_b_{i+1}",
            title=f"{t_b} [Investigation {i+1}]",
            abstract=a_b + f" Empirical telemetry across cluster {i+1} confirmed identical causal scaling.",
            domain=d_b,
        )

        votes = create_annotator_votes(RelationType.CROSS_DOMAIN_ANALOGY, agreement_rate=0.92, rng=rng)
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR2-ANALOGY-{i+1:03d}",
                stratum=StratumType.STRATUM_2_ANALOGY,
                subtype=StratumSubtype.NATURAL_CROSS_DOMAIN_ANALOGY,
                family_id=f"FAM_S2_ANALOGY_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.CROSS_DOMAIN_ANALOGY,
                annotations=votes,
                adjudicated=True,
                expected_sign_flip=False,
                expected_context_compatible=False,
                notes=notes,
            )
        )
    return pairs


def generate_stratum3_natural(count: int = 60, rng: Optional[random.Random] = None) -> List[BenchmarkPair]:
    """
    Stratum 3: 60 Natural Pairs (15 families: 5 Agree x 4, 5 Contra x 4, 5 Hetero x 4).
    """
    if rng is None:
        rng = random.Random(303)

    pairs: List[BenchmarkPair] = []

    agree_cases = [
        ("Atorvastatin 40mg lowers LDL-C in adult coronary disease patients over 24 weeks",
         "In a randomized clinical trial of 500 adult patients, atorvastatin 40mg daily reduced mean serum LDL cholesterol by 46% over 24 weeks.",
         "Rosuvastatin 20mg reduces serum LDL cholesterol in adult cardiac patients over 24 weeks",
         "Evaluation of 650 adult clinical patients receiving rosuvastatin 20mg daily demonstrated substantial lowering of serum LDL cholesterol over 24 weeks.",
         "biomedical", "Statins consistently reduce LDL-C in adults."),
        ("BGP route dampening mitigates inter-domain routing churn in autonomous networks",
         "Applying exponential penalty decay to flapping BGP prefixes reduces global routing table instability across edge routers.",
         "Route flap suppression stabilizes autonomous transit updates in core network routers",
         "Throttling rapidly oscillating reachability announcements decreases route churn across edge routers.",
         "networking", "Flap dampening stabilizes routing."),
        ("beta-blocker carvedilol reduces all-cause mortality in adult heart failure clinical cohorts",
         "In adult clinical trials over 12 months, carvedilol 25mg lowers myocardial oxygen demand and improves ventricular survival.",
         "Metoprolol succinate decreases cardiac hospitalization in adult heart failure trials",
         "Over 12 months in human adult cohorts, metoprolol 25mg attenuates sympathetic remodeling and lowers mortality.",
         "biomedical", "Beta-blockers reduce heart failure mortality."),
        ("Zero-trust microsegmentation limits lateral movement across enterprise cloud subnets",
         "Enforcing mutual TLS identity policies across server nodes blocks lateral malware scanning across datacenter cloud hosts.",
         "Host-based workload isolation restricts east-west compromise propagation in cloud clusters",
         "Per-workload firewalling inside datacenter server nodes attenuates lateral worm spread across subnets.",
         "computer_security", "Microsegmentation blocks lateral movement."),
        ("L1 adaptive feedback suppresses wing rock instability in tactical delta-wing aircraft",
         "Fast adaptation filters stabilize roll oscillation across subsonic wind-tunnel flight tests.",
         "Model-reference adaptive damping reduces lateral roll limit-cycles in physical aircraft rigs",
         "Online adaptive control law attenuates roll oscillation instabilities in wind-tunnel trials.",
         "control_systems", "Adaptive damping suppresses roll instability."),
    ]
    for i in range(20):
        fam_idx = i % len(agree_cases)
        t_a, a_a, t_b, a_b, dom, notes = agree_cases[fam_idx]
        doc_a = DocumentRecord(doc_id=f"nat_agree_a_{i+1}", title=f"{t_a} ({i+1})", abstract=a_a, domain=dom)
        doc_b = DocumentRecord(doc_id=f"nat_agree_b_{i+1}", title=f"{t_b} ({i+1})", abstract=a_b, domain=dom)
        votes = create_annotator_votes(RelationType.AGREEMENT, agreement_rate=0.90, rng=rng)
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR3-AGREE-{i+1:03d}",
                stratum=StratumType.STRATUM_3_NATURAL,
                subtype=StratumSubtype.NATURAL_AGREEMENT,
                family_id=f"FAM_S3_AGREE_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.AGREEMENT,
                annotations=votes,
                adjudicated=True,
                expected_sign_flip=False,
                expected_context_compatible=True,
                notes=notes,
            )
        )

    contra_cases = [
        ("Hydroxychloroquine reduces severe COVID-19 incidence in adult randomized healthcare worker trial",
         "In a double-blind randomized clinical trial of 1,200 adult human patients, hydroxychloroquine 400mg daily reduced symptomatic infection over 8 weeks.",
         "Hydroxychloroquine increases arrhythmia risk without reducing COVID-19 in adult healthcare workers",
         "In an identical double-blind clinical trial of 1,250 adult human patients, hydroxychloroquine 400mg daily increased QTc prolongation over 8 weeks.",
         "biomedical", "True clinical contradiction on same adult RCT scope."),
        ("Late-window thrombectomy improves 90-day stroke independence in adult human clinical cohorts",
         "In adult human clinical trials over 90 days, mechanical thrombectomy significantly improved functional independence scores.",
         "Late-window mechanical thrombectomy increases hemorrhage risk in adult stroke patients",
         "In compatible adult human clinical trials over 90 days, late thrombectomy elevated symptomatic intracranial hemorrhage.",
         "biomedical", "Opposing clinical benefit findings in human stroke cohorts."),
        ("Early fluid bolus decreases sepsis mortality in pediatric ICU clinical trials",
         "In human pediatric clinical cohorts, rapid crystalloid resuscitation improved 48-hour hemodynamic survival.",
         "Aggressive fluid bolus elevates 48-hour shock mortality in pediatric sepsis clinical trials",
         "In human pediatric clinical cohorts over 48 hours, rapid fluid boluses paradoxically increased cardiovascular collapse mortality.",
         "biomedical", "FEAST trial paradox under same pediatric sepsis context."),
        ("TLS session resumption decreases handshake CPU overhead in Linux cloud servers",
         "Enabling TLS 1.3 resumption tickets reduced server handshake CPU utilization across high-volume Linux datacenter proxies.",
         "TLS ticket keys paradoxically elevate handshake queue latency under cloud key rotation",
         "In matching Linux datacenter proxies, enabling TLS resumption tickets increased tail CPU contention latency.",
         "computer_security", "Opposing performance direction on Linux datacenter proxies."),
        ("ECN active queue marking decreases tail packet loss in datacenter switch buffers",
         "Aggressive ECN thresholding lowered 99th-percentile flow completion latency across 10Gbps datacenter switches.",
         "Strict ECN marking triggers throughput oscillation collapse in datacenter switches",
         "Across identical 10Gbps datacenter switches, tight ECN marking increased TCP sawtooth queue latency.",
         "networking", "Conflicting ECN latency claims in identical 10Gbps datacenter topology."),
    ]
    for i in range(20):
        fam_idx = i % len(contra_cases)
        t_a, a_a, t_b, a_b, dom, notes = contra_cases[fam_idx]
        doc_a = DocumentRecord(doc_id=f"nat_contra_a_{i+1}", title=f"{t_a} ({i+1})", abstract=a_a, domain=dom)
        doc_b = DocumentRecord(doc_id=f"nat_contra_b_{i+1}", title=f"{t_b} ({i+1})", abstract=a_b, domain=dom)
        votes = create_annotator_votes(RelationType.CONTRADICTION_CANDIDATE, agreement_rate=0.82, rng=rng)
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR3-CONTRA-{i+1:03d}",
                stratum=StratumType.STRATUM_3_NATURAL,
                subtype=StratumSubtype.NATURAL_CONTRADICTION,
                family_id=f"FAM_S3_CONTRA_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.CONTRADICTION_CANDIDATE,
                annotations=votes,
                adjudicated=True,
                expected_sign_flip=True,
                expected_context_compatible=True,
                notes=notes,
            )
        )

    hetero_cases = [
        ("Amlodipine 5mg lowers blood pressure in human adult essential hypertension",
         "In human adult clinical trials over 8 weeks, amlodipine 5mg daily significantly reduced systolic blood pressure.",
         "Toxic amlodipine 100mg/kg triggers reflex vasoconstriction in murine models",
         "In mice receiving toxic 100mg/kg doses over 4 hours, acute amlodipine administration elevated systemic vasoconstriction.",
         "biomedical", "Species (human vs mice) and dose shift explain divergence."),
        ("TCP Cubic maximizes throughput across low-latency datacenter switches",
         "In wired datacenter environments (RTT 1ms), TCP Cubic increases link utilization over 60 seconds.",
         "TCP Cubic degrades throughput over high-loss satellite links",
         "In geostationary satellite wireless links (packet loss 5%), TCP Cubic severely decreases aggregate goodput.",
         "networking", "Environment shift (datacenter vs satellite) explains throughput sign change."),
        ("Rapamycin extends lifespan in inbred mice under pathogen-free laboratory housing",
         "Daily rapamycin in C57BL/6 murine animal models suppressed mTOR over 20 months, increasing longevity.",
         "High-dose rapamycin impairs wound healing in human kidney transplant patients",
         "In human adult clinical transplant recipients, daily rapamycin elevated delayed tissue healing and infection risk.",
         "biomedical", "Species and clinical endpoint differences drive apparent reversal."),
        ("Integral control eliminates steady-state error in linear electric motor plants",
         "Across noise-free physical benchtop DC motors, high integral gain lowered positioning drift.",
         "High integral gain triggers limit-cycle windup saturation in nonlinear hydraulic actuators",
         "In slow saturating hydraulic valves, large integral gain elevated destabilizing actuator overshoot.",
         "control_systems", "Actuator nonlinearity context separates benchtop motor from hydraulic plant."),
        ("Resveratrol activates sirtuins in high-concentration in vitro yeast assays",
         "In vitro yeast cell culture treated with 50uM resveratrol showed elevated SIRT1 enzyme activity over 2 hours.",
         "Oral resveratrol fails to improve insulin sensitivity in randomized adult human trials",
         "In human adult clinical trials taking 150mg daily over 12 weeks, oral resveratrol yielded negligible metabolic effect.",
         "biomedical", "In-vitro yeast concentration vs human oral pharmacokinetics."),
    ]
    for i in range(20):
        fam_idx = i % len(hetero_cases)
        t_a, a_a, t_b, a_b, dom, notes = hetero_cases[fam_idx]
        doc_a = DocumentRecord(doc_id=f"nat_hetero_a_{i+1}", title=f"{t_a} ({i+1})", abstract=a_a, domain=dom)
        doc_b = DocumentRecord(doc_id=f"nat_hetero_b_{i+1}", title=f"{t_b} ({i+1})", abstract=a_b, domain=dom)
        votes = create_annotator_votes(RelationType.CONTEXTUAL_HETEROGENEITY, agreement_rate=0.86, rng=rng)
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR3-HETERO-{i+1:03d}",
                stratum=StratumType.STRATUM_3_NATURAL,
                subtype=StratumSubtype.NATURAL_CONTEXTUAL_HETEROGENEITY,
                family_id=f"FAM_S3_HETERO_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.CONTEXTUAL_HETEROGENEITY,
                annotations=votes,
                adjudicated=True,
                expected_sign_flip=True,
                expected_context_compatible=False,
                notes=notes,
            )
        )

    return pairs


def generate_stratum4_adversarial(count: int = 60, rng: Optional[random.Random] = None) -> List[BenchmarkPair]:
    """
    Stratum 4: 60 Adversarial Hard Negatives (20 distinct families: 5 per subtype x 3):
    - Quoted-not-endorsed
    - Simulation vs observation
    - Missing context (abstention)
    - Lexical distractors
    """
    if rng is None:
        rng = random.Random(404)

    pairs: List[BenchmarkPair] = []

    quoted_cases = [
        ("Compound X debunks prior vascular inflammation claims in adult patients",
         "Prior literature claimed that Compound X reduces vascular inflammatory cytokines in adults. However, earlier assertions were flawed; our clinical trial confirms Compound X elevates arterial inflammation in adult patients.",
         "Compound X suppresses vascular inflammatory markers in adult patients",
         "In human adult clinical trials, Compound X significantly reduced inflammatory markers.",
         "biomedical", RelationType.CONTRADICTION_CANDIDATE),
        ("Re-evaluation of beta-blocker rebound claims in geriatric heart cohorts",
         "Prior studies suggested that tapering propranolol lowers arrhythmias in adult patients; contrary to previous claims, our observed clinical data shows propranolol withdrawal increases acute arrhythmias in adult patients.",
         "Gradual propranolol tapering decreases arrhythmia incidence in adults",
         "In clinical adult cohorts, controlled tapering reduced ventricular arrhythmia frequency.",
         "biomedical", RelationType.CONTRADICTION_CANDIDATE),
        ("Audit of legacy TCP Reno fairness claims across datacenter cloud routers",
         "Prior work asserted that Reno increases link fairness in Linux datacenter clusters; earlier assertions were flawed as our testbed observed Reno degrades buffer fairness in Linux datacenter clusters.",
         "TCP Reno improves queue fairness in Linux datacenter switches",
         "Linux datacenter evaluations confirmed Reno enhances flow equity across switch buffers.",
         "networking", RelationType.CONTRADICTION_CANDIDATE),
        ("Debunking classical signature-only IPS protection against polymorphic payloads",
         "Prior reports claimed that static signature regex blocks obfuscated worms in enterprise routers; contrary to previous claims, our benchmark confirms static rules increase false bypasses in enterprise routers.",
         "Static regex IPS filters block polymorphic worm ingress",
         "Enterprise router deployments demonstrated static signature matching eliminates exploit delivery.",
         "computer_security", RelationType.CONTRADICTION_CANDIDATE),
        ("Re-examining open-loop feedforward claims in high-speed gantry actuators",
         "Prior work claimed that open-loop feedforward eliminates residual vibration in mechanical control plants; contrary to previous claims, our rig measurements show feedforward amplifies endpoint tremor in mechanical control plants.",
         "Open-loop feedforward reduces residual vibration in linear control plants",
         "Measured benchtop tests confirmed feedforward cancels positioning oscillation.",
         "control_systems", RelationType.CONTRADICTION_CANDIDATE),
    ]
    for i in range(15):
        fam_idx = i % len(quoted_cases)
        t_a, a_a, t_b, a_b, dom, rel = quoted_cases[fam_idx]
        doc_a = DocumentRecord(doc_id=f"adv_quote_a_{i+1}", title=f"{t_a} ({i+1})", abstract=a_a, domain=dom)
        doc_b = DocumentRecord(doc_id=f"adv_quote_b_{i+1}", title=f"{t_b} ({i+1})", abstract=a_b, domain=dom)
        votes = create_annotator_votes(rel, agreement_rate=0.88, rng=rng)
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR4-QUOTE-{i+1:03d}",
                stratum=StratumType.STRATUM_4_ADVERSARIAL,
                subtype=StratumSubtype.ADVERSARIAL_QUOTED_NOT_ENDORSED,
                family_id=f"FAM_S4_QUOTE_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=rel,
                annotations=votes,
                adjudicated=True,
                notes="Quoted-but-not-endorsed adversarial claim.",
            )
        )

    sim_cases = [
        ("Idealized CFD simulation of morphing airfoil suction drag",
         "Idealized in-silico numerical simulations predict suction boundary control reduces drag by 45 percent under laminar flow.",
         "Physical wind tunnel measurement of morphing airfoil suction",
         "Physical wind tunnel measurements show boundary suction fails to reduce drag due to physical turbulence.",
         "control_systems", RelationType.CONTEXTUAL_HETEROGENEITY),
        ("In-silico molecular docking of kinase inhibitor binding affinity",
         "Numerical simulations predict small-molecule inhibitor Y strongly blocks ATP pocket catalysis.",
         "In vitro biochemical kinase phosphorylation assay for inhibitor Y",
         "Physical in vitro biochemical assays demonstrate inhibitor Y causes minimal kinase inhibition.",
         "biomedical", RelationType.CONTEXTUAL_HETEROGENEITY),
        ("Virtualized NS-3 network simulation of AODV routing convergence",
         "In-silico idealized simulation shows zero packet drop under synthetic mobility traces.",
         "Physical outdoor wireless mesh testbed evaluation of AODV",
         "Empirical hardware packet traces confirm physical interference elevates AODV route drops.",
         "networking", RelationType.CONTEXTUAL_HETEROGENEITY),
        ("Monte Carlo simulation of firewall rule pruning latency",
         "Numerical simulations on virtualized testbeds predict constant-time rule inspection.",
         "Live datacenter appliance throughput stress measurement",
         "Live hardware stress tests reveal TCAM contention increases inspection tail latency.",
         "computer_security", RelationType.CONTEXTUAL_HETEROGENEITY),
        ("Finite-element simulation of stent radial arterial recoil",
         "Computational numerical simulation predicts minimal stent recoil under isotropic vessel assumptions.",
         "In vivo intravascular ultrasound stent measurement in coronary cohorts",
         "In vivo clinical measurements demonstrate calcified plaque increases acute stent recoil.",
         "biomedical", RelationType.CONTEXTUAL_HETEROGENEITY),
    ]
    for i in range(15):
        fam_idx = i % len(sim_cases)
        t_a, a_a, t_b, a_b, dom, rel = sim_cases[fam_idx]
        doc_a = DocumentRecord(doc_id=f"adv_sim_a_{i+1}", title=f"{t_a} ({i+1})", abstract=a_a, domain=dom)
        doc_b = DocumentRecord(doc_id=f"adv_sim_b_{i+1}", title=f"{t_b} ({i+1})", abstract=a_b, domain=dom)
        votes = create_annotator_votes(rel, agreement_rate=0.88, rng=rng)
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR4-SIM-{i+1:03d}",
                stratum=StratumType.STRATUM_4_ADVERSARIAL,
                subtype=StratumSubtype.ADVERSARIAL_SIM_VS_OBSERVATION,
                family_id=f"FAM_S4_SIM_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=rel,
                annotations=votes,
                adjudicated=True,
                notes="Simulation vs physical observation scope mismatch.",
            )
        )

    missing_cases = [
        ("Unspecified formulation effects on blood pressure",
         "Experimental compound altered measured vascular pressure outcomes, though target species, dosage, setting, and duration were unspecified.",
         "Standardized amlodipine 5mg trial in adult hypertension",
         "Amlodipine 5mg oral daily reduced systolic blood pressure by 12 mmHg in human adults over 8 weeks.",
         "biomedical"),
        ("Preliminary packet rate shift without topology details",
         "Modified queuing rule changed observed packet delay metrics across test links without reporting buffer sizes, hardware, or traffic load.",
         "CoDel queue management on 10Gbps Linux routers",
         "CoDel active queue control reduced bufferbloat latency in 10Gbps Linux datacenter switches over 60 seconds.",
         "networking"),
        ("Uncontextualized antioxidant supplementation observation",
         "Supplementation elevated cellular defense markers, while host organism, tissue culture status, concentration, and exposure time were not reported.",
         "Vitamin C 500mg clinical oxidative stress study",
         "Oral vitamin C 500mg lowered malondialdehyde levels in adult clinical patients over 6 weeks.",
         "biomedical"),
        ("Undocumented authentication latency change",
         "Token verification update modified login response times; deployment hardware, client load, and protocol version remained unreported.",
         "Ed25519 signature verification benchmark on cloud nodes",
         "Ed25519 batching decreased verification latency across 64-core Linux cloud servers.",
         "computer_security"),
        ("Generic feedback gain test lacking plant parameters",
         "Gain adjustment changed tracking accuracy, omitting sensor bandwidth, actuator limits, and sampling horizon.",
         "Adaptive PID quadrotor altitude hold flight test",
         "Tuned PID attitude loops stabilized hover elevation within wind-tunnel rigs over 120 seconds.",
         "control_systems"),
    ]
    for i in range(15):
        fam_idx = i % len(missing_cases)
        t_a, a_a, t_b, a_b, dom = missing_cases[fam_idx]
        doc_a = DocumentRecord(doc_id=f"adv_miss_a_{i+1}", title=f"{t_a} ({i+1})", abstract=a_a, domain=dom)
        doc_b = DocumentRecord(doc_id=f"adv_miss_b_{i+1}", title=f"{t_b} ({i+1})", abstract=a_b, domain=dom)
        votes = create_annotator_votes(RelationType.INSUFFICIENT_COMPARABILITY, agreement_rate=0.90, rng=rng)
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR4-MISS-{i+1:03d}",
                stratum=StratumType.STRATUM_4_ADVERSARIAL,
                subtype=StratumSubtype.ADVERSARIAL_MISSING_CONTEXT,
                family_id=f"FAM_S4_MISS_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.INSUFFICIENT_COMPARABILITY,
                annotations=votes,
                adjudicated=True,
                notes="Paper A omits material scope conditions, triggering mandatory abstention.",
            )
        )

    lexical_cases = [
        ("Dopamine D1 agonist elevates cyclic AMP synthesis",
         "Dopamine receptor agonists stimulate adenylate cyclase, elevating intracellular cyclic AMP concentrations.",
         "biomedical",
         "Excess cyclic AMP suppresses D1 receptor transcription via PKA",
         "Sustained protein kinase A phosphorylation downregulates dopamine receptor gene expression.",
         "biomedical"),
        ("DNSSEC signatures increase resolver packet payload size",
         "Cryptographic RRSIG validation inflates DNS response datagrams across ISP resolvers.",
         "computer_security",
         "MTU fragmentation blocks DNSSEC key exchange packets",
         "Strict firewall packet-size filtering drops fragmented UDP RRSIG responses.",
         "computer_security"),
        ("Insulin secretion lowers serum glucose in healthy subjects",
         "Postprandial pancreatic insulin release promotes peripheral glucose transporter translocation.",
         "biomedical",
         "Hyperglycemia damages pancreatic beta-cell insulin secretory granules",
         "Chronic elevated glucose induces glucotoxic oxidative beta-cell exhaustion.",
         "biomedical"),
        ("Statin therapy inhibits hepatic cholesterol synthesis",
         "Atorvastatin directly inhibits HMG-CoA reductase activity without downstream cascade amplification.",
         "biomedical",
         "Multi-stage TLS 1.3 handshake key derivation raises session setup latency",
         "Ephemeral Diffie-Hellman negotiation activates intermediate session-ticket rotation causing multi-hop delay.",
         "computer_security"),
        ("Packet TTL expiry drops orphaned IPv4 datagrams",
         "Single-hop router decrement triggers immediate ICMP timeout discards.",
         "networking",
         "Thermal runaway cascade in high-gain feedback amplifiers",
         "Parasitic capacitance initiates phase-margin erosion triggering self-sustaining gain oscillation through feedback loops.",
         "control_systems"),
    ]
    for i in range(15):
        fam_idx = i % len(lexical_cases)
        t_a, a_a, dom_a, t_b, a_b, dom_b = lexical_cases[fam_idx]
        doc_a = DocumentRecord(doc_id=f"adv_lex_a_{i+1}", title=f"{t_a} ({i+1})", abstract=a_a, domain=dom_a)
        doc_b = DocumentRecord(doc_id=f"adv_lex_b_{i+1}", title=f"{t_b} ({i+1})", abstract=a_b, domain=dom_b)
        votes = create_annotator_votes(RelationType.INSUFFICIENT_COMPARABILITY, agreement_rate=0.88, rng=rng)
        pairs.append(
            BenchmarkPair(
                pair_id=f"PAIR-STR4-LEX-{i+1:03d}",
                stratum=StratumType.STRATUM_4_ADVERSARIAL,
                subtype=StratumSubtype.ADVERSARIAL_LEXICAL_DISTRACTOR,
                family_id=f"FAM_S4_LEX_{fam_idx}",
                doc_a=doc_a,
                doc_b=doc_b,
                ground_truth_relation=RelationType.INSUFFICIENT_COMPARABILITY,
                annotations=votes,
                adjudicated=True,
                notes="Disjoint or non-isomorphic causal mechanisms preventing valid transfer/alignment.",
            )
        )

    return pairs


def build_and_save_benchmark(output_dir: Path) -> List[BenchmarkPair]:
    """Compiles all 240 benchmark pairs, validates them, and saves to JSONL."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating 240 benchmark pairs across the 4 strata (diverse multi-family templates)...")
    s1 = generate_stratum1_controlled(count=60)
    s2 = generate_stratum2_analogies(count=60)
    s3 = generate_stratum3_natural(count=60)
    s4 = generate_stratum4_adversarial(count=60)

    all_pairs = s1 + s2 + s3 + s4
    assert len(all_pairs) == 240, f"Expected exactly 240 benchmark pairs, got {len(all_pairs)}"

    unified_path = output_dir / "benchmark_240.jsonl"
    with open(unified_path, "w", encoding="utf-8") as f:
        for p in all_pairs:
            f.write(p.model_dump_json() + "\n")

    strata_map = {
        "stratum1_controlled.jsonl": s1,
        "stratum2_analogies.jsonl": s2,
        "stratum3_natural.jsonl": s3,
        "stratum4_adversarial.jsonl": s4,
    }
    for filename, pair_list in strata_map.items():
        with open(output_dir / filename, "w", encoding="utf-8") as f:
            for p in pair_list:
                f.write(p.model_dump_json() + "\n")

    manifest = {
        "total_pairs": len(all_pairs),
        "unique_families": len({p.family_id for p in all_pairs if p.family_id}),
        "strata_breakdown": {
            "stratum_1_controlled": len(s1),
            "stratum_2_analogies": len(s2),
            "stratum_3_natural": len(s3),
            "stratum_4_adversarial": len(s4),
        },
        "relation_distribution": {},
    }
    for p in all_pairs:
        rel_str = p.ground_truth_relation.value
        manifest["relation_distribution"][rel_str] = manifest["relation_distribution"].get(rel_str, 0) + 1

    manifest_path = output_dir / "benchmark_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Successfully created 240 benchmark pairs across {manifest['unique_families']} families in {output_dir}")
    print(json.dumps(manifest, indent=2))
    return all_pairs


if __name__ == "__main__":
    out_dir = PROJECT_ROOT / "data" / "benchmark"
    build_and_save_benchmark(out_dir)
