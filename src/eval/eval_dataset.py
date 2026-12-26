"""Evaluation dataset (golden set).

60 questions over 60 papers. The papers are a random sample of the corpus in
data/chunks.jsonl: `random.Random(20261226).sample(sorted(paper_ids), 60)`.
Each question is synthetic, written from one paper's title and abstract.

- "named" (30): the question uses the paper's own method name or key terms.
- "described" (30): the question avoids the method name and paraphrases.

RAGAS uses `reference` for context_recall and context_precision; the retrieval
benchmark uses `paper_id`. If the corpus changes, refresh this set.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class EvalItem:
    paper_id: str
    style: Literal["named", "described"]
    question: str
    reference: str


EVAL_SET: list[EvalItem] = [
    EvalItem(
        "2605.23243",
        "named",
        "How do frontier LLMs perform on white-box detection with VulnLLM-R and "
        "on black-box web application security testing?",
        "Every frontier model has a 10-50% false positive rate in white-box "
        "detection. In black-box testing they cover only 4-8% of the ground-truth "
        "vulnerabilities, rising to 10-19% with external security tools. A "
        "domain-specialized defense model reaches the highest precision (0.904) "
        "and the lowest false positive rate (9.7%).",
    ),
    EvalItem(
        "2605.23170",
        "named",
        "What does Context Rot Evaluation (CRE) show about task position in long "
        "contexts?",
        "CRE varies task position, filler content and context length. Accuracy "
        "can drop sharply when the target task moves from the end to the middle, "
        "and the drop grows with context length for vulnerable models; "
        "MiMo-v2-Flash drops 88 percentage points at 64K. Newer releases show "
        "smaller drops.",
    ),
    EvalItem(
        "2605.23797",
        "named",
        "How does debiased negative mining improve out-of-distribution detection "
        "with vision-language models?",
        "It corrects the sampling bias of negative labels by indirectly "
        "approximating the distribution of negative labels, which addresses false "
        "negatives. It can be carried out as Monte-Carlo sampling based on "
        "in-distribution labels and unlabeled wild corpus data.",
    ),
    EvalItem(
        "2605.23473",
        "named",
        "How does DSEBO choose the subspace dimension in Bayesian optimization?",
        "DSEBO starts with a low dimension and switches to a higher subspace when "
        "solutions in the current one show preliminary convergence. The next "
        "dimension is set from the quality of solutions in different subspaces, "
        "and queried solutions are shared with the new subspace for better "
        "initialization.",
    ),
    EvalItem(
        "2605.27436",
        "named",
        "What did the RE-TRIANGLE reproducibility study confirm and fail to "
        "reproduce?",
        "It confirmed that TRIANGLE beats pairwise baselines in zero-shot "
        "settings, with Recall@1 gains of up to 8.7 points, although benefits "
        "depend on the domain. It failed to reproduce the learning-from-scratch "
        "results and attributes this to instability when geometric alignment is "
        "optimized jointly with the Data-Text Matching loss.",
    ),
    EvalItem(
        "2605.23712",
        "named",
        "How does the operator learning framework with a language model "
        "architecture reconstruct flow fields from sparse measurements?",
        "It treats reconstruction as a mesh-free sequence-to-sequence task in "
        "which sparse measurements are the context and unobserved locations are "
        "the queries. It reaches competitive accuracy on four benchmark datasets "
        "even with less than 10% of the data observed.",
    ),
    EvalItem(
        "2605.23118",
        "named",
        "What is the Verified Tracking paradigm for lesion tracking in serial CT "
        "scans?",
        "A clinician verifies a prompt proposed by registration, and the model "
        "uses it together with the lesion's baseline appearance to resolve "
        "segmentation ambiguities. It combines early spatial prompt fusion with "
        "latent temporal difference weighting.",
    ),
    EvalItem(
        "2605.23311",
        "named",
        "What does DART mean by semantic recoverability in structured tool "
        "agents?",
        "It is the question of whether a local restore remains semantically valid "
        "after downstream work has been committed. DART localizes the failed "
        "instance, certifies recoverable boundaries, aligns checkpoints to them, "
        "and selects a restore point that preserves committed downstream work, or "
        "blocks the rollback.",
    ),
    EvalItem(
        "2605.23157",
        "named",
        "How does jailbreak vulnerability of frontier MLLMs differ between US "
        "English and Mexican Spanish?",
        "Language does not scale vulnerability uniformly. Linguistic framing "
        "attacks such as role-play become much less effective under Spanish "
        "prompting, while visually explicit multimodal attacks become more "
        "effective, so safety rankings are not preserved across languages.",
    ),
    EvalItem(
        "2605.23650",
        "named",
        "What feedback does the learner receive in episodic kernel MDPs with "
        "preferential feedback, and what regret is proven?",
        "In each episode the learner deploys two policies from a common start "
        "state and receives one binary label saying which trajectory is "
        "preferred, modeled by a Bradley-Terry-Luce link on the difference of "
        "cumulative rewards. The regret bounds hold with high probability and are "
        "sublinear in the number of episodes.",
    ),
    EvalItem(
        "2608.05155",
        "named",
        "What is neutral collapse in RoBERTa sentiment analysis of political "
        "news?",
        "RoBERTa classifies 70% of the articles as neutral, which flattens "
        "politically rich content into an uninformative category. 23% of the "
        "neutral-classified articles have negative probability scores above 0.30.",
    ),
    EvalItem(
        "2605.23074",
        "named",
        "How does PathCal control reflection markers during reasoning?",
        "PathCal is a training-free controller that adjusts the strength of a "
        "fixed continuation bias using the instantaneous competition among "
        "continuation, revision and alternative-opening markers. It applies "
        "finite logit adjustments without extra model forward passes.",
    ),
    EvalItem(
        "2608.00003",
        "named",
        "Which mechanisms prevent model collapse in AutoFOAM's self-training?",
        "AutoFOAM uses three anti-collapse streams: retry context augmented with "
        "RAG, surgical dictionary-level patching, and prompt-diversity "
        "paraphrasing.",
    ),
    EvalItem(
        "2605.23892",
        "named",
        "How do inter-frame and intra-frame token selection speed up visual "
        "geometry transformers?",
        "They limit the key/value tokens each query interacts with in global "
        "attention. Inter-frame selection keeps frames with a diversity-based "
        "strategy, and intra-frame selection drops redundant tokens in a "
        "layer-aware way guided by attention entropy. This accelerates the models "
        "by over 85% for scenes with 500 images.",
    ),
    EvalItem(
        "2605.23726",
        "named",
        "What sampling bounds are proven for l2 and l1 regularized classification "
        "losses?",
        "For classification with Lipschitz continuous losses, the paper proves "
        "upper and lower bounds of k^2/eps^2 for l2/k regularization and k/eps^2 "
        "for l1/k regularization, using simple uniform or norm sampling. This "
        "improves over earlier cubic sensitivity sampling bounds.",
    ),
    EvalItem(
        "2605.23854",
        "named",
        "How can spectral ranking under the Bradley-Terry-Luce model be protected "
        "against a semi-random adversary?",
        "By reweighting the observed edges to counteract the adversary and "
        "restore the spectral gap, which recovers asymptotic performance close to "
        "that of uniformly sampled graphs. The unweighted spectral method depends "
        "heavily on the spectral properties of the graph.",
    ),
    EvalItem(
        "2104.09864",
        "named",
        "How does Rotary Position Embedding (RoPE) encode position?",
        "RoPE encodes the absolute position with a rotation matrix and at the "
        "same time brings explicit relative position dependency into "
        "self-attention. It allows flexible sequence length and inter-token "
        "dependency that decays with relative distance.",
    ),
    EvalItem(
        "2605.23753",
        "named",
        "What makes SeedER cheaper than processing a whole knowledge graph with a "
        "GNN?",
        "SeedER uses Graph Transformers and reinforcement learning to seed and "
        "expand retrieval instead of processing the whole graph. It needs much "
        "less memory and computation and can run on a CPU at inference time as a "
        "first-stage retriever.",
    ),
    EvalItem(
        "2606.07552",
        "named",
        "What happened to the winner distribution when I-Ching or Tarot "
        "reflection was injected in the Warring States Diplomacy variant?",
        "The winner distribution differed sharply across conditions. Yan mostly "
        "won in the control condition, I-Ching led to Yan and Chu co-dominance "
        "with Qin suppressed, and Tarot favored Qin. The injected framework did "
        "not change the agent's risk posture in isolation.",
    ),
    EvalItem(
        "2605.23163",
        "named",
        "How does Fast-dDrive combine diffusion with causal ordering?",
        "Fast-dDrive is a block-diffusion model that refines bidirectionally "
        "within semantic units while enforcing strict causal ordering across "
        "them. It freezes structural tokens into a section scaffold and uses "
        "Scaffold Speculative Decoding for higher throughput.",
    ),
    EvalItem(
        "2606.00084",
        "named",
        "What does SentimentLens do with textual sentiment and numerical ratings "
        "of hotels?",
        "It reconciles textual sentiment with numerical ratings to find latent "
        "operational conflicts, structural inconsistencies in service quality and "
        "high-impact improvement opportunities. It is based on aspect-based "
        "sentiment analysis and was applied to over 10,000 hotel reviews.",
    ),
    EvalItem(
        "2605.23258",
        "named",
        "What are the three token routes in VECTOR for KV cache compression?",
        "Retention, approximation and eviction. VECTOR combines an importance "
        "signal from the base scorer with a reconstructability signal from an "
        "offline-calibrated regression, so value information that binary eviction "
        "would lose can be recovered.",
    ),
    EvalItem(
        "2605.23139",
        "named",
        "How does CALAD estimate and use channel relevance for time series "
        "anomaly detection?",
        "Channel relevance is estimated from the reconstruction errors of a "
        "transformer-based autoencoder. CALAD then builds positive and negative "
        "contrastive samples depending on whether the anomaly-relevant channels "
        "are preserved or perturbed.",
    ),
    EvalItem(
        "2605.24059",
        "named",
        "What are the three steps of the spectral probe-circuits recipe for "
        "attention heads?",
        "First, a per-head spectral signal, the time-integrated participation "
        "ratio, ranks the heads. Second, a task-pattern screen filters them into "
        "a candidate circuit. Third, group ablation against a matched-random "
        "control completes the causal claim.",
    ),
    EvalItem(
        "2606.00079",
        "named",
        "What do SSD and FQCM do in BitsMoE?",
        "Shared-basis Spectral Decomposition (SSD) separates expert weights into "
        "a shared basis and expert-specific spectral components that serve as "
        "quantization units. Factorized Quantization Cost Modeling (FQCM) "
        "estimates the cost of each component, and bits are then allocated with "
        "an integer linear program under a memory budget.",
    ),
    EvalItem(
        "2605.23268",
        "named",
        "How does coupled training with privileged information differ from the "
        "Two-Stage approach?",
        "It learns the training-only model and the deployment model together, so "
        "the deployment model benefits from the extra information only when it "
        "helps. The Two-Stage approach can pass on the mistakes of weak or noisy "
        "training-only information.",
    ),
    EvalItem(
        "2605.28865",
        "named",
        "What happens to a VAE-based world model when KL regularization beta is "
        "0.1 instead of 0.001?",
        "With beta 0.1 the encoder is forced away from geometric structure, and "
        "both prediction performance and semantic alignment collapse to near "
        "chance. Reducing beta to 0.001 restores geometric access and recovers "
        "both.",
    ),
    EvalItem(
        "2605.28863",
        "named",
        "Which algorithm performs best in self-play for the card game Big 2?",
        "PPO outperforms Monte Carlo Q approximation, SARSA and Q-learning "
        "against random, greedy and heuristic opponents. Moderate entropy "
        "regularization improves it, and current-policy self-play is a stronger "
        "finite-budget curriculum than checkpoint self-play or fixed opponents.",
    ),
    EvalItem(
        "2605.28866",
        "named",
        "What does COM (Continuity and Ordinality Matter) constrain in time "
        "series tokens?",
        "COM adds geometric constraints that preserve the continuity and "
        "ordinality of time series token embeddings, in both the initialization "
        "and the training stages of token-based time series LLMs.",
    ),
    EvalItem(
        "2605.27440",
        "named",
        "How similar are brand recommendations across paraphrases compared with "
        "same-prompt reruns?",
        "The Jaccard similarity is 0.288 for cosmetic rewordings and 0.135 for "
        "rewordings that add constraints, both far below the 0.50-0.61 of "
        "same-prompt reruns. The prompt string, not the buyer intent, is the "
        "dominant input.",
    ),
    EvalItem(
        "2605.23200",
        "described",
        "Why can dropping cache entries by a single global ranking break a long "
        "chain of reasoning, and what fixes it?",
        "Global Top-k selection can evict contiguous reasoning blocks, called "
        "Region Wipe-out, which derails logical coherence. The fix is "
        "region-aware quota allocation: the cache is partitioned by the "
        "distribution of attention mass and important segments get guaranteed "
        "memory quotas.",
    ),
    EvalItem(
        "2607.18268",
        "described",
        "Can small models trained on artificially generated examples act as "
        "application-specific safety filters for a chatbot?",
        "Yes. Small language models are trained on synthetic data produced by a "
        "generation method inspired by GANs. These specialized guardrails show "
        "performance gains over guardrails built by prompting an LLM.",
    ),
    EvalItem(
        "2605.23175",
        "described",
        "How can a provider prove that text came from its own model without "
        "changing names or facts in the text?",
        "By a key-conditioned watermark that keeps named entities and replaces "
        "other terms with context-aware synonyms through Tournament sampling. A "
        "contrastive detector that encodes the text and the key together verifies "
        "the watermark for a specific provider.",
    ),
    EvalItem(
        "2605.23346",
        "described",
        "How can the inference cost of steering discrete diffusion samplers "
        "toward a reward be reduced?",
        "By learning a parameterized twist function from positive and negative "
        "samples, which amortizes the cost of Sequential Monte Carlo. Evaluating "
        "it adds less than 5% overhead compared with one forward pass of the base "
        "model.",
    ),
    EvalItem(
        "2605.23238",
        "described",
        "How can strategic ability of language models be tested without the games "
        "leaking into training data?",
        "By procedurally generating new two-player zero-sum imperfect-information "
        "betting games on demand, each described on five complexity axes. A "
        "50-game benchmark was used in a tournament of twelve models with over "
        "40,000 matches.",
    ),
    EvalItem(
        "2605.23116",
        "described",
        "Is it possible to spot unusual events in surveillance footage and "
        "explain them without training a model?",
        "Yes, with a single frozen vision-language model that generates anomaly "
        "scores and temporal descriptions directly. The noisy outputs are cleaned "
        "by local vision-text alignment and refined with global temporal context.",
    ),
    EvalItem(
        "2605.23453",
        "described",
        "What changes when earlier headache subtype classifiers are re-evaluated "
        "without data leakage?",
        "Correcting the methodological flaws reduces the inflated estimates; the "
        "corrected macro-F1 baseline for migraine classification is 0.71. A "
        "class-dependent hybrid augmentation strategy then raises average "
        "macro-F1 to 0.862, with a peak of 0.914.",
    ),
    EvalItem(
        "2605.23344",
        "described",
        "How can a vision-language model avoid describing objects that are not in "
        "the picture without doing extra work at every generated word?",
        "By contrastive decoding that runs only when needed: a confidence gate "
        "activates the contrastive branch when the maximum next-token probability "
        "is below a threshold. The negative branch perturbs only the currently "
        "salient visual tokens.",
    ),
    EvalItem(
        "2106.09685",
        "described",
        "How can a huge pretrained model be adapted to a task while updating only "
        "a tiny share of its weights?",
        "By freezing the pretrained weights and injecting trainable low-rank "
        "decomposition matrices into each Transformer layer. For GPT-3 175B this "
        "reduces the number of trainable parameters by 10,000 times and GPU "
        "memory by 3 times.",
    ),
    EvalItem(
        "2309.07597",
        "described",
        "Which open resources exist for building and testing text embeddings in "
        "Chinese?",
        "A package with three resources: C-MTEB, a benchmark covering 6 tasks and "
        "35 datasets; C-MTP, a massive text embedding dataset; and C-TEM, a "
        "family of embedding models in several sizes.",
    ),
    EvalItem(
        "1908.10084",
        "described",
        "Why is comparing every pair of sentences with BERT too slow, and what is "
        "the alternative?",
        "BERT needs both sentences in the network, so finding the most similar "
        "pair among 10,000 sentences takes about 50 million inferences, roughly "
        "65 hours. Siamese and triplet network structures produce sentence "
        "embeddings that can be compared with cosine similarity in about 5 "
        "seconds.",
    ),
    EvalItem(
        "2605.28868",
        "described",
        "How can the labels given to DNA fragments from microbial communities be "
        "made more reliable?",
        "By knowledge distillation: a genomic foundation model acts as teacher "
        "and its soft probability distributions guide a lightweight student. This "
        "reduces overfitting to noisy hard pseudo-labels and allows unreliable "
        "predictions to be rejected by confidence.",
    ),
    EvalItem(
        "2605.23351",
        "described",
        "Can an online learner stay close to a trusted default policy when "
        "rewards arrive late, without losing worst-case performance?",
        "Yes. An algorithm that combines delay-adapted Online Mirror Descent with "
        "a phased-aggression mechanism and a delay-calibrated restart threshold "
        "gets optimal worst-case regret together with nearly constant regret "
        "against the safe baseline, with and without delays.",
    ),
    EvalItem(
        "2605.23219",
        "described",
        "How can a frozen language model be used to predict a range of possible "
        "futures for a series instead of one value?",
        "Continuous time series representations are aligned with the frozen LLM "
        "through a Prefix-as-Prompt mechanism, and the global context it extracts "
        "conditions a normalizing flow decoder. The predictive distributions are "
        "evaluated with CRPS.",
    ),
    EvalItem(
        "2605.23415",
        "described",
        "How can mirror symmetry of a robot's body make control policies learn "
        "from fewer samples?",
        "By building reflection symmetry, axial and bilateral, into policy "
        "learning through symmetry regularization in state-based continuous "
        "control. It works with on-policy and off-policy algorithms such as PPO "
        "and SAC and improves sample efficiency.",
    ),
    EvalItem(
        "2605.23384",
        "described",
        "How can training reward a model for knowing what matters and for "
        "planning its thinking, not just for the final answer?",
        "By a trajectory-level reward over task knowledge coverage, regulation "
        "fidelity and final-answer correctness. The model's rollouts are "
        "structured into metacognitive knowledge and metacognitive regulation, "
        "without instance-specific rubrics.",
    ),
    EvalItem(
        "2605.23071",
        "described",
        "When is it cheaper to retrieve passages than to preprocess and compress "
        "the context in advance?",
        "It depends on operating conditions: treating the choice as an "
        "optimization over task performance, token cost and reuse of "
        "preprocessing reveals distinct regimes and transition boundaries on "
        "HotpotQA. Deployment-aware optimization reduces effective token usage by "
        "about 25% at comparable performance.",
    ),
    EvalItem(
        "2605.23821",
        "described",
        "Why do embeddings arrange general and specific concepts like a tree even "
        "though nobody trained them to?",
        "The structure emerges from word co-occurrence: words closer in the "
        "WordNet hypernym graph co-occur more often. The leading eigenvectors of "
        "the embedding Gram matrix therefore separate broad branches first and "
        "finer sub-branches later, with no hierarchy-specific mechanism needed.",
    ),
    EvalItem(
        "2605.23440",
        "described",
        "How can extra training text be generated for extracting entities and "
        "their relations without breaking the meaning?",
        "By segmenting text by entity labels, capturing semantic features with "
        "context-aware encoding and restructuring entity semantics, so that the "
        "triple structure is preserved. BERTopic-based filtering removes "
        "off-topic augmentations.",
    ),
    EvalItem(
        "2607.19355",
        "described",
        "Do chatbots trust trustworthy websites more than popular ones when they "
        "update their beliefs?",
        "No. Across 13 models and nearly 670K trials they perform near chance on "
        "source and truth discernment and rely on source popularity twice as much "
        "as on source reliability. Newer and larger models improve truth "
        "discernment but not source discernment.",
    ),
    EvalItem(
        "2605.23326",
        "described",
        "What makes people react most to social media posts about global warming?",
        "Emotional tone, post format and page identity strongly influence "
        "engagement; visually rich and emotionally charged content gets the most "
        "interaction. This comes from about 300,000 public Facebook posts "
        "collected between May 2020 and May 2024.",
    ),
    EvalItem(
        "2607.18267",
        "described",
        "How could the risk of self-operating telecom networks be measured "
        "continuously so that it can be insured?",
        "By a Governance-as-Code framework that derives a continuous Aggregate "
        "Risk Index from runtime signals such as epistemic confidence, network "
        "jitter and verification latency. It detects gaps between the confidence "
        "agents report and reality, and triggers safety envelopes.",
    ),
    EvalItem(
        "2605.23193",
        "described",
        "How can a digital helper give plant growers advice that fits their "
        "skills, local climate and culture?",
        "By coordinating specialized agents: an Experience Agent adapts to skill "
        "level, an Environmental Agent grounds advice in local and seasonal "
        "conditions, and an Ethnobotanical Agent links plants to cultural "
        "knowledge. Community gardeners reported higher confidence, motivation "
        "and trust.",
    ),
    EvalItem(
        "2605.24077",
        "described",
        "How can one tell in advance whether a radio signal model will work at a "
        "new site?",
        "By a dataset similarity measure built on the feature space of a "
        "pretrained wireless foundation model. Contrastive and geometry-shaping "
        "losses create a space in which distance indicates transferability, and "
        "it correlates with transfer performance better than existing metrics.",
    ),
    EvalItem(
        "2605.24058",
        "described",
        "How small can a fine-tuning adapter for phones get if its matrices hold "
        "only plus and minus signs?",
        "The adapter footprint shrinks by over 10x. Both low-rank factors are "
        "replaced with binary sign carriers and magnitudes are kept in "
        "lightweight channel-wise scales, with at most 8% prefill latency "
        "overhead at rank 16.",
    ),
    EvalItem(
        "2605.23065",
        "described",
        "Can an old image printing technique protect vision models from "
        "adversarial noise?",
        "Yes. Multi-level Floyd-Steinberg error-diffusion dithering, especially "
        "at intermediate quantization levels combined with blur, matches or "
        "exceeds all tested baselines, including diffusion-based denoising, with "
        "much less degradation on clean inputs.",
    ),
    EvalItem(
        "2605.24057",
        "described",
        "Is there a way to notice, without labels, the moment a network starts to "
        "form structured internal concepts?",
        "Yes. A passive GMM probe gives a dynamic ratio between the network's "
        "current state and a theoretically predictable critical value, computed "
        "only from hidden states. Structure emerges as a supercritical pitchfork "
        "bifurcation, and the ratio also explains delayed generalization in "
        "grokking.",
    ),
    EvalItem(
        "2605.27435",
        "described",
        "Does the dedicated AI chip in a phone always speed up a local language "
        "model?",
        "No. CPUs outperform NPUs in the compute-intensive prefill stage by up to "
        "1.6x, while NPUs give only a 1.05-1.2x speedup in decoding. Scheduling "
        "overhead reduces the benefit, and more NPU offloading raises energy use "
        "by up to 51%.",
    ),
    EvalItem(
        "2605.23454",
        "described",
        "How can grading criteria for open-ended answers be produced "
        "automatically in large numbers for reinforcement learning?",
        "Raw pretraining documents are converted into self-contained "
        "question-answer pairs together with question-specific weighted rubrics, "
        "with validation filters. This gave 100K rubric-annotated instances "
        "across ten domains.",
    ),
    EvalItem(
        "2605.23410",
        "described",
        "How can undocumented checkpoints be identified from their parameters "
        "while also capturing row and column interactions?",
        "By a multi-view probing method that combines first-order signals with "
        "interaction-aware, Gram-based views of the weights, using a principled "
        "standardization and fusion. It outperforms ProbeX on the Model Jungle "
        "benchmark.",
    ),
]
