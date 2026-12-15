# Can a slow tool remove a skill from training?

An asynchronous learner can update while an agent waits for a tool. A freshness check protects the learner from old policies. It can also decide which tasks the learner ever sees. LagLens separates these effects by moving an external delay between two tasks while fixing the number of actions, prompts per job and attempts per prompt.

## The target and the data that reach it

A **lane** is a task family. Lane A requires choosing tool A and copying its bit. Lane B requires choosing B and inverting the bit. Both turns are mandatory. Let $R$ be one if both actions are correct and zero otherwise. For a policy $\pi_\theta$, the intended balanced objective is

$$
J(\theta)=\sum_{l\in\{A,B\}}p_l^*\,\mathbb E_{x\sim D_l,\,\tau\sim P_\theta(\cdot\mid x,l)}[R(\tau)],
\qquad p_A^*=p_B^*=1/2.
$$

Here $x$ contains a ticket and a hidden bit drawn from task distribution $D_l$. The trajectory law $P_\theta$ combines the policy with the tool, whose result the agent sees only after its first action. For evaluation, [the verifier](laglens/task.py) enumerates held-out tickets and both bits. It multiplies the probability of choosing the correct tool by the conditional probability of answering correctly given that tool. Averaging gives exact stochastic success on that grid.

A job contains several prompts from one lane and occupies one optimizer step if admitted. Sample a job uniformly from the dispatches in a fixed audit window containing both lanes. Write $L$ for its lane, $p_l=P(L=l)$ for the offered mix and $I$ for the indicator of admission by the end of the window. Keep rejected and pending counts separate. The offered mix equals the target on complete dispatch pairs. Put $a_l=P(I=1\mid L=l)$ and $a=\sum_l p_l a_l>0$. Bayes' rule gives the admitted mix

$$
q_l=P(L=l\mid I=1)=\frac{p_l a_l}{a}.
$$

This changes the weight of each lane and can change the examples within it. To see both, let $Z$ be a job statistic defined for **all** offered jobs, such as mean reward or a surrogate gradient evaluated at one common audit policy. Let $m_l=\mathbb E[Z\mid L=l]$. Expanding $\mathbb E[IZ\mid L=l]$ gives

$$
\mathbb E[Z\mid I=1]-\sum_l p_l^*m_l
=\sum_l(q_l-p_l^*)m_l
+\frac{1}{a}\sum_l p_l\operatorname{Cov}(I,Z\mid L=l).
$$

The first term measures task reweighting. The second can persist even with balanced admissions, for example if successful attempts take longer within a lane. The virtual clock ignores rewards, but dispatch version and training history can still correlate with both admission and reward. This identity describes a fixed stream. It cannot predict the counterfactual training trajectory after changing the scheduler.

If $p_l>0$ and $a_l=0$, no retained sample represents that lane. Inverse admission weighting cannot recover a missing contribution from admitted data alone. A shared model may still improve or regress on that task through transfer.

## What the optimizer actually uses

The [loss](laglens/task.py) adapts group relative policy optimization (GRPO) from [DeepSeekMath, §4.1](https://arxiv.org/html/2402.03300v1#S4.SS1) with no reference-policy penalty ($\beta=0$). For attempt $i$, standardize terminal reward within its prompt group $g(i)$ using the population standard deviation. Both actions share this advantage. For action $u_{it}$ at history $h_{it}$, $b$ denotes the actual sampling policy, including any rounding.

$$
A_i=\frac{R_i-\bar R_{g(i)}}{\max(\sigma_{g(i)},10^{-6})},
\qquad
r_{it}=\exp\left(\log\pi_\theta(u_{it}\mid h_{it})-\log b(u_{it}\mid h_{it})\right).
$$

For $N$ attempts and two turns, minimize

$$
\mathcal L=-\frac{1}{2N}\sum_{i=1}^N\sum_{t=1}^2
\min\left(r_{it}A_i,\operatorname{clip}(r_{it},0.8,1.2)A_i\right).
$$

All-tied groups have zero advantage. AdamW can still move parameters through momentum or weight decay. A ratio outside the interval hits the flat branch only above 1.2 with positive advantage or below 0.8 with negative advantage. The token ratios address action probabilities on observed histories. They do not correct job admission, the full history distribution, or the sampling of other group members. Clipping and group normalization also affect the gradient. There is no unbiased-gradient guarantee for $J$.

## How much work can safely overlap?

In [the virtual scheduler](laglens/schedule.py), one learner publishes a new version after every accepted job. A job pins the latest published version at dispatch. Its lag is the number of intervening publications before its update begins. An outstanding slot remains reserved through publication. With capacity $C\ge1$ and integer lag cap $K\ge0$, the ordered rule uses

$$
W=\min(C,K+1).
$$

**Tight lag bound.** At dispatch at most $W-1$ earlier jobs remain. No later job can overtake. Thus lag is at most $W-1\le K$. Job $W$ of the initial simultaneous fill attains the bound. More generally, even with reordering, $K+2$ jobs pinned to one version cannot all be consumed within the cap. At least $K+1$ publications precede the last one's update. This assumes one job per update, with no regeneration or rebasing.

**Prefix balance.** Every consecutive dispatch pair starting at an odd one-based index contains one job per lane. Ordered admissions preserve the dispatch prefix. Every even prefix is exactly balanced and an odd prefix differs by one job. This says nothing about how many groups have nonzero advantage.

**Earliest finish under fixed order.** Fix dispatch and update order $1,2,\ldots$, positive exogenous service durations $d_i$, learner time $u>0$, and zero dispatch overhead. Let $S_i$ be dispatch time and $F_i$ publication time, with $F_j=0$ for $j\le0$. Without drops, the ordered rule gives

$$
S_i=F_{i-W},\qquad F_i=\max(F_{i-1},S_i+d_i)+u.
$$

Any feasible schedule in this class must wait for publication $i-C$ to free capacity and publication $i-1-K$ to meet the age bound. The later is $i-W$. It must also wait for both the previous update and the job's result before learning. These are lower bounds on the two recurrences. Induction from the zero boundary, using monotonicity of the maximum, proves that immediate dispatch and immediate service of the next eligible job attain the earliest publication of every prefix.

Overtaking changes the result. With two slots, cap one, unit learner time and durations $(10,1,1)$, completion order publishes jobs 2 and 3 by time 4. Job 1 arrives at lag two and fails the cutoff. Ordered execution admits all three by time 13. The bound assumes the stated slot lifetime and fixed durations. Continuous batching, changing tool behavior, multi-job updates and network contention fall outside it.

## What would refute the comparison?

The [primary protocol](PROTOCOL.md) requires the slower lane to supply under 40% of accepted jobs in **both** swaps and equal-delay mean share within five points of half. A learning claim separately requires each lane to lose at least ten percentage points of mean success when slowed. An alternative must preserve 45–55% coverage and balanced success within five points of synchronous or better in each direction. Compare equal update counts and report extra generated work and virtual time separately. The four-slot cutoff and [clock sweep](evidence/sweep.json) are exploratory. These thresholds concern this task and the original tiny decoder study. They do not establish a hardware speedup or transfer to new tasks.

## Closest work checked on 14 December 2026

- [Applied Compute, engineering report, appendix on response length](https://www.appliedcompute.com/research/staleness-in-fully-async-rl) shows a maximum-lag gate favors shorter responses in simulation. [Hiremath, NeurIPS 2026, Table 2](https://prakulhiremath.github.io/LCSB/) manipulates latency–length correlation under first-finisher selection in PPO.
- [Zhang, ICML 2026](https://proceedings.mlr.press/v306/zhang26bc.html) proposed difficulty-dependent staleness budgets. The author's [subsequent preprint, §4.4, Figure 4 and Table 1](https://arxiv.org/html/2612.00091v1#S4.SS4) revisits that recommendation. In an emulated code-training system, rejection removes long examples and lowers pass rates relative to keeping all groups.
- [AReaL, NeurIPS 2025, §4.1, Eq. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/33c00862bfa29ac72ecf630a41e19352-Paper-Conference.pdf) limits generation requests and prioritizes older trajectories. [StaleFlow, §§4.1–4.3](https://arxiv.org/html/2601.12784v2#S4), [accepted at SIGMOD 2027](https://github.com/psrl-project/psrl), tracks trajectory versions and reserves capacity for flexible scheduling. [Maco-RL, preprint, §3.2](https://arxiv.org/html/2611.34703v1#S3.SS2) combines per-task quotas with extra concurrency for slower environments.

LagLens contributes a reproducible delay swap at fixed action length and an auditable scheduling example. Timing bias and bounded admission have established precedents.


## Matched QLoRA follow-up

The [version 4 plan](LARGE.md) replaces output-head adaptation at 20B and
35B with [QLoRA](https://arxiv.org/abs/2305.14314) at all four model sizes.
LagLens uses the same rank, scaling and target projection names. Frozen MoE
experts still need an input derivative for policy gradients to reach earlier
layers. For $y = Wx + b$ with frozen decoded expert $W$ and output gradient
$g$, the upstream gradient is $W^{T}g$. The expert code reconstructs the
selected matrices in tiles for that product. PyTorch differentiates through
the router probabilities and activation functions.

The within-checkpoint comparison remains the unit of interpretation. The
external delay changes which rollout groups are admitted. The serving
study separately tests whether a measured delay shifts admission under
the specified virtual learner. No live server updates are part of this test.
