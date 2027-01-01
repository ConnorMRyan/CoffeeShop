# CoffeeShop: Asynchronous Social Experience Sharing via Off-Policy Mediation in Multi-Agent Reinforcement Learning

**Connor Ryan**
*CoffeeShop MARL v2.0*

---

## Abstract

On-policy algorithms such as Proximal Policy Optimization (PPO) offer training stability but are sample-inefficient in sparse-reward and procedurally generated environments. We present CoffeeShop, a multi-agent reinforcement learning (MARL) framework that combines the stability of on-policy gradient updates with selective off-policy experience sharing across a population of agents. The architecture draws on established ideas from Distributed Prioritized Experience Replay (APEX), Population-Based Training (PBT), and V-trace, integrating them with two targeted contributions: (1) a per-agent Learned Openness parameter ω that dynamically gates receptivity to shared experiences based on internal uncertainty, and (2) a population-level Gossip Factor η that suppresses inter-agent sharing during collective performance regression. We describe the architecture, motivate each design choice against prior work, and report first experiments. In a small maze that blind agents cannot solve by chance, a corrected sharing rule raised their success from 0% to 98% at a fixed openness of 0.8, but only 6% at 0.2. In Overcooked-AI (`cramped_room`, 2 million steps), two versions of sharing showed no overall benefit over the same agents without sharing. Those versions mostly copied rewarded steps rather than the actions leading to them, so they do not settle whether sharing whole routes helps. In the maze, neither the reward filter nor the Gossip Factor reliably stopped one agent that misreported its rewards. A third mechanism, earned trust, did better but was slower on skills that take long to learn. We also give the central claim, that learned openness outperforms fixed-rate sharing, its first test. In five toy-maze conditions the rule as first written lost to the best fixed setting. A retuned rule that starts open and closes faster beat it (88% against 68% success at the end), but almost entirely by limiting damage from saboteurs that arrive late, and a preset timetable did equally well.

---

## 1. Introduction: The Exploration-Stability Dilemma

In high-variance domains such as *The Binding of Isaac* (AIsaac) or long-horizon survival benchmarks (Crafter), agents frequently fail to encounter the rare trajectories necessary to learn complex strategies. Standard on-policy methods like PPO (Schulman et al., 2017) address the off-policy data problem by discarding experience after each gradient update, which preserves policy consistency at the cost of sample efficiency.

Several prior frameworks have addressed this tradeoff. APEX (Horgan et al., 2018) decouples acting from learning via a centralized prioritized replay buffer fed by distributed actors. IMPALA (Espeholt et al., 2018) similarly uses asynchronous actors with a centralized learner and corrects for off-policy data via the V-trace importance sampling estimator. Population-Based Training (PBT; Jaderberg et al., 2017) maintains an explicit population of agents and periodically copies weights and hyperparameters from higher-performing members to lower-performing ones.

CoffeeShop synthesizes these approaches for the specific case of sparse-reward MARL. Rather than wholesale policy replacement (PBT) or unconstrained off-policy gradients (APEX/IMPALA), it introduces a selective, agent-controlled receptivity mechanism. The core research question is whether dynamically gating inter-agent experience sharing — conditioned on both receiver uncertainty and sender quality — yields better sample efficiency than fixed-rate sharing, without the training instability that unconstrained off-policy data introduces into on-policy agents. Most experiments in Section 6 address earlier questions: whether sharing helps at all, and whether it can be trusted. Section 6.5 makes a first comparison of learned with fixed openness, in toy mazes only.

---

## 2. Related Work

### 2.1 Distributed Off-Policy RL

APEX (Horgan et al., 2018) is the most direct architectural precedent. It uses a centralized replay buffer with priority scheduling (Schaul et al., 2015) fed by many distributed actors. The CoffeeShop Mediator is structurally similar, with the key difference that the Mediator also acts as a per-receiver filter, rejecting transitions whose reward signal falls below the requesting agent's current capability baseline. This prevents expert agents from regressing on novice experience, a scenario not addressed by APEX's global priority ordering.

### 2.2 Asynchronous Actor-Learner Architectures

IMPALA (Espeholt et al., 2018) and SEED RL (Espeholt et al., 2019) both demonstrate scalable asynchronous training where actors generate trajectories that are consumed by a central learner. CoffeeShop differs in scope: it targets a population of on-policy agents that selectively absorb peer experience rather than a single learner consuming all actor data. The Learned Openness parameter ω (Section 3.1) serves a similar corrective function to V-trace importance weights, but operates at the trajectory-selection level rather than the gradient level.

### 2.3 Population-Based Training

PBT (Jaderberg et al., 2017) is the closest conceptual precedent to CoffeeShop's population dynamics. PBT copies weights and hyperparameters from the top-performing fraction of a population to the bottom-performing fraction at fixed intervals. CoffeeShop differs in two respects: (a) experience sharing is continuous and demand-driven rather than periodic and wholesale, and (b) the receiver agent controls its own receptivity rather than having weights overwritten by a scheduler.

### 2.4 Diversity in MARL

Policy diversity maintenance via Jensen-Shannon divergence has been explored in Quality-Diversity (QD) RL methods (Pugh et al., 2016; Cully & Demiris, 2017) and in explicit diversity-regularized MARL (Pacchiano et al., 2020). CoffeeShop's diversity probe (Section 4.2) applies a similar principle at the mediator level, penalizing population collapse without requiring explicit behavioral descriptors.

### 2.5 Social Learning in RL

The term 'Social Reinforcement Learning' has been used in prior work (e.g., Böhmer et al., 2020; Ndousse et al., 2021) to describe settings where agents learn by observing peers. CoffeeShop builds on this theme but frames the interaction at the trajectory level rather than through direct behavioral imitation or communication channels.

---

## 3. The Mediator Architecture

The CoffeeShop Mediator is a centralized experience broker. Unlike a standard FIFO replay buffer, it implements priority-based retention and per-receiver filtering.

### 3.1 Top-K Priority Buffer

Following Schaul et al. (2015) and the APEX architecture, the Mediator maintains a fixed-capacity min-heap indexed by trajectory priority. This ensures the buffer retains the highest-value experiences across population history, automatically evicting lower-priority entries as new data arrives. Unlike APEX's global priority ordering, the Mediator applies per-agent baseline filtering at query time: trajectories with reward signals below the requesting agent's current rolling average are excluded from the returned set. This is the primary novel element of the buffer design.

Two details of this design turned out to matter (Section 6.1). Ranking steps by surprise and taking the top K selects mostly the final, rewarded step of a success, not the actions that led to it. The toy-world implementation therefore rates each step by how much better the rest of the episode went than the critic expected,

$$w_t = \max(0, G_t - V(s_t)),$$

where $G_t$ is the discounted return from step t, and samples steps in proportion to this rating, discounted by age. Age also counts when evicting, because otherwise a buffer full of stale, once-surprising memories turns away fresh ones.

### 3.2 Synergy Bonus (α_syn)

The Mediator assigns a synergy bonus to sparse reward events, scaled by the performance spread of the population at the time of discovery:

$$\mathcal{B}_{syn} = \alpha_{syn} \cdot R_{sparse} \cdot \frac{\text{mean(peers)} - \text{min(peers)}}{\text{max(peers)} - \text{min(peers)}}$$

This formula is a normalized advantage scaled by a sparse reward signal. Normalized advantages are a standard technique in policy gradient methods (Schulman et al., 2017). The contribution here is applying this normalization to the priority assignment of shared trajectories rather than to gradient updates, with the intent of surfacing 'frontier discoveries' — transitions that represent a significant performance leap relative to the population.

---

## 4. Adaptive Integration: The Social Contract

The framework's central claim is that agent-controlled receptivity to shared experience outperforms fixed-rate sharing. Two mechanisms implement this. A third, earned trust, was added after the experiments in Section 6.3.

### 4.1 Learned Openness (ω)

Each agent maintains a logit-space parameter ω ∈ [0.05, 0.75] representing its receptivity to Mediator-provided experience. ω is adjusted by two signals:

- **Internal Uncertainty:** High variance in the agent's value network (σ²_value) increases ω, causing the agent to seek external guidance when its own value estimates are unreliable. This is functionally similar to the uncertainty-driven exploration bonus in model-based RL methods (e.g., RMAX, Brafman & Tennenholtz, 2002), but applied to social receptivity rather than environmental exploration.

- **Mediator Quality:** If the Mediator's own critic loss is elevated, the upward adjustment to ω is dampened. This is analogous to the V-trace importance sampling clipping in IMPALA, which limits the influence of highly off-policy data. The difference is that CoffeeShop applies this clipping at the agent's decision to request data, rather than at the gradient computation step.

The primary distinction from V-trace is architectural: rather than correcting for off-policy gradients after the fact, ω gates whether off-policy data enters the agent's update at all. Whether this selection-based approach outperforms importance sampling correction is an empirical question that the remaining evaluation (Section 7) is designed to address.

How ω enters the update also matters. Multiplying the imitation loss by ω has little effect under the Adam optimizer, which rescales gradients to a similar size. On a new agent, ω = 0.05 and ω = 1.0 produced the same step. In the toy-world implementation, ω instead sets the step size of a separate imitation optimizer.

Learning ω by gradient descent on the imitation loss does not work either: lowering ω always lowers the loss, so ω can only fall. The uncertainty rule above gives ω a way to rise. It was active in the Overcooked experiments (Section 6.2). The toy-world experiments used fixed values of ω, except in Section 6.5, which compares the two and finds that the starting value and speed of this rule matter more than its upper limit.

### 4.2 Gossip Factor (η)

When the population's rolling average reward drops below 70% of the All-Time Best (ATB), the Gossip Factor reduces effective openness for all agents:

$$\Omega_{effective} = \omega \cdot \eta$$

This is a performance-conditioned regularizer on the social learning rate. It bears conceptual similarity to adaptive learning rate schedules and the entropy annealing strategies used in PPO. The specific threshold of 70% ATB is a design choice that requires empirical validation; it is not derived from first principles.

The rule above does not say how large η should be. The Overcooked experiments used a constant η = 0.7 below the threshold. The maze experiments used the current average divided by the 70% mark, with a minimum of 0.1. The threshold is only meaningful when the best average reward is positive.

### 4.3 Earned Trust

The reward filter and the Gossip Factor both rely on rewards as reported. Earned trust judges a peer by whether copying it pays off:

- Each agent copies one teacher at a time, and only a peer that reports doing better than it does.
- If the learner gets at least halfway to the teacher's reported reward, the teacher gains trust.
- If the learner gets worse, or a fixed number of meetings (24 here) passes without that progress, the teacher loses trust and the learner draws a new one, favouring trusted peers.

Trust scores are shared across the population. The mechanism is off by default, because it has only been tested in one toy world.

---

## 5. Population Dynamics and Diversity

### 5.1 Per-Agent Baseline Filtering

As described in Section 3.1, the Mediator filters shared experience by receiver capability. This is motivated by curriculum learning principles (Bengio et al., 2009): presenting an agent with transitions that are too simple relative to its current capability provides no training signal. The per-agent baseline implements a dynamic difficulty threshold without requiring explicit curriculum design.

### 5.2 Jensen-Shannon Strategy Probe

To prevent the population from collapsing onto a single dominant strategy, CoffeeShop periodically computes the mean pairwise Jensen-Shannon divergence of all agent policies over a shared probe batch drawn from the Mediator. Agents whose policies fall too close to the population mode receive a diversity penalty. This approach is consistent with Quality-Diversity methods (Pugh et al., 2016) but operates as an online regularizer rather than an archive-based selection mechanism. The computational overhead of pairwise JS divergence scales quadratically with population size, which limits scalability and is noted as a limitation.

---

## 6. Experiments

The experiments use two codebases. The toy-world studies (Sections 6.1, 6.3 and 6.4) use the current repository. The Overcooked study (Section 6.2) uses the earlier full implementation, which includes learned openness, the Gossip Factor and baseline filtering. Results from one do not automatically carry over to the other.

### 6.1 Does Sharing Work at All? The Needle Maze

The needle maze is a 6x6 grid with one hidden 15-step path. Any wrong step ends the episode, so random play succeeds about once in a billion tries. One scripted oracle that knows the path trains alongside three blind PPO agents, each with its own network. Openness is fixed, and agents take 8 imitation steps per meeting.

*Table 1. Chance that a blind agent reaches the exit after 10,240 steps. Mean of 3 seeds.*

| What is shared | Sharing rule | ω = 0 | ω = 0.2 | ω = 0.8 |
|---|---|---|---|---|
| Oracle's steps | Top K by surprise | 0% | 0% | 0% |
| Oracle's steps | Corrected | 0% | 9% | 98% |
| Everyone's steps | Top K by surprise | 0% | 0% | 1% |
| Everyone's steps | Corrected | 0% | 6% | 98% |

The original rule failed because, even with a perfect oracle, all 32 selected steps were copies of the final one. The corrected rule (Sections 3.1 and 4.1) shares the whole route.

The result depends strongly on openness. At ω = 0.2, only one of three seeds had made progress after 10,240 steps. With 30,720 steps, ω = 0.2 reached 99% on both of the 2 seeds tried. The best setting, ω = 0.8, lies just above the [0.05, 0.75] range that Section 4.1 allows for learned openness.

### 6.2 Overcooked-AI

We compared sharing with no sharing in the `cramped_room` kitchen for 2 million steps per run. Each run has two kitchens with two cooks each. Both arms use the same number of environments and the same team-averaged rewards, so sharing is the only difference. The score is soup-delivery reward per episode for a kitchen.

- **Original sharing** is the full implementation as designed, with 5 seeds per arm.
- **Corrected sharing** repairs a critic-quality gate that never updated, pushes each step once, expires old memories, and samples by priority instead of always taking the top 16. It has 10 seeds per arm. Five of the no-sharing runs are those of the first test, so the two tests are not independent. The whole-run mean was chosen as the main measure before the runs.

*Table 2. Overcooked `cramped_room` scores. Intervals are 95% bootstrap intervals for the difference, and p values are from permutation tests.*

| Test | Period | Sharing | No sharing | Difference | 95% interval | p |
|---|---|---|---|---|---|---|
| Original, 5 seeds | First quarter | 31.1 | 34.6 | -3.5 | -14.3 to +8.1 | 0.60 |
| | Whole run | 56.4 | 58.8 | -2.4 | -14.0 to +10.7 | 0.77 |
| | Last 10% | 58.7 | 70.8 | -12.1 | -38.3 to +15.9 | 0.44 |
| Corrected, 10 seeds | First quarter | 22.3 | 34.6 | -12.3 | -20.8 to -3.9 | 0.014 |
| | **Whole run (main measure)** | **52.2** | **57.0** | **-4.8** | **-14.6 to +4.3** | **0.35** |
| | Last 10% | 71.7 | 68.6 | +3.1 | -10.3 to +14.4 | 0.66 |

Neither test detected an overall benefit. Corrected sharing appears to slow early learning, although that p value is not adjusted for looking at three periods (about 0.04 after a Bonferroni correction). By the end of training the two arms were level. The intervals are wide enough that a moderate effect in either direction cannot be ruled out.

These tests do not settle whether sharing helps in Overcooked. In a 10,000-step check, 81% of the steps copied by corrected sharing in the second half were themselves rewarded, which is the flaw that Section 6.1 found and fixed. In the original version, the sharing signal was also very weak.

**Pending.** A third test has been started but has not finished, with 10 seeds per arm. It applies the whole-route approach of Section 6.1 in `cramped_room`, and compares no sharing, corrected sharing and whole-route sharing in the harder `forced_cooperation` kitchen. No results are reported here.

### 6.3 Can One Bad Agent Take Over?

We added a saboteur to the needle maze that shares wrong moves and misreports their reward. It claims either 1, the same as a real success ("inverted"), or 5 ("boast"). Openness is 0.8 and training lasts 12,288 steps.

*Table 3. Chance that a blind agent reaches the exit at the end. Mean of 3 seeds. The last column repeats earned trust on 3 new seeds.*

| Case | No defence | Reward filter | Gossip Factor | Earned trust | Earned trust, new seeds |
|---|---|---|---|---|---|
| No saboteur | 99% | 98% | 99% | 98% | 98% |
| Inverted, from the start | 0% | 0% | 0% | 41% | 72% |
| Inverted, from halfway | 23% | 27% | 43% | 98% | 98% |
| Boast, from the start | 0% | 0% | 0% | 30% | 52% |
| Boast, from halfway | 0% | 0% | 0% | 87% | 76% |
| Behaves well for a third, then inverted | 34% | 32% | 40% | 85% | 96% |
| Behaves well for a third, then boasts | 0% | 0% | 0% | 79% | 69% |
| No saboteur, agents forget everything halfway | 95% | 96% | 70% | 96% | 95% |

- **The reward filter made no clear difference.** It removes episodes that report too little, and poisoned episodes report plenty.
- **The Gossip Factor softened one kind of attack and slowed honest recovery.** It needs a fall from a good level, so it does nothing for agents poisoned from the start. It also cannot tell an attack from bad luck: when agents forgot everything, it reduced sharing just when the oracle was most useful.
- **Earned trust was ahead in every attack, but not immune.** Its rule was adjusted once after looking at one of the first three seeds, so the new seeds are the cleaner test.

Earned trust has a clear weakness on skills that are slow to learn. At ω = 0.2, learning the path takes longer than the 24 meetings a teacher is given, so learners abandon the honest oracle too early. Over 30,720 steps without a saboteur, earned trust had reached 28% at the halfway point against 74% with no defence, although both ended close together (86% and 88%). With an inverted saboteur from the start, it reached only 19%, against 0% with no defence.

### 6.4 Two Equally Good Solutions

Copying several good solutions at once can average them into a bad one. We tested this in three small worlds, each with a left and a right route of equal length, with 4 agents per population and 8 seeds. Two are mazes: in one the agent sees its exact cell, and in the other ("fog") different cells can look alike. In the third, "steering", the agent picks a continuous sideways speed, and the average of left and right leads straight into an obstacle. Openness is 0.1.

*Table 4. Success rate when sharing whole successful episodes, with and without a label naming the route.*

| Training | Label | Maze | Fog | Steering |
|---|---|---|---|---|
| Copying only | No | 100% | 87% | 30% |
| Copying only | Yes | 100% | 100% | 72% |
| Copying plus PPO | No | 100% | 100% | 56% |
| Copying plus PPO | Yes | 100% | 100% | 42% |
| Copying first, then PPO | Yes | 100% | 100% | 89% |

Averaging is a real problem when agents only copy, and labels fix it. Once PPO trains alongside copying, most agents settle on one route and ignore the label: 3 of 96 followed it. Teaching the labels first and starting PPO afterwards kept both strategies, with 87 of 96 agents following their label. That arm trains for twice as many steps in total, and was designed after seeing the earlier results on the same seeds.

### 6.5 Learned or Fixed Openness?

We compared fixed settings of ω with three versions of the uncertainty rule of Section 4.1. The sharing was otherwise identical, including the reward filter.

- **As written:** ω starts at 0.5, stays within [0.05, 0.75] and moves 0.01 logits per meeting.
- **Faster:** the same, moving 0.1 logits per meeting.
- **Open start:** moves 0.1 logits per meeting, starts at 0.9 and has an upper limit of 0.95.

The five conditions are the needle maze without a saboteur, with agents that forget everything halfway, and with each of two saboteurs arriving halfway, plus a 9x9 trap maze, where the route that works for half the agents is deadly for the other half. Each has 16 seeds. Success averaged over training was chosen as the main measure before the main runs. The two faster rules were set after one trial run on a separate seed.

*Table 5. Success averaged over the five conditions. Fixed settings of 0.2 and 0.35 did worse and are left out.*

| Openness | Over training (main measure) | At the end |
|---|---|---|
| Fixed 0.5 | 28% | 68% |
| Fixed 0.75 | 39% | 61% |
| Fixed 0.9 | 42% | 58% |
| Fixed 1.0 | 44% | 56% |
| Learned, as written | 30% | 72% |
| Learned, faster | 36% | 88% |
| Learned, open start | 50% | 88% |

The best fixed setting was picked on half of the seeds and compared on the other half.

- **The rule as written lost on the main measure**, by 16 points (95% interval 12 to 20). It had too few meetings to move far, and no agent rose above 0.51, so the 0.75 limit never applied.
- **The open start won**, by 5 points (4 to 7) over training and 20 points (17 to 23) at the end.
- **The gain comes mainly from late saboteurs.** Agents close once their value estimates settle, so a later attack does less damage: 83% and 71% at the end, against at most 50% and 30% for any fixed setting. Without a saboteur the open start was 2 points behind over training and level at the end, and it relearned more slowly after forgetting (10 points behind over training).
- **It is the change over time that helps, not each agent's own judgment.** Fixing ω at the same average level gave up 12 points over training. Giving every agent the same preset timetable, copied from the learning runs without a saboteur, lost nothing (difference 0, interval -1 to +2). This control was added after seeing the main results. Learning did find the timetable without being told when to close.
- **No setting helped against a saboteur present from the start.** Learned or fixed, all scored 0% (8 seeds).

The rule's variance threshold of 0.05 depends on the size of rewards. Rewards here are 0 or 1, while a delivery in Overcooked pays 20, so these results should not be assumed to hold there.

### 6.6 Limitations

- The positive results come from toy worlds with scripted experts, mostly with 3 to 8 seeds.
- The Overcooked results cover one kitchen and two versions of sharing that mostly copy rewarded steps.
- The Overcooked runs also used the diversity mechanism of Section 5.2, here as a temporary ban on imitation for one agent at a time. Its contribution was not separated out.
- The poison tests use one saboteur acting alone that misreports its reward. Several working together were not tested.
- Learned and fixed openness have been compared only in toy mazes (Section 6.5), and the average there depends on how many of the conditions include a late saboteur.
- No experiment yet compares CoffeeShop with PBT or APEX.

### 6.7 Data and Code

- Needle maze: [`results/sharing_checks.md`](results/sharing_checks.md)
- Poison tests and earned trust: [`results/poison_test.md`](results/poison_test.md)
- Two routes: [`results/two_routes.md`](results/two_routes.md) and [`results/strategies.md`](results/strategies.md)
- Learned and fixed openness: [`results/openness.md`](results/openness.md)
- Overcooked: [results by seed](https://github.com/ConnorMRyan/CoffeeShop/blob/19fe76cec77643956f1fff3b30bbfeb65c66ed47/experiments/sharing_comparison/RESULTS.md), with the runs of the [first](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53055658180), [second](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53078698347) and [third, pending](https://github.com/ConnorMRyan/CoffeeShop/actions/runs/53099298911) tests

---

## 7. Remaining Evaluation

The CoffeeShop architecture is targeted at the following benchmark environments:

- **AIsaac:** Navigating combinatorial item synergies where a single discovery (e.g., Brimstone + Homing) changes the entire value landscape, creating sudden sparse reward events that require rapid policy revision. Not yet run.
- **Crafter:** Long-horizon tech tree progression where sparse rewards (e.g., crafting a Diamond Pickaxe) are rare and require sustained multi-step planning. No scored comparison yet.
- **Overcooked-AI:** Coordinating adaptive strategies with varying peer capability levels, testing the Gossip Factor and Learned Openness mechanisms in a cooperative setting. Partly done (Section 6.2).

Planned ablations include: (a) fixed ω vs. learned ω, (b) global priority vs. per-agent baseline filtering, (c) with/without Gossip Factor, and (d) CoffeeShop vs. PBT and APEX baselines on sample efficiency and final performance. Section 6.5 covers (a) and Section 6.3 covers (b) and (c), only in toy worlds. Results will be reported over at least five seeds, although the spread in Section 6.2 shows that five are too few to detect moderate effects in Overcooked.

---

## 8. Conclusion

CoffeeShop proposes a selective social experience sharing mechanism for multi-agent RL in sparse-reward environments. The architecture synthesizes established components — prioritized replay (Schaul et al., 2015), distributed actor-learner design (APEX, IMPALA), and population diversity maintenance (PBT, QD-RL) — and contributes two targeted mechanisms: Learned Openness (ω) as a demand-driven, uncertainty-conditioned receptivity gate, and the Gossip Factor (η) as a population-level sharing suppressor during collective regression.

The first experiments give a mixed picture. Sharing can transfer a skill that agents could not find alone, provided that it passes on the whole route to a success and that openness is high enough for the training time available. In Overcooked, the versions tested so far showed no overall benefit, and a test of whole-route sharing is pending. The reward filter and the Gossip Factor did not reliably protect the population from a bad agent. Judging peers by whether copying them pays off worked better, at a cost on slow-to-learn skills. Learned openness beat the best fixed setting in toy mazes only after retuning, and a preset timetable from open to closed did as well. The primary empirical claim — that selection-based off-policy gating outperforms fixed-rate sharing and importance-sampling correction in sparse-reward domains — therefore has limited support so far, and remains to be validated in larger domains by the study outlined in Section 7.

---

## References

Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. *ICML*.

Böhmer, W., Kurin, V., & Whiteson, S. (2020). Deep coordination graphs. *ICML*.

Brafman, R. I., & Tennenholtz, M. (2002). R-MAX: A general polynomial time algorithm for near-optimal reinforcement learning. *JMLR*, 3, 213–231.

Cully, A., & Demiris, Y. (2017). Quality and diversity optimization: A unifying modular framework. *IEEE TEVC*.

Espeholt, L., et al. (2018). IMPALA: Scalable distributed deep-RL with importance weighted actor-learner architectures. *ICML*.

Espeholt, L., et al. (2019). SEED RL: Scalable and efficient deep-RL with accelerated central inference. *arXiv:1910.06591*.

Horgan, D., et al. (2018). Distributed prioritized experience replay (APEX). *ICLR*.

Jaderberg, M., et al. (2017). Population based training of neural networks. *arXiv:1711.09846*.

Ndousse, K., et al. (2021). Emergent social learning via multi-agent reinforcement learning. *ICML*.

Pacchiano, A., et al. (2020). On optimism in model-based reinforcement learning. *arXiv*.

Pugh, J. K., Soros, L. B., & Stanley, K. O. (2016). Quality diversity: A new frontier for evolutionary computation. *Frontiers in Robotics and AI*.

Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2015). Prioritized experience replay. *ICLR*.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. *arXiv:1707.06347*.