---
url: /blog/rl/rl-2-temporal-difference/
content_lang: en
title: 'Reinforcement Learning 2: Temporal-Difference Learning'
subtitle: null
date: 2026-03-26
author: ''
draft: false
description: Compare Monte Carlo and TD(0) updates on the same episode, then use SARSA to learn action values while exploring.
tldr: ''
categories: []
tags:
- Reinforcement Learning
show_toc: true
aliases:
- /posts/temporal-difference/
- /en/posts/temporal-difference/
abbrlink: temporal-difference
---

[Part 1 on Markov decision processes](rl-1-markov-decision-process.md) used a transition model and expected rewards to plan. What can we learn if we only observe the transitions the agent experiences?

Suppose a robot moves from $A$ to $B$ with reward 2, then reaches a terminal state with reward 4. With discount $\gamma=0.9$, the return from $A$ is $2+0.9\times4=5.6$. A Monte Carlo learner can use that number when the episode ends. A temporal-difference learner can update its estimate for $A$ as soon as the robot reaches $B$.

We keep the same reward convention as in Part 1. The transition from $S_t$ to $S_{t+1}$ yields $R_t$, and $r_t$ denotes the observed reward. First we estimate the state values of a fixed policy $\pi$. Then we use SARSA to improve the policy as we learn.

## Monte Carlo prediction

The state value $V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]$ is an expectation. To estimate it, run complete episodes under $\pi$. For an episode ending at $S_T$, compute the returns backward,

$$
G_T=0,\qquad G_t=R_t+\gamma G_{t+1},\quad t=T-1,\ldots,0.
$$

**Every-visit Monte Carlo** records a return for each visit to $s$, including repeated visits within the same episode. First-visit Monte Carlo uses only the first visit to $s$ in each episode. Returns from the same episode can be correlated.

Let $N(s)$ count the recorded visits and $M(s)$ sum their returns. Once $N(s)>0$, our estimate is

$$
V(s)=\frac{M(s)}{N(s)}
=\frac{1}{N(s)}\sum_{i=1}^{N(s)}G^{(i)}(s),
$$

where $G^{(i)}(s)$ is the return from the $i$th recorded visit. We can maintain this mean without storing the returns. Initialize $N(s)=0$ and $V(s)=0$. For each observed return $G$, update the count **before** using it in the denominator.

$$
\begin{aligned}
N(s)&\leftarrow N(s)+1,\\
V(s)&\leftarrow V(s)+\frac{G-V(s)}{N(s)}.
\end{aligned}
$$

For the robot's first visit to $A$, this sets $V(A)$ to 5.6. If its next visit yields a return of 2, the new estimate is $5.6+(2-5.6)/2=3.8$.

## One-step temporal-difference prediction

> [!note] Bootstrapping
> TD(0) uses the observed reward and the current estimate of the next state's value to construct a target. It can update after a single transition.

The Bellman expectation equation gives us a starting point,

$$
V^\pi(s)=\mathbb E_\pi[R_t+\gamma V^\pi(S_{t+1})\mid S_t=s].
$$

We can sample a transition without enumerating all possible next states. Replace the unknown $V^\pi$ on the right with our current estimate $V$. This gives the TD target $y_t$, the TD error $\delta_t$, and the update with step size $0<\alpha\le1$.

$$
\begin{aligned}
y_t&=\begin{cases}
r_t & \text{if the transition ends the task},\\
r_t+\gamma V(s_{t+1}) & \text{otherwise},
\end{cases}\\
\delta_t&=y_t-V(s_t),\\
V(s_t)&\leftarrow V(s_t)+\alpha\delta_t.
\end{aligned}
$$

A data collector can [truncate a trajectory](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) while the underlying task continues. If that cutoff lies outside the task definition, bootstrap from the last observed state. Setting its continuation value to zero would change the target.

### Two updates on the same episode

Return to the robot. Start both methods with $V(A)=V(B)=0$. For the first visit to each state, use $\alpha=1$.

| Transition | Monte Carlo target at episode end | Online TD(0) target at transition time |
| --- | --- | --- |
| $A\to B$ | $2+0.9\times4=5.6$ | $2+0.9\times0=2$ |
| $B\to\text{terminal}$ | $4$ | $4$ |

TD(0) has already updated $A$ when it learns that $B$ is worth 4. If the robot makes the same first move again, the next target for $A$ is 5.6. With $\alpha=1/N(A)=1/2$, the new estimate is 3.8. This averages the two **TD targets**, 2 and 5.6. Monte Carlo would average two realized returns of 5.6.

## SARSA for on-policy control

To choose between actions, we can estimate $Q^\pi(s,a)$ directly. For a fixed policy, its Bellman equation is

$$
Q^\pi(s,a)=\mathbb E_\pi\!
\left[R_t+\gamma Q^\pi(S_{t+1},A_{t+1})\mid S_t=s,A_t=a\right].
$$

The continuation term is zero at termination. Otherwise, draw the next action from the same policy the agent uses to act. The five observations $(s_t,a_t,r_t,s_{t+1},a_{t+1})$ give **SARSA** its name. For a nonterminal transition the update is

$$
\begin{aligned}
y_t&=r_t+\gamma Q(s_{t+1},a_{t+1}),\\
Q(s_t,a_t)&\leftarrow Q(s_t,a_t)+\alpha[y_t-Q(s_t,a_t)].
\end{aligned}
$$

![SARSA uses the next action selected by the behavior policy in the update for the current state and action.](Attachments/SARSA.png)

### Exploration and ties

A greedy policy selects an action from $B(s)=\arg\max_{b\in\mathcal A(s)}Q(s,b)$. If the agent always chooses greedily, it can miss a good action whose initial estimate is low.

For $0\le\epsilon\le1$, our $\epsilon$-greedy policy samples uniformly from **all** legal actions with probability $\epsilon$. With the remaining probability it samples uniformly from $B(s)$. For any legal action $a$,

$$
\pi(a\mid s)=\begin{cases}
\dfrac{\epsilon}{|\mathcal A(s)|}+\dfrac{1-\epsilon}{|B(s)|}
& a\in B(s),\\[6pt]
\dfrac{\epsilon}{|\mathcal A(s)|}& a\notin B(s).
\end{cases}
$$

For four legal actions, two tied maximizers, and $\epsilon=0.2$, each maximizer gets probability 0.45. Each other action gets 0.05.

### One episode of SARSA

1. Observe the initial nonterminal state $s$ and draw $a$ from the current $\epsilon$-greedy policy.
2. Execute $a$, observe reward $r$ and next state $s'$.
3. If $s'$ is terminal, set $y=r$. Otherwise, sample $a'$ from the current policy at $s'$ and set $y=r+\gamma Q(s',a')$.
4. Update $Q(s,a)\leftarrow Q(s,a)+\alpha[y-Q(s,a)]$.
5. If the episode ended, stop. Otherwise, set $(s,a)\leftarrow(s',a')$ and repeat from step 2.

Step 5 executes the action used in the target, even when it was exploratory. This makes SARSA **on-policy**. As the estimates change, so does the policy. With a fixed positive $\epsilon$, exploratory moves continue to affect the returns the agent learns to expect. An optimal greedy policy is not guaranteed by this procedure alone.

## Comparing SARSA and Q-learning on the five-state exercise

Use the [five-state exercise in Part 1](rl-1-markov-decision-process.md#a-five-state-exercise) with zero initial estimates, $\gamma=1$, and $\alpha=1$. These trajectories follow *Tabular RL*, pages 38 and 46.

The first episode follows S, A, B, C with rewards −1, 3, 3. Monte Carlo records returns 5, 6, 3. Online TD(0) writes −1, 3, 3 because it reads the successor's estimate before the successor receives its update. SARSA writes those same numbers to the three visited state-action pairs.

The second episode starts with S to B, earning 1. At B, $Q(B,C)=3$ and $Q(B,D)=0$. With $\epsilon=0.2$, the probabilities are 0.9 and 0.1. If both values tied, each action would have probability 0.5.

Q-learning uses the off-policy target $r_t+\gamma\max_b Q(s_{t+1},b)$ for a nonterminal successor. Its behavior policy can still explore. Compare the first update in the second episode.

| Action chosen at B | SARSA target for S to B | Q-learning target |
| --- | --- | --- |
| C | $1+3=4$ | $1+3=4$ |
| D | $1+0=1$ | $1+3=4$ |

In the second row, both methods subsequently update $Q(B,D)$ to 1 from the terminal transition. That later observation was unavailable when SARSA updated the preceding action.

For more on Monte Carlo prediction and on-policy TD control, see Chapters 5 and 6 of Sutton and Barto's [*Reinforcement Learning: An Introduction*](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf).
