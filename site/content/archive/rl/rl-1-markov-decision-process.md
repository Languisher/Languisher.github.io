---
url: /blog/rl/rl-1-markov-decision-process/
content_lang: en
title: 'Reinforcement Learning 1: Markov Decision Processes'
subtitle: null
date: 2026-03-21
author: ''
draft: false
description: How a policy turns a Markov decision process into a reward process, and how policy and value iteration find optimal actions.
tldr: ''
categories: []
tags:
- Reinforcement Learning
show_toc: true
aliases:
- /posts/markov-chain/
- /en/posts/markov-chain/
abbrlink: markov-chain
---

Suppose a robot can take a short, risky route to a charging station or a longer, reliable one. Which route should it take? A **Markov decision process** (MDP) describes how each action affects both the immediate reward and the states the robot might reach next.

These notes build on [Chapter 3 of *Hands-on Reinforcement Learning*](https://hrl.boyuai.com/chapter/1/%E9%A9%AC%E5%B0%94%E5%8F%AF%E5%A4%AB%E5%86%B3%E7%AD%96%E8%BF%87%E7%A8%8B/). We start with a system that evolves on its own, add rewards, and then give an agent a choice of actions.

## Stochastic processes

A **stochastic process** is a collection of random variables indexed by time. Here time is discrete and the state space is finite, $\mathcal S=\{s_1,\ldots,s_n\}$. The random variable $S_t$ describes the state at time $t$. A lowercase $s$ denotes one possible value. For a robot, a state might include its position, velocity, and battery level, each rounded to a discrete value.

A **transition** takes the system from $S_t$ to $S_{t+1}$. The system can stay in the same state. In general, the probability of reaching a particular state $s'$ can depend on the whole history,

$$
\Pr(S_{t+1}=s'\mid S_0=x_0,\ldots,S_t=x_t).
$$

## Markov chains

> [!note] The Markov property
> Once we know the current state, the earlier states give us no further information about the distribution of the next state.

For every history of positive probability, the Markov property says

$$
\begin{aligned}
&\Pr(S_{t+1}=s'\mid S_0=x_0,\ldots,S_t=s) \\
&\qquad=\Pr(S_{t+1}=s'\mid S_t=s).
\end{aligned}
$$

The choice of state matters. If the robot has momentum, two visits to the same position can lead to different next positions depending on its incoming velocity. Including velocity in the state can capture that dependence.

### Transition probabilities

We'll also assume **time homogeneity**. The transition probabilities stay the same at every time step. This extra assumption lets us use one matrix $P$ for all $t$.

$$
\begin{aligned}
P_{ij}&=p(s_j\mid s_i)=\Pr(S_{t+1}=s_j\mid S_t=s_i),\\
P&=\begin{bmatrix}
p(s_1\mid s_1)&\cdots&p(s_n\mid s_1)\\
\vdots&\ddots&\vdots\\
p(s_1\mid s_n)&\cdots&p(s_n\mid s_n)
\end{bmatrix}.
\end{aligned}
$$

Each row describes a current state. Each column identifies a possible next state. Every entry is nonnegative, and each row sums to one.

![Two successive transitions along one possible path.](Attachments/MarkovProcess.png)

The pair $(\mathcal S,P)$ specifies the dynamics of this Markov chain. To specify the distribution of entire paths, we also need an initial distribution $\mu_0$, which can put all its mass on one starting state.

### Sampling an episode

Sample $S_0$ from $\mu_0$. At each step, draw the next state from the row of $P$ for the current state. An **episode** starts at the initial state and ends when the system reaches a terminal state. A continuing process can run indefinitely.

![Two paths reach B. Both give the same probabilities for the next step from B.](Attachments/Pasted%20image%2020261208074948.png)

The figure uses $X_t$ for the random state and $S$ for the starting location. We start at $S$ and stop on first reaching $C$ or $D$. The path $S\to B\to C$ has probability $1/4$. The path $S\to A\to B\to C$ has probability $1/8$. The paths have different probabilities, yet the chance of moving to $C$ once we reach $B$ is $1/2$ in either case.

## Markov reward processes

> [!note] Reward, return, and value
> A reward belongs to one transition. A return sums discounted rewards along one trajectory. A state's value averages those returns over possible futures.

### Rewards and returns

Throughout this series, $R_t$ denotes the reward received on the transition **from** $S_t$ **to** $S_{t+1}$. Some books index this same reward as $R_{t+1}$. Assume the joint distribution of the reward and next state depends only on the current state and stays fixed over time.

The expected one-step reward is $r(s)=\mathbb E[R_t\mid S_t=s]$. The vector $\mathbf r=(r(s_1),\ldots,r(s_n))^\mathsf{T}$ collects these means. For computing expected returns, we can describe a **Markov reward process** (MRP) by $(\mathcal S,P,\mathbf r,\gamma)$. To simulate random rewards, we also need their distribution given the transition.

The **return** at time $t$ is

$$
G_t=R_t+\gamma R_{t+1}+\gamma^2 R_{t+2}+\cdots
=\sum_{k=0}^{\infty}\gamma^k R_{t+k}.
$$

![The first reward has weight one. Each later reward gets one more factor of the discount.](../../Excalidraw/Drawing%202026-12-08%2008.03.32.excalidraw.svg)

If an episode ends at $S_T$, the last reward is $R_{T-1}$ and $G_T=0$. We can set all subsequent rewards to zero. With bounded rewards and $0\le\gamma<1$, even an infinite trajectory has a finite return. A bounded horizon also permits $\gamma=1$. If the time remaining affects decisions, include it in the state.

### The Bellman equation

The **state value** $V(s)$ is the expected return starting from $s$. Separate the first reward, then condition on the next state. The Markov property lets us evaluate the remaining return using that state alone.

$$
\begin{aligned}
V(s)&=\mathbb E[G_t\mid S_t=s]\\
&=\mathbb E[R_t+\gamma G_{t+1}\mid S_t=s]\\
&=r(s)+\gamma\sum_{s'\in\mathcal S}p(s'\mid s)
  \mathbb E[G_{t+1}\mid S_{t+1}=s']\\
&=r(s)+\gamma\sum_{s'\in\mathcal S}p(s'\mid s)V(s').
\end{aligned}
$$

![Each branch contributes its probability times the discounted value of its successor.](Attachments/BellmanEquation.png)

Write one equation per state and stack the values in a column vector $\mathbf v$. For $0\le\gamma<1$ the system has a unique solution,

$$
\mathbf v=\mathbf r+\gamma P\mathbf v,
\qquad
\mathbf v=(I-\gamma P)^{-1}\mathbf r.
$$

In code, solve the linear system $(I-\gamma P)\mathbf v=\mathbf r$ directly. For an undiscounted episode with absorbing terminal states, set their values to zero and solve over transient states. The full matrix $I-P$ is singular.

## Markov decision processes

### Actions and policies

An **agent** observes $S_t=s$ and selects an action $A_t=a$ from the finite set $\mathcal A(s)$. The environment then produces $R_t$ and $S_{t+1}$. Given $(s,a)$, their joint distribution is independent of the earlier history. We use a time-homogeneous model and a **stationary Markov policy** $\pi(a\mid s)$, the probability of selecting $a$ in $s$.

| Quantity | Reward process | Decision process |
| --- | --- | --- |
| Choice at state $s$ | None | Sample $a$ from $\pi(\cdot\mid s)$ |
| Next state | $p(s'\mid s)$ | $p(s'\mid s,a)$ |
| Mean reward | $r(s)$ | $r(s,a)=\mathbb E[R_t\mid S_t=s,A_t=a]$ |

The tuple $(\mathcal S,\mathcal A,p,r,\gamma)$ describes the MDP for expected-return calculations. The policy determines how the agent acts in that environment.

### State values and action values

The **state value** $V^\pi(s)$ gives the expected return if we follow $\pi$ from $s$. The **action value** $Q^\pi(s,a)$ gives the expected return if we first take action $a$ and then follow $\pi$. We can evaluate that first action even if the policy would never choose it.

$$
\begin{aligned}
V^\pi(s)&=\mathbb E_\pi[G_t\mid S_t=s],\\
Q^\pi(s,a)&=r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)V^\pi(s'),\\
V^\pi(s)&=\sum_a\pi(a\mid s)Q^\pi(s,a).
\end{aligned}
$$

Each action sum runs over the legal actions at the indicated state. At a terminal state, the continuation value is zero. Substituting the second equation into the third gives the **Bellman expectation equation** for $V^\pi$.

$$
V^\pi(s)=\sum_a\pi(a\mid s)
\left[r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)V^\pi(s')\right].
$$

The outer sum averages over the agent's choices. The inner sum averages over the environment's response. Substituting in the opposite direction gives the equation for $Q^\pi$.

$$
\begin{aligned}
Q^\pi(s,a)&=r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)
\sum_{a'}\pi(a'\mid s')Q^\pi(s',a').
\end{aligned}
$$

For example, suppose the short route has action value 8 and the long route has action value 5 under the same continuation policy. A policy that takes the short route with probability $1/3$ has state value $8/3+10/3=6$ at this junction.

### Evaluating a fixed policy

Averaging over the actions of a stationary policy turns the MDP into an MRP with transition matrix $P_\pi$ and reward vector $\mathbf r_\pi$.

$$
\begin{aligned}
P_\pi(s,s')&=\sum_a\pi(a\mid s)p(s'\mid s,a),\\
r_\pi(s)&=\sum_a\pi(a\mid s)r(s,a).
\end{aligned}
$$

Substituting these averages into the Bellman equation gives the same linear system we solved for an MRP,

$$
(I-\gamma P_\pi)\mathbf v^\pi=\mathbf r_\pi.
$$

Solving it gives the value of each state under $\pi$. Choosing a policy requires comparing actions.

## Optimal policies

For the rest of this article, assume a finite MDP with bounded rewards and $0\le\gamma<1$. A single stationary deterministic policy $\pi^*$ can attain the maximum expected return from **every** state.

$$
V^*(s)=\max_\pi V^\pi(s)=V^{\pi^*}(s),
\qquad Q^*(s,a)=\max_\pi Q^\pi(s,a).
$$

In $Q^*(s,a)$, the first action is fixed. We choose optimally from the next state onward. This gives the **Bellman optimality equations**.

$$
\begin{aligned}
Q^*(s,a)&=r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)V^*(s'),\\
V^*(s)&=\max_{a\in\mathcal A(s)} Q^*(s,a).
\end{aligned}
$$

Substitute the second line into the first to see where the next choice occurs.

$$
Q^*(s,a)=r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)\max_{a'}Q^*(s',a').
$$

The maximum sits inside the sum because the agent observes $s'$ before choosing $a'$. For a terminal successor, take its contribution to the sum to be zero. Any policy that selects a maximizing action at each nonterminal state is optimal. Equivalently, choose a deterministic policy satisfying

$$
\pi^*(s)\in\arg\max_{a\in\mathcal A(s)} Q^*(s,a).
$$

## Planning with a known model

Both algorithms below use the same one-step calculation for a candidate value function $V$.

$$
q_V(s,a)=r(s,a)+\gamma\sum_{s'}p(s'\mid s,a)V(s').
$$

### Policy iteration

Start with any deterministic policy. **Evaluate** the current policy $\pi_i$, then **improve** it by choosing an action that maximizes $q_{V^{\pi_i}}(s,a)$. The old action remains available, so

$$
Q^{\pi_i}(s,\pi_{i+1}(s))\ge V^{\pi_i}(s).
$$

The policy improvement theorem then gives $V^{\pi_{i+1}}(s)\ge V^{\pi_i}(s)$ for every state. Keeping the old action on ties prevents needless switching.

```text
Choose a legal action for each nonterminal state to form policy π.
Repeat:
    Solve (I − γPπ)v = rπ for the current policy.
    Copy π to next_policy.
    For each nonterminal state s:
        Find the actions that maximize q_v(s, a).
        If π(s) is outside this set, choose a maximizer for next_policy(s).
    If next_policy equals π, return π and v.
    Set π to next_policy.
```

With exact evaluation, this procedure terminates at an optimal policy. For large state spaces, we can approximate the evaluation step by repeated sweeps, starting with $V_0=0$.

$$
V_{k+1}(s)=\sum_a\pi_i(a\mid s)q_{V_k}(s,a).
$$

Keep terminal values at zero. For a fixed policy the sweeps converge to $V^{\pi_i}$. Stopping when $\max_s|V_{k+1}(s)-V_k(s)|$ falls below a tolerance saves work, but small errors can change which action wins a close comparison.

### Value iteration

Value iteration chooses the best action during each sweep. It updates every state using the previous sweep's values,

$$
V_{k+1}(s)=\max_a q_{V_k}(s,a).
$$

The update contracts the maximum absolute difference between two value functions by a factor of at most $\gamma$. Its unique fixed point is $V^*$. For example, if the largest change in a sweep is $\delta$, the error of the **previous** iterate satisfies $\lVert V_k-V^*\rVert_\infty\le\delta/(1-\gamma)$. A discount close to one makes the same stopping tolerance less informative.

Once the values converge, choose $\pi^*(s)\in\arg\max_a q_{V^*}(s,a)$ at each nonterminal state. With a finite number of sweeps, the greedy policy uses an approximation to $V^*$.

[Part 2 on temporal-difference learning](rl-2-temporal-difference.md) replaces the model-based sums with observations from individual transitions.

## A five-state exercise

The example on page 28 of *Dynamic Programming* names each action after its destination. Each action leads there deterministically. States C and D are terminal.

| State | First choice and reward | Second choice and reward |
| --- | --- | --- |
| S | A, −1 | B, +1 |
| A | B, +3 | C, +2 |
| B | C, +3 | D, +1 |

Under the uniform policy, the transition row for A in order S, A, B, C, D is $(0,0,1/2,1/2,0)$ and the mean immediate reward is 2.5. Along the path S to A to B to C the returns from the three nonterminal states are 5, 6, 3 with $\gamma=1$, and 1.25, 4.5, 3 with $\gamma=1/2$.

### Comparing the two iterations

This example is acyclic and ends within three moves, so we can use $\gamma=1$. Backward evaluation under the uniform policy gives $V(B)=2$, $V(A)=(3+2+2)/2=3.5$, and $V(S)=(2.5+3)/2=2.75$.

The first greedy improvement sends S to B because 3 beats 2.5. It also sends A to B and B to C. After evaluating this new policy, A is worth 6. At S, the route through A now wins by 5 to 4. A final evaluation confirms that the policy is stable.

With synchronous value iteration from zero, the values propagate one step per sweep (*Dynamic Programming*, page 38).

| Sweep | S | A | B |
| --- | --- | --- | --- |
| 0 | 0 | 0 | 0 |
| 1 | 1 | 3 | 3 |
| 2 | 4 | 6 | 3 |
| 3 | 5 | 6 | 3 |

### Alternating turns in a zero-sum game

Measure a tic-tac-toe position from X's perspective. At an X node take the maximum child value. At an O node take the minimum. Assign terminal values 1, 0, and −1 for an X win, draw, and O win. In the example on page 47, O must occupy the middle-left square to block X's left column. X then blocks the middle row at middle-right. Optimal continuation gives a draw.

## Further reading

- [Hands-on Reinforcement Learning, Chapter 3](https://hrl.boyuai.com/chapter/1/%E9%A9%AC%E5%B0%94%E5%8F%AF%E5%A4%AB%E5%86%B3%E7%AD%96%E8%BF%87%E7%A8%8B/) (in Chinese)
- Berkeley CS 188 on [value iteration](https://inst.eecs.berkeley.edu/~cs188/textbook/mdp/value-iteration.html) and [policy iteration](https://inst.eecs.berkeley.edu/~cs188/textbook/mdp/policies-iteration.html)
