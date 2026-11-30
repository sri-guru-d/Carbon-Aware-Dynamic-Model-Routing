# 🌱 Carbon-Aware Dynamic Model Routing for Sustainable AI Inference

[![Python](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![Gymnasium](https://shields.io)](https://farama.org)

A Deep Reinforcement Learning framework that dynamically routes incoming AI inference queries across **Small Eco**, **Medium**, and **Large Frontier** models in real time—balancing response accuracy against diurnal solar grid carbon intensity, server queue backlogs, and GPU thermal limits.

> **Author:** Sri Gurubaghuvela D, Ph.D. Research Scholar (HTRA), Dept. of Computer Science and Engineering, NIT Tiruchirappalli (NIT-T).

---

## 📌 Problem Overview & Why RL is Mandatory
Modern AI data centers face a sequential multi-objective trade-off:
* **Large Frontier Models** deliver peak accuracy (`+3.0`) but consume high power (`1.00`), clear queues slowly (`0.12`), and heat up GPUs (`+0.09`).
* **Small Eco-Models** clear queues rapidly (`0.32`) with low power (`0.20`) and active GPU cooling (`-0.07`), at lower accuracy (`+1.0`).
* **Grid Carbon Intensity** fluctuates across a 24-hour solar wave.

Static `If-Else` heuristics (e.g., *use the Large Model whenever grid carbon is low*) fail because they ignore **delayed sequential consequences**—causing severe request queue overflows (`42.02` crashes/day) and GPU thermal throttling (`59.96` throttles/day).

---

## 🧠 MDP Formulation (`CarbonAwareGreenAIEnv`)
* **State Space ($\mathcal{S} \in [0,1]^4$):** `[queue_level, carbon_intensity, time_of_day, gpu_temperature]`
* **Action Space ($\mathcal{A} = \{0, 1, 2\}$):**
  * `0`: Small Eco-Model
  * `1`: Medium Balanced Model
  * `2`: Large Heavy-Model
* **Reward Function ($\mathcal{R}$):**
  $$R_t = R_{\text{accuracy}}(a_t) - 2.2 \cdot (P_{a_t} \cdot c_t) - 5.0 \cdot \mathbb{I}(q_{t+1} \ge 0.95) - 4.0 \cdot \mathbb{I}(T_{t+1} \ge 0.90)$$

---

## 📊 Experimental Results (100 Unseen 24-Hour Episodes)

| Algorithm | Avg Reward | Raw Accuracy | Carbon Used | Queue Crashes | Thermal Throttles |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based (`If-Else`)** | `-247.02` | **273.2** | **31.95** | `42.02` | `59.96` |
| **Deep SARSA (On-Policy)** | `160.34` | `266.3` | `40.14` | `0.62` | `3.64` |
| **Standard DQN (Off-Policy)** | `173.91` | `265.4` | `40.49` | `0.49` | **0.00** |
| **Double DQN (Proposed)** | **174.22** | `259.6` | `38.18` | **0.26** | `0.03` |

### Key Highlights
* **99.7% Reduction in System Failures:** Double DQN cuts queue crashes and thermal throttles from `101.98` total violations/day down to `0.29`, while keeping accuracy within `< 5%` of the reckless heuristic.
* **Deadly Triad Stabilization:** Decoupling action selection and target evaluation in Double DQN eliminates Q-value overestimation bias observed in Standard DQN.

---

## 🚀 Quickstart
```bash
git clone https://github.com<your-username>/carbon-aware-rl-model-routing.git
cd carbon-aware-rl-model-routing
pip install gymnasium torch numpy matplotlib
```
Open `Carbon_Aware_GreenAI_RL.ipynb` in Google Colab or Jupyter Notebook and run all cells to generate:
1. Pre-training MDP & 24-hour solar cycle diagnostics
2. Learning convergence & Deadly Triad Q-value overestimation curves
3. Learned 2D Policy Decision Map (`Queue` vs. `Grid Carbon`)
4. 24-hour operational rollout timeline & "What-If" scenario stress-test table
