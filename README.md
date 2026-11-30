# 🌱 Carbon-Aware Dynamic Model Routing for Sustainable AI Inference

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
  $$R_t = R_{\text{accuracy}}(a_t) - 1.6 \cdot (P_{a_t} \cdot c_t) - 5.0 \cdot \mathbb{I}(q_{t+1} \ge 0.95) - 4.0 \cdot \mathbb{I}(T_{t+1} \ge 0.90)$$

---

## 📊 Experimental Results (100 Unseen 24-Hour Episodes)

| Algorithm | Avg Reward | Accuracy | Carbon Used | Queue Crashes | Thermal Throttles |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based (`If-Else`)** | `-227.85` | `273.2` | **31.95** | `42.02` | `59.96` |
| **Deep SARSA (On-Policy)** | **201.82** | `270.3` | `41.44` | **0.44** | **0.00** |
| **Standard DQN (Off-Policy)** | `199.03` | `271.5` | `43.78` | `0.49` | **0.00** |
| **Double DQN (Proposed)** | `201.62` | **273.8** | `43.41` | `0.53` | `0.01` |

### Key Highlights
* **Higher Accuracy & 99.5% Fewer Failures:** Double DQN achieves the highest accuracy (`273.8` vs. `273.2`) while cutting total system violations from `101.98` per day down to `0.54` (`+429.47` reward gain over the `If-Else` rule).
* **Deadly Triad Stabilization:** Double DQN outperforms Standard DQN in both cumulative reward (`201.62` vs. `199.03`) and inference accuracy (`273.8` vs. `271.5`) while using less carbon (`43.41` vs. `43.78`).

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
