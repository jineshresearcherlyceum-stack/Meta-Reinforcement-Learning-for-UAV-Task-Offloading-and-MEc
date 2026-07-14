# Dynamic Meta-Reinforcement Learning Based UAV-Assisted MEC Framework with Perception-Aware CPU Budget Coupling

This repository hosts the source code implementation of the proposed framework, designed as a production-quality research project for PhD publications.

## Mathematical Formulations

### 1. Wireless Channel Model (Air-to-Ground)
The probability of a Line-of-Sight (LoS) connection between UAV $i$ and ground user $j$ is calculated as:
$$P_{\text{LoS}}(\theta_{ij}) = \frac{1}{1 + a \exp(-b [\theta_{ij} - a])}$$
where $\theta_{ij}$ is the elevation angle, and $a, b$ are suburban/urban/dense propagation environment parameters.

### 2. UAV Propulsion Power Model
For a rotary-wing UAV flying at velocity $V$, the propulsion power consumption is given by:
$$P_{\text{prop}}(V) = P_0 \left(1 + \frac{3V^2}{U_{\text{tip}}^2}\right) + P_i \sqrt{\sqrt{1 + \frac{V^4}{4v_i^4}} - \frac{V^2}{2v_i^2}} + \frac{1}{2} d_0 \rho s A V^3$$
where:
* $P_0, P_i$ are the profile power and induced power in hovering status.
* $U_{\text{tip}}$ is the rotor blade tip speed.
* $v_i$ is the mean rotor induced velocity in hover.
* $d_0$ is the fuselage drag ratio, $s$ is rotor solidity, and $A$ is rotor disc area.

### 3. Perception-Aware CPU Budget Coupling
The MEC server's CPU capacity $C_{\text{total}}$ is partitioned into:
$$C_{\text{perception}} + \sum_{k \in \mathcal{K}} C_{\text{task}, k} \le C_{\text{total}}$$
Where:
* $C_{\text{perception}}$ is dynamically scaled based on target detection load (fps, resolution, number of objects).
* $C_{\text{task}, k}$ is the offloaded user task processing CPU frequency allocation.

---

## Directory Structure

```
Dynamic_MetaRL_UAV/
├── configs/             # YAML configurations
├── datasets/            # Datasets (VisDrone, UAVDT, processed)
├── detection/           # YOLO/Object detection backbone & profiling
├── environment/         # Gymnasium multi-agent environment simulator
├── models/              # PyTorch meta-reinforcement learning policy (Reptile + PPO)
├── trainer/             # MetaRL trainer, fast adaptation & evaluation
├── utils/               # Logging, metrics tracker & plotting visualisers
├── scripts/             # Entrypoint run files (training, testing, ablation)
├── requirements.txt     # Dependency specifications
├── README.md            # Documentation
└── main.py              # Main driver script
```

### Detailed File Architecture and Map

Here is the exact description and purpose of every directory and file in this project:

#### 1. Project Root Directory
* [main.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/main.py): The main command-line orchestrator and entry point for the framework. It parses CLI arguments and runs the specified mode: `train`, `test`, or `ablation`.
* [requirements.txt](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/requirements.txt): Specification of Python library dependencies (e.g., PyTorch, Gymnasium, PyYAML).
* [.gitignore](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/.gitignore): Version control ignores for Python cache, output logs, checkpoints, etc.

#### 2. Configurations (`configs/`)
* [configs/config.yaml](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/configs/config.yaml): The master configuration file. It merges `training.yaml` and `environment.yaml` using dynamic includes and sets project-wide options like seed, device, and paths.
* [configs/environment.yaml](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/configs/environment.yaml): Specifies details for the UAV-MEC environment simulation, including channel model parameters, task generators, CPU scheduling limits, energy harvesting flags, and reward weights.
* [configs/training.yaml](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/configs/training.yaml): Specifies training parameters, including PPO clip/learning rates, Reptile meta-learning steps, Neural Network sizes (Actor/Critic), replay buffer capacities, and evaluation/adaptation guidelines.

#### 3. Environment Simulation (`environment/`)
* [environment/multi_uav_env.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/multi_uav_env.py): The core Gymnasium environment simulator representing the Multi-UAV Cooperative MEC Offloading problem.
* [environment/channel_model.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/channel_model.py): Implements the Air-to-Ground wireless channel model, including Path Loss, Line-of-Sight probability, and Nakagami-m fading models.
* [environment/task_generator.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/task_generator.py): Generates arrival processes of tasks at each User Equipment (UE) node.
* [environment/cpu_scheduler.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/cpu_scheduler.py): Performs dynamic resource scheduling and CPU budget partitioning at the MEC servers.
* [environment/energy_model.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/energy_model.py): Computes the UAV propulsion power (horizontal and hover flight modes) and communication transmit power energy models.
* [environment/mobility_model.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/mobility_model.py): Models UAV 3D mobility trajectories based on waypoints or random walks.
* [environment/reward_function.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/reward_function.py): Implements the multi-objective reward function incorporating latency, energy, fairness, and object detection accuracy.
* [environment/state_builder.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/state_builder.py): Packages the environment variables into flat, normalized observation vectors.
* [environment/wireless_model.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/environment/wireless_model.py): Exposes channel model exports for backward layout compatibility.

#### 4. Neural Network Models (`models/`)
* [models/actor.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/models/actor.py): Defines the MLP policy network that determines UAV flight velocities, offloading, and resource routing decisions.
* [models/critic.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/models/critic.py): Defines the value network that estimates state value function expectations.
* [models/ppo.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/models/ppo.py): Implements the custom Proximal Policy Optimization update logic.
* [models/replay_buffer.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/models/replay_buffer.py): Buffer structures (`RolloutBuffer`) for storing agent transition steps.
* [models/reptile.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/models/reptile.py): Implements the Reptile meta-learning algorithm outer loop gradient updates.

#### 5. Training, Adaptation, and Evaluation (`trainer/`)
* [trainer/meta_train.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/trainer/meta_train.py): Implements the `MetaTrainer` class which coordinates sampling task parameters and runs the main Reptile + PPO training loop.
* [trainer/adapt.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/trainer/adapt.py): Implements the `TaskAdaptor` class which runs inner-loop gradient steps to fine-tune the meta-policy for target scenarios.
* [trainer/evaluate.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/trainer/evaluate.py): Implements the `Evaluator` class that benchmarks policy outcomes against local, static, and greedy baselines.

#### 6. Object Detection Pipeline (`detection/`)
* [detection/detector.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/detection/detector.py): Wrapper APIs for object detectors (e.g. YOLO) to emulate perception accuracy.
* [detection/preprocess.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/detection/preprocess.py): Implements frame resizing, cropping, and normalisation tools for detection models.
* [detection/dataset_loader.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/detection/dataset_loader.py): Utilities to ingest datasets (VisDrone, UAVDT, etc.) and map custom labels.
* [detection/calibration.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/detection/calibration.py): Evaluates calibration metrics and handles model parameter alignment.

#### 7. Run Scripts (`scripts/`)
* [scripts/train.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/scripts/train.py): Training CLI module; parses configuration options, boots up loggers, instantiates `MetaTrainer`, and saves reward figures.
* [scripts/test.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/scripts/test.py): Testing/Evaluation CLI module; loads a meta-checkpoint, adapts to the target environment task, and benchmarks baseline performance metrics to CSV tables.
* [scripts/run_ablation.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/scripts/run_ablation.py): Runs ablation studies by disabling specific modules (e.g. training without CPU coupling) and outputs comparative results.

#### 8. Utility Helpers (`utils/`)
* [utils/config_loader.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/utils/config_loader.py): Dynamically loads and deep-merges YAML configurations recursively.
* [utils/logger.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/utils/logger.py): Configures stdout and file-based logs.
* [utils/metrics.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/utils/metrics.py): Collects training and evaluation performance indices.
* [utils/visualization.py](file:///c:/Users/resea/Downloads/UAV-Imple/Dynamic_MetaRL_UAV/utils/visualization.py): Handles plotting curves and training reports.

---

## Setup and Installation

### Requirements
* **Python**: `3.11`
* **Operating Systems**: Windows 10/11 or Linux (Ubuntu 20.04/22.04)

### Commands
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run Meta-Reinforcement Learning Training
python scripts/train.py --config configs/config.yaml

# 3. Adapt and Evaluate on a new scenario
python scripts/test.py --config configs/config.yaml --checkpoint outputs/checkpoints/meta_iter_1000.pt

# 4. Run Ablation Studies
python scripts/run_ablation.py --config configs/config.yaml
```
