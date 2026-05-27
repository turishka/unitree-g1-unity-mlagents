\# Unitree G1 Unity ML-Agents Balance



Unity project for importing the Unitree G1 humanoid robot and training a balance policy using Unity ML-Agents.



\## Project



\- Unity: Unity 6

\- Robot: Unitree G1

\- Simulation: Unity ArticulationBody physics

\- ML framework: Unity ML-Agents

\- Current task: balance / standing

\- Future task: walking



\## Main files



\- `Assets/Scripts/G1BalanceAgent.cs` — ML-Agent script

\- `Assets/Scenes/G1Training.unity` — training scene

\- `Assets/TrainingConfigs/G1Balance.yaml` — PPO training config

\- `Assets/Robots/Unitree/g1\_description` — Unitree G1 robot files

\- `Packages/manifest.json` — Unity package dependencies



\## Training command



From Anaconda Prompt:



```bat

conda activate mlagents

cd /d C:\\UnityRL

set CUDA\_VISIBLE\_DEVICES=-1

mlagents-learn unity-projects\\UnitreeWalkUnity\\Assets\\TrainingConfigs\\G1Balance.yaml --run-id=g1\_balance --force --torch-device cpu --timeout-wait 300

