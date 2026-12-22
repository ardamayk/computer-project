# Precise reaching

TD3 policies for the UR5e, trained in a fast kinematic simulator and tested in Gazebo with MoveIt
collision checks. The [experiment log](../docs/deneyler.md) (in Turkish) describes every attempt.

- `sim.py`: batched forward kinematics, approximate collision checks and target sampling.
- `train.py`: seven training stages. Each stage adds one group of changes to the previous one.
- `runs/results.jsonl`: results in the fast simulator, 2000 targets for each run, three seeds for each stage.
- `runs/7_curriculum_s0.pt`: the policy used in the Gazebo tests.
- `velocity.py`: policies that control joint velocity under speed and acceleration limits.
- `torque.py`: estimates the joint torques a velocity policy needs.
- `gazebo/`: one row for each target tested in Gazebo.

## Gazebo results

Targets are 10 to 80 cm above the ground, at most 80 cm from the base and at least 20 cm from its axis.
A target counts as reached within 2 cm.

| Policy | Step time | Reached | Collision | Timeout |
|---|---|---|---|---|
| Stage 7 | 1 s | 100 of 100 | 0 | 0 |
| Stage 7 | joint speed limit of 1 rad/s | 20 of 20, 1.85 s on average | 0 | 0 |
| Original `auto_ep4000` | 1 s | 1 of 91, stopped early | 84 | 6 |

## Limits

- Gazebo drives the joints by position here, so acceleration and motor torque are not realistic.
- Stage 7 trained for 15000 iterations and the other stages for 5000, so part of its gain can come
  from longer training.
- The collision check in `sim.py` agreed with MoveIt on 98% of 4000 random poses. Use MoveIt for final results.
- `top_joint_speed` in the Gazebo files is not reliable, because Gazebo does not report the commanded speed.

## Usage

```bash
python fast/train.py --stages 7_curriculum --seeds 0 --iterations 15000

# With the UR5e simulation, MoveIt and add_ground.py running:
python evaluate.py --model fast/runs/7_curriculum_s0.pt --targets 100 --tolerance 0.02 --out result.csv
```
