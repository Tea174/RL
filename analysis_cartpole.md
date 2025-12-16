# CartPole-v1 Environment Analysis

## Environment Description
- **Goal**: Keep the pole balanced upright on a moving cart
- **Episode Termination**: Pole angle > 12° or cart position > 2.4 units or timesteps > 500
- **Success Criterion**: Episode length = 500 (pole stayed balanced entire time)

## State Space (4 dimensions)
1. Cart Position: [-4.8, 4.8]
2. Cart Velocity: [-∞, ∞]
3. Pole Angle: [-24°, 24°]
4. Pole Angular Velocity: [-∞, ∞]

## Action Space (2 discrete actions)
- 0: Push cart to the LEFT
- 1: Push cart to the RIGHT

## Default Reward Structure
- +1 for every timestep the pole remains upright
- Episode ends when pole falls or cart goes out of bounds
- Maximum reward per episode: 500

## Challenges
- Sparse reward: +1 per timestep provides no feedback on HOW to balance
- Delayed rewards (only know failure when pole falls)
- Need to balance competing objectives (center cart vs stabilize pole)

-----------------------------------------------------------------------------
### Results:
- Custom reward achieved 192 ± 18 (vs baseline 366 ± 125)
- **Lower variance** → More stable/consistent learning
- **Lower mean** → Overly aggressive penalties reduced performance

### Analysis:
The custom reward successfully reduced training variance by 86% 
(18 vs 125), indicating more reliable learning. However, the 
aggressive penalty weights (-2.0 for angle) reduced overall 
performance by 48%. 

### Conclusion:
Custom reward improved **stability** but hurt **performance**. 
Future work should tune penalty weights (reduce to -0.5 for angle) 
to maintain both stability and high performance.