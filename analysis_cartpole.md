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
- Delayed rewards (only know failure when pole falls)
- Need to balance competing objectives (center cart vs stabilize pole)