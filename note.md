##### Run evaluation:
python src/evaluate.py

##### View TensorBoard Logs 
tensorboard --logdir logs/baseline/
Open browser to http://localhost:6006 and take screenshots of:

Training reward curves
Episode length over time
Loss curves


#### Configuration Files (YAML)
- config_baseline.yaml
Sets parameters for baseline training
Environment, algorithm, training steps, trials

- config_custom.yaml
Same as baseline but for custom reward training

- config_extension.yaml
Configuration for extension experiments