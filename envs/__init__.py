from gymnasium.envs.registration import register, registry

# gym.make("Procgen-v0", env_name="maze", num_levels=200, ...)
if "Procgen-v0" not in registry:
    register(id="Procgen-v0", entry_point="envs.procgen_wrapper:ProcgenEnv")