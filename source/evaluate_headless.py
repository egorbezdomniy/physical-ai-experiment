import inference, jax

def evaluate(env, policy, args, cfg, is_dict_obs):
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    results = []
    for i in range(args.episodes):
        _, reward, grasp, success, error = inference.rollout_single_episode(
            env, policy, jax.random.PRNGKey(args.seed + i), cfg.episode_length,
            is_dict_obs, reset, step)
        results.append((float(reward), int(grasp), int(success), float(error)))
    import json
    print('RESULTS ' + json.dumps(results))

inference.run_interactive = evaluate
inference.main()
