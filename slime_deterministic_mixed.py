import argparse
import datetime
import itertools
import json
import os
import random
from typing import Dict, Tuple

import numpy as np
from tqdm import tqdm

from agents.IQLearning import iql
from agents.NoLearning import deterministic_policy
from agents.utils.logger import Logger
from environments.slime.slime import Slime


def read_params(visualizer_params_path: str, logger_params_path: str) -> Tuple[Dict, Dict]:
    with open(visualizer_params_path, encoding="utf-8") as f:
        v_params = json.load(f)
    with open(logger_params_path, encoding="utf-8") as f:
        log_params = json.load(f)
    return v_params, log_params


def read_nolearn_params(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        params = json.load(f)

    if not isinstance(params, dict):
        raise ValueError(f"{path}: expected a JSON object")
    if not isinstance(params.get("env_params"), dict):
        raise ValueError(f"{path}: env_params must be an object")
    seeds = params.get("random_seeds")
    if not isinstance(seeds, list) or not seeds or any(
        type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds
    ):
        raise ValueError(f"{path}: random_seeds must be a non-empty list of integers in [0, 2**32)")
    if type(params.get("episodes")) is not int or params["episodes"] <= 0:
        raise ValueError(f"{path}: episodes must be a positive integer")
    if not isinstance(params.get("render"), bool):
        raise ValueError(f"{path}: render must be a boolean")
    return params


def create_logger(
    curdir: str,
    params: Dict,
    episodes: int,
    log_params: Dict,
    run_tag: str = "",
    clustering_policy: str = "phased",
) -> Tuple[Logger, int]:
    """
    Create the logger using the same schema as slime_iql evaluation.
    """

    l_params = {"test_episodes": episodes, "clustering_policy": clustering_policy}
    log_every = log_params["test_log_every"]
    buffer_size = log_params["buffer_size"]
    logger = Logger(
        curdir,
        params,
        l_params,
        log_params,
        train=False,
        buffer_size=buffer_size,
        weights_file="deterministic_policy",
        run_tag=run_tag,
    )
    return logger, log_every


def run(
    env: Slime,
    params: Dict,
    episodes: int,
    log_every: int,
    logger: Logger,
    visualizer=None,
    clustering_policy: str = "phased",
) -> None:
    """
    Deterministic mixed-population evaluation loop with slime_iql-like logging.
    """

    deterministic_policy.validate_clustering_policy(clustering_policy, params["actions"])
    n_obs = env.observations_n()
    n_actions = env.actions_n()
    (
        _test_episodes,
        cluster_dict,
        cluster_actions_dict,
        cluster_action_dict,
        cluster_reward_dict,
        scatter_actions_dict,
        scatter_action_dict,
        scatter_reward_dict,
    ) = iql.create_agent(params, {"test_episodes": episodes}, n_obs, n_actions, train=False)

    agents_num = env.cluster_learners + env.scatter_learners
    only_cluster_dict = {str(ep): 0.0 for ep in range(1, episodes + 1)}
    mixed_cluster_dict = {str(ep): 0.0 for ep in range(1, episodes + 1)}
    only_scatter_dict = {str(ep): 0.0 for ep in range(1, episodes + 1)}
    mixed_scatter_dict = {str(ep): 0.0 for ep in range(1, episodes + 1)}

    print("Start deterministic mixed run...\n")
    no_pheromone_state = {}
    pheromone_alternation_state = {}

    for ep in tqdm(range(1, episodes + 1), desc="EPISODES", colour="red", leave=False):
        env.reset()
        no_pheromone_state.clear()
        pheromone_alternation_state.clear()
        for tick in tqdm(range(1, params["episode_ticks"] + 1), desc="TICKS", colour="green", leave=False):
            for agent in env.agent_iter(max_iter=agents_num):
                state, reward, _, _, _ = env.last(agent)
                action = deterministic_policy.mixed_policy(
                    env.learners[int(agent)]["mode"],
                    int(agent),
                    state,
                    env.sniff_threshold,
                    env.sniff_patches,
                    no_pheromone_state,
                    pheromone_alternation_state,
                    clustering_policy,
                )
                env.step(action)

                if env.learners[int(agent)]["mode"] == "c":
                    cluster_actions_dict[str(ep)][str(action)] += 1
                    cluster_action_dict[str(ep)][str(agent)][str(action)] += 1
                    cluster_reward_dict[str(ep)][str(agent)] += round(reward, 2)
                elif env.learners[int(agent)]["mode"] == "s":
                    scatter_actions_dict[str(ep)][str(action)] += 1
                    scatter_action_dict[str(ep)][str(agent)][str(action)] += 1
                    scatter_reward_dict[str(ep)][str(agent)] += round(reward, 2)

            if env.cluster_learners == 0 or env.scatter_learners == 0:
                cluster_dict[str(ep)] += round(env.avg_cluster(), 2)
            else:
                (
                    avg_only_cluster,
                    avg_mixed_cluster,
                    avg_only_scatter,
                    avg_mixed_scatter,
                ) = env.avg_cluster()
                only_cluster_dict[str(ep)] += round(avg_only_cluster, 2)
                mixed_cluster_dict[str(ep)] += round(avg_mixed_cluster, 2)
                only_scatter_dict[str(ep)] += round(avg_only_scatter, 2)
                mixed_scatter_dict[str(ep)] += round(avg_mixed_scatter, 2)

            if visualizer is not None:
                visualizer.render(
                    env.patches,
                    env.learners,
                    env.fov,
                    env.ph_fov,
                )

        if ep % log_every == 0:
            value = [ep, tick * ep]

            if env.cluster_learners == 0 or env.scatter_learners == 0:
                avg_cluster = round(cluster_dict[str(ep)] / params["episode_ticks"], 2)
                value.append(avg_cluster)
            else:
                avg_only_cluster = round(only_cluster_dict[str(ep)] / params["episode_ticks"], 2)
                value.append(avg_only_cluster)
                avg_mixed_cluster = round(mixed_cluster_dict[str(ep)] / params["episode_ticks"], 2)
                value.append(avg_mixed_cluster)
                avg_only_scatter = round(only_scatter_dict[str(ep)] / params["episode_ticks"], 2)
                value.append(avg_only_scatter)
                avg_mixed_scatter = round(mixed_scatter_dict[str(ep)] / params["episode_ticks"], 2)
                value.append(avg_mixed_scatter)

            if params["cluster_learners"] > 0:
                cluster_avg_rew = round(
                    (sum(cluster_reward_dict[str(ep)].values()) / params["episode_ticks"]) / params["cluster_learners"],
                    4,
                )
                value.append(cluster_avg_rew)
                value.extend(list(cluster_actions_dict[str(ep)].values()))
                tmp = [list(v.values()) for v in cluster_action_dict[str(ep)].values()]
                value.extend(list(itertools.chain(*tmp)))

            if params["scatter_learners"] > 0:
                scatter_avg_rew = round(
                    (sum(scatter_reward_dict[str(ep)].values()) / params["episode_ticks"]) / params["scatter_learners"],
                    4,
                )
                value.append(scatter_avg_rew)
                value.extend(list(scatter_actions_dict[str(ep)].values()))
                tmp = [list(v.values()) for v in scatter_action_dict[str(ep)].values()]
                value.extend(list(itertools.chain(*tmp)))

            logger.load_value(value)

    logger.empty_table()
    env.close()
    if visualizer is not None:
        visualizer.close()
    print("Deterministic mixed run finished!\n")


def main(args, params: Dict) -> None:
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    curdir = os.path.dirname(os.path.abspath(__file__))
    v_params, log_params = read_params(args.visualizer_params_path, args.logger_params_path)

    env = Slime(args.random_seed, **params)
    if args.render:
        from environments.slime.slime import SlimeVisualizer

        env_vis = SlimeVisualizer(env.W_pixels, env.H_pixels, **v_params)
    else:
        env_vis = None

    logger, log_every = create_logger(
        curdir,
        params,
        args.episodes,
        log_params,
        run_tag=f"det_mixed_seed_{args.random_seed}",
        clustering_policy=args.clustering_policy,
    )

    run_start = datetime.datetime.now()
    run(
        env,
        params,
        args.episodes,
        log_every,
        logger,
        visualizer=env_vis,
        clustering_policy=args.clustering_policy,
    )
    run_end = datetime.datetime.now()
    logger.save_computation_time(run_end - run_start, train=False)
    print(f"Run time: {run_end - run_start}")
    print(f"CSV output: {logger.output_file}")


def check_args(args) -> bool:
    assert (
        args.nolearn_params_path != ""
        and os.path.isfile(args.nolearn_params_path)
        and args.nolearn_params_path.endswith(".json")
    ), "[ERROR] no-learning params path is empty or is not a file or is not a json file"

    assert (
        args.visualizer_params_path != ""
        and os.path.isfile(args.visualizer_params_path)
        and args.visualizer_params_path.endswith(".json")
    ), "[ERROR] visualizer params path is empty or is not a file or is not a json file"

    assert (
        args.logger_params_path != ""
        and os.path.isfile(args.logger_params_path)
        and args.logger_params_path.endswith(".json")
    ), "[ERROR] logger params path is empty or is not a file or is not a json file"

    assert args.episodes is None or args.episodes > 0, "[ERROR] episodes must be > 0"
    return True


def run_experiments(args) -> None:
    config = read_nolearn_params(args.nolearn_params_path)
    clustering_policy = (
        args.clustering_policy
        if args.clustering_policy is not None
        else config.get("clustering_policy", "phased")
    )
    deterministic_policy.validate_clustering_policy(
        clustering_policy, config["env_params"]["actions"]
    )
    if args.random_seeds:
        seeds = args.random_seeds
    elif args.random_seed is not None:
        seeds = [args.random_seed]
    else:
        seeds = config["random_seeds"]

    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Random seeds must be integers in [0, 2**32)")

    for seed in seeds:
        run_args = argparse.Namespace(**vars(args))
        run_args.random_seed = seed
        run_args.episodes = args.episodes if args.episodes is not None else config["episodes"]
        run_args.render = args.render if args.render is not None else config["render"]
        run_args.clustering_policy = clustering_policy
        print(f"\n[SEED {seed}] Current args: {run_args}")
        main(run_args, config["env_params"])


def parse_bool(value: str) -> bool:
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    raise argparse.ArgumentTypeError("expected True or False")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--nolearn_params_path",
        type=str,
        default="agents/NoLearning/config/nolearn-params.json",
        required=False,
    )
    parser.add_argument(
        "--visualizer_params_path",
        type=str,
        default="environments/slime/config/env_visualizer-params.json",
        required=False,
    )
    parser.add_argument(
        "--logger_params_path",
        type=str,
        default="agents/NoLearning/config/logger-params.json",
        required=False,
    )
    parser.add_argument("--random_seed", type=int, default=None, required=False)
    parser.add_argument("--random_seeds", type=int, nargs="+", default=None, required=False)
    parser.add_argument("--episodes", type=int, default=None, required=False)
    parser.add_argument("--render", type=parse_bool, default=None, required=False)
    parser.add_argument("--clustering_policy", choices=deterministic_policy.CLUSTERING_POLICIES, default=None)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if check_args(args):
        run_experiments(args)
