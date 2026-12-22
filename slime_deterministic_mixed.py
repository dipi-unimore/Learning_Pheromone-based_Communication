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
from agents.utils.logger import Logger
from environments.slime.slime import Slime


DEFAULT_RANDOM_SEEDS = tuple(range(10, 101, 10))


def build_experiment_params() -> Dict:
    """
    Build the fixed mixed-population deterministic experiment parameters.
    """

    return {
        "cluster_learners": 10,
        "scatter_learners": 10,
        "actions": [
            "random-walk",
            "drop-chemical",
            "move-toward-chemical",
            "move-away-chemical",
        ],
        "sniff_threshold": 0.9,
        "sniff_patches": 5,
        "wiggle_patches": 5,
        "diffuse_area": 0.5,
        # scipy.ndimage.gaussian_filter requires integer radius.
        "diffuse_radius": 1,
        "evaporation": 0.95,
        "lay_area": 1,
        "lay_amount": 3,
        "cluster_threshold": 1,
        "cluster_radius": 1,
        "cluster_rew": 10,
        "cluster_penalty": -1,
        "scatter_rew": 0,
        "scatter_penalty": -1,
        "episode_ticks": 500,
        "W": 22,
        "H": 22,
        "PATCH_SIZE": 20,
        "TURTLE_SIZE": 16,
    }


def read_params(visualizer_params_path: str, logger_params_path: str) -> Tuple[Dict, Dict]:
    v_params, log_params = dict(), dict()

    try:
        with open(visualizer_params_path) as f:
            v_params = json.load(f)
    except Exception as e:
        print(f"[ERROR] could not open visualizer params file: {e}")

    try:
        with open(logger_params_path) as f:
            log_params = json.load(f)
    except Exception as e:
        print(f"[ERROR] could not open logger params file: {e}")

    return v_params, log_params


def create_logger(
    curdir: str,
    params: Dict,
    episodes: int,
    log_params: Dict,
    run_tag: str = "",
) -> Tuple[Logger, int]:
    """
    Create the logger using the same schema as slime_iql evaluation.
    """

    l_params = {"test_episodes": episodes}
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


def deterministic_clustering_policy(
    agent_id: int,
    state: np.ndarray,
    threshold: float,
    sniff_patches: int,
    no_pheromone_state: Dict[int, Dict[str, int]],
    pheromone_alternation_state: Dict[int, str],
) -> int:
    """
    Clustering policy:
    - if no patch in the sniffed area has pheromone strictly above threshold,
      follow a per-agent cycle:
      1) deposit pheromone (action 1) for a random 5..15 ticks,
      2) random-walk (action 0) for a random 5..15 ticks,
      and repeat while pheromone remains absent;
    - if at least one patch in the sniffed area is strictly above threshold,
      alternate per-agent actions while pheromone is sensed:
      drop-chemical (action 1), then move-toward-chemical (action 2), then repeat.
    """

    smells_pheromone = np.any(state[:sniff_patches] > threshold)

    if smells_pheromone:
        no_pheromone_state.pop(agent_id, None)

        next_phase = pheromone_alternation_state.get(agent_id, "drop")
        if next_phase == "drop":
            pheromone_alternation_state[agent_id] = "follow"
            return 1

        pheromone_alternation_state[agent_id] = "drop"
        return 2

    pheromone_alternation_state.pop(agent_id, None)

    phase_state = no_pheromone_state.get(agent_id)
    if phase_state is None:
        phase_state = {
            "phase": "drop",
            "remaining_ticks": random.randint(5, 15),
        }
        no_pheromone_state[agent_id] = phase_state

    action = 1 if phase_state["phase"] == "drop" else 0
    phase_state["remaining_ticks"] -= 1

    if phase_state["remaining_ticks"] == 0:
        if phase_state["phase"] == "drop":
            phase_state["phase"] = "walk"
        else:
            phase_state["phase"] = "drop"
        phase_state["remaining_ticks"] = random.randint(5, 15)

    return action


def deterministic_scattering_policy(state: np.ndarray, threshold: float, sniff_patches: int) -> int:
    """
    Scattering policy:
    - if no patch in the sniffed area has pheromone strictly above threshold,
      deposit pheromone (action 1);
    - otherwise move away from pheromone (action 3).
    """

    if not np.any(state[:sniff_patches] > threshold):
        return 1
    return 3


def deterministic_policy(
    mode: str,
    agent_id: int,
    state: np.ndarray,
    threshold: float,
    sniff_patches: int,
    no_pheromone_state: Dict[int, Dict[str, int]],
    pheromone_alternation_state: Dict[int, str],
) -> int:
    if mode == "c":
        return deterministic_clustering_policy(
            agent_id,
            state,
            threshold,
            sniff_patches,
            no_pheromone_state,
            pheromone_alternation_state,
        )
    if mode == "s":
        return deterministic_scattering_policy(state, threshold, sniff_patches)
    raise ValueError(f"Unknown agent mode '{mode}'")


def run(
    env: Slime,
    params: Dict,
    episodes: int,
    log_every: int,
    logger: Logger,
    visualizer=None,
) -> None:
    """
    Deterministic mixed-population evaluation loop with slime_iql-like logging.
    """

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
                action = deterministic_policy(
                    env.learners[int(agent)]["mode"],
                    int(agent),
                    state,
                    env.sniff_threshold,
                    env.sniff_patches,
                    no_pheromone_state,
                    pheromone_alternation_state,
                )
                env.step(action)

                if env.learners[int(agent)]["mode"] == "c":
                    # Keep action ids in 0..3 so counts map 1:1 to params["actions"] and Logger columns.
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


def main(args) -> None:
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    curdir = os.path.dirname(os.path.abspath(__file__))
    params = build_experiment_params()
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
    )

    run_start = datetime.datetime.now()
    run(
        env,
        params,
        args.episodes,
        log_every,
        logger,
        visualizer=env_vis,
    )
    run_end = datetime.datetime.now()
    logger.save_computation_time(run_end - run_start, train=False)
    print(f"Run time: {run_end - run_start}")
    print(f"CSV output: {logger.output_file}")


def check_args(args) -> bool:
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

    assert args.episodes > 0, "[ERROR] episodes must be > 0"
    return True


def run_experiments(args) -> None:
    if args.random_seeds:
        seeds = args.random_seeds
    elif args.random_seed is not None:
        seeds = [args.random_seed]
    else:
        seeds = DEFAULT_RANDOM_SEEDS

    for seed in seeds:
        run_args = argparse.Namespace(**vars(args))
        run_args.random_seed = seed
        print(f"\n[SEED {seed}] Current args: {run_args}")
        main(run_args)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()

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
    parser.add_argument("--episodes", type=int, default=100, required=False)
    parser.add_argument("--render", type=bool, default=False, required=False)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    if check_args(args):
        run_experiments(args)
