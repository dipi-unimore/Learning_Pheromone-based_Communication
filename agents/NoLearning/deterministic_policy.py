import random

import numpy as np
from tqdm import tqdm
from numpy.typing import NDArray
from typing import Dict, Sequence, Tuple, TypedDict


CLUSTERING_POLICIES = ("phased", "walk-and-drop-follow")


class NoPheromonePhase(TypedDict):
    phase: str
    remaining_ticks: int


def deterministic_clustering_policy(
    agent_id: int,
    state: NDArray,
    threshold: float,
    sniff_patches: int,
    no_pheromone_state: Dict[int, NoPheromonePhase],
    pheromone_alternation_state: Dict[int, str],
) -> int:
    """
    Alternate 5-15 tick deposit and walk phases without detectable pheromone.
    When pheromone is sensed, reset that cycle and alternate deposit and follow.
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


def deterministic_scattering_policy(state: NDArray, threshold: float, sniff_patches: int) -> int:
    """
    Deposit when no patch exceeds the threshold; otherwise avoid pheromone.
    """

    if not np.any(state[:sniff_patches] > threshold):
        return 1
    return 3


def walk_and_drop_clustering_policy(state: NDArray, threshold: float, sniff_patches: int) -> int:
    """
    Follow pheromone above the threshold, or walk and deposit when none is sensed.
    """

    return 2 if np.any(state[:sniff_patches] > threshold) else 4


def validate_clustering_policy(clustering_policy: str, actions: Sequence[str]) -> None:
    if clustering_policy not in CLUSTERING_POLICIES:
        raise ValueError(f"Unknown clustering policy '{clustering_policy}'")
    if clustering_policy == "walk-and-drop-follow" and (
        len(actions) <= 4 or actions[4] != "walk-and-drop"
    ):
        raise ValueError("walk-and-drop-follow requires walk-and-drop as action 4")


def mixed_policy(
    mode: str,
    agent_id: int,
    state: NDArray,
    threshold: float,
    sniff_patches: int,
    no_pheromone_state: Dict[int, NoPheromonePhase],
    pheromone_alternation_state: Dict[int, str],
    clustering_policy: str = "phased",
) -> int:
    if mode == "c":
        if clustering_policy == "phased":
            return deterministic_clustering_policy(
                agent_id,
                state,
                threshold,
                sniff_patches,
                no_pheromone_state,
                pheromone_alternation_state,
            )
        if clustering_policy == "walk-and-drop-follow":
            return walk_and_drop_clustering_policy(state, threshold, sniff_patches)
        raise ValueError(f"Unknown clustering policy '{clustering_policy}'")
    if mode == "s":
        return deterministic_scattering_policy(state, threshold, sniff_patches)
    raise ValueError(f"Unknown agent mode '{mode}'")


def policy(state: NDArray, threshold: float) -> int:
    """
    Choose an action using a deterministic policy.
    """

    if np.all(state > threshold):
        action = 5
    else:
        action = 4
    return action

def run(env, params: Dict, episodes: int, visualizer=None) -> Tuple:
    """
    Run the simulation.
    """

    assert(params["scatter_learners"] == 0), "Only clustering agents are allowed, scattering agents must be 0!"
    learner_population = params['cluster_learners']
    
    # metrics data structs 
    reward_dict = {
        str(ep): {
            str(ag): 0 
            for ag in range(learner_population)
        }
        for ep in range(1, episodes + 1)
    }
    cluster_dict = {str(ep): 0.0 for ep in range(1, episodes + 1)}
    avg_reward_dict = []
    avg_cluster_dict = []

    print("Start running...\n")
        # follow_pheromone e se sei in un cluster lay_pheromone
    for ep in tqdm(range(1, episodes + 1), desc="EPISODES", colour='red', position=0, leave=False):
        env.reset()
        
        for tick in tqdm(range(1, params['episode_ticks'] + 1), desc="TICKS", colour='green', position=1, leave=False):
            for agent in env.agent_iter(max_iter=learner_population):
                cur_state, reward, _, _, _ = env.last(agent)
                action = policy(cur_state, env.sniff_threshold)
                env.step(action)
            
                reward_dict[str(ep)][str(agent)] += round(reward, 2)
            
            cluster_dict[str(ep)] += round(env.avg_cluster(), 2) 
            if visualizer != None:
                visualizer.render(
                    env.patches,
                    env.learners,
                    env.fov,
                    env.ph_fov
                )
        
        avg_rew = round((sum(reward_dict[str(ep)].values()) / params["episode_ticks"]) / learner_population, 4)
        avg_reward_dict.append(avg_rew)
        avg_cluster = round(cluster_dict[str(ep)] / params["episode_ticks"], 2)
        avg_cluster_dict.append(avg_cluster)

    env.close()
    if visualizer != None:
        visualizer.close()
    print("Training finished!\n")

    return avg_reward_dict, avg_cluster_dict