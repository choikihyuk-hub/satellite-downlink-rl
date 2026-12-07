"""PPO 또는 DQN 학습 후 평가까지 실행한다.

예시:
    python train.py --algo ppo --seed 0 --timesteps 100000 --baud-rate 4e6

결과 (results/<run_name>/):
    train_episodes.csv            학습 중 에피소드별 기록 (학습 곡선용)
    eval_episodes.csv             학습이 끝난 정책을 deterministic으로 평가한 기록
    checkpoints/model_<N>_steps.zip  학습 중간 체크포인트 (--checkpoint-every 스텝마다)
    model.zip                     학습이 끝난 최종 모델
    config.json                   실행 설정

저장된 모델 불러오기: python run_model.py results/<run_name>/model.zip
"""

import argparse
import json
import os
import time

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from episode_logger import EpisodeLogger
from sat_env import ActionMaskWrapper, compute_action_mask, make_env

ALGORITHM_CLASSES = {"ppo": PPO, "dqn": DQN, "a2c": A2C, "maskable_ppo": MaskablePPO}
MASKED_ALGORITHMS = {"maskable_ppo"}
# v1(행동 3개, 육지 구분 없음) 결과는 results/, v2 결과는 results_v2/ 에 저장한다
RESULTS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_v2")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=ALGORITHM_CLASSES.keys(), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--baud-rate", type=float, default=4e6, help="transmitterBaudRate [bit/s]")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=20_000, help="체크포인트 저장 간격 [스텝]")
    # 알고리즘별 핵심 hyperparameter (지정하지 않으면 라이브러리 기본값)
    parser.add_argument("--target-update-interval", type=int, default=None, help="DQN: target network 갱신 간격 (기본 10000)")
    parser.add_argument("--n-steps", type=int, default=None, help="A2C·PPO: 업데이트 전에 모으는 스텝 수 (A2C 기본 5)")
    parser.add_argument("--ent-coef", type=float, default=None, help="A2C·PPO: entropy 계수 (기본 0)")
    parser.add_argument("--clip-range", type=float, default=None, help="PPO 계열: clip range (기본 0.2)")
    parser.add_argument("--failure-penalty", type=float, default=-10.0,
                        help="학습 중 실패 벌점. 평가는 비교를 위해 항상 -10으로 한다")
    parser.add_argument("--shield", action="store_true",
                        help="MaskablePPO에 안전 실드 추가 (휠>80%%면 Desat만, 배터리<15%%면 Charge만)")
    parser.add_argument("--shield-wheel-threshold", type=float, default=0.8,
                        help="실드가 Desat만 허용하는 휠 속도 기준 (최대 속도 대비 비율)")
    parser.add_argument("--shield-allow-charge", action="store_true",
                        help="실드가 휠 기준을 넘었을 때 Desat뿐 아니라 Charge도 허용")
    parser.add_argument("--tag", type=str, default="", help="실행 이름에 붙일 메모")
    return parser.parse_args()


def make_run_name(arguments: argparse.Namespace) -> str:
    run_name = f"{arguments.algo}_baud{arguments.baud_rate:.0e}_seed{arguments.seed}"
    if arguments.learning_rate is not None:
        run_name += f"_lr{arguments.learning_rate:.0e}"
    if arguments.gamma != 0.99:
        run_name += f"_gamma{arguments.gamma}"
    if arguments.target_update_interval is not None:
        run_name += f"_tui{arguments.target_update_interval}"
    if arguments.n_steps is not None:
        run_name += f"_nsteps{arguments.n_steps}"
    if arguments.ent_coef is not None:
        run_name += f"_ent{arguments.ent_coef:g}"
    if arguments.clip_range is not None:
        run_name += f"_clip{arguments.clip_range:g}"
    if arguments.failure_penalty != -10.0:
        run_name += f"_fp{abs(arguments.failure_penalty):g}"
    if arguments.shield:
        run_name += "_shield"
        if arguments.shield_wheel_threshold != 0.8:
            run_name += f"{round(arguments.shield_wheel_threshold * 100)}"
        if arguments.shield_allow_charge:
            run_name += "dc"  # Desat 또는 Charge 허용
    if arguments.tag:
        run_name += f"_{arguments.tag}"
    return run_name.replace("+0", "").replace("+", "")


def main() -> None:
    arguments = parse_arguments()
    torch.set_num_threads(1)  # 여러 실험을 병렬로 돌릴 때 CPU를 나눠 쓰도록

    run_name = make_run_name(arguments)
    run_directory = os.path.abspath(os.path.join(RESULTS_ROOT, run_name))
    os.makedirs(run_directory, exist_ok=True)
    with open(os.path.join(run_directory, "config.json"), "w") as config_file:
        json.dump(vars(arguments), config_file, indent=2)

    train_env = Monitor(
        EpisodeLogger(
            make_env(transmitter_baud_rate=arguments.baud_rate, failure_penalty=arguments.failure_penalty),
            os.path.join(run_directory, "train_episodes.csv"),
        )
    )
    if arguments.shield and arguments.algo not in MASKED_ALGORITHMS:
        raise ValueError("--shield는 maskable_ppo에서만 쓸 수 있다")
    if arguments.algo in MASKED_ALGORITHMS:
        train_env = ActionMaskWrapper(
            train_env,
            use_shield=arguments.shield,
            shield_wheel_threshold=arguments.shield_wheel_threshold,
            shield_allow_charge=arguments.shield_allow_charge,
        )

    algorithm_kwargs = {"gamma": arguments.gamma, "seed": arguments.seed, "verbose": 0}
    if arguments.learning_rate is not None:
        algorithm_kwargs["learning_rate"] = arguments.learning_rate
    optional_hyperparameters = {
        "target_update_interval": arguments.target_update_interval,
        "n_steps": arguments.n_steps,
        "ent_coef": arguments.ent_coef,
        "clip_range": arguments.clip_range,
    }
    algorithm_kwargs.update({name: value for name, value in optional_hyperparameters.items() if value is not None})
    model =ALGORITHM_CLASSES[arguments.algo]("MlpPolicy", train_env, **algorithm_kwargs)

    checkpoint_callback = CheckpointCallback(
        save_freq=arguments.checkpoint_every,
        save_path=os.path.join(run_directory, "checkpoints"),
        name_prefix="model",
    )

    start_time = time.time()
    model.learn(total_timesteps=arguments.timesteps, callback=checkpoint_callback)
    train_minutes = (time.time() - start_time) / 60
    model.save(os.path.join(run_directory, "model.zip"))
    print(f"[{run_name}] training done in {train_minutes:.1f} min", flush=True)

    eval_env = EpisodeLogger(
        make_env(transmitter_baud_rate=arguments.baud_rate),
        os.path.join(run_directory, "eval_episodes.csv"),
    )
    for episode_index in range(arguments.eval_episodes):
        observation, info = eval_env.reset(seed=10_000 + episode_index)
        done = False
        while not done:
            if arguments.algo in MASKED_ALGORITHMS:
                action, _ = model.predict(
                    observation,
                    deterministic=True,
                    action_masks=compute_action_mask(
                        observation,
                        arguments.shield,
                        arguments.shield_wheel_threshold,
                        arguments.shield_allow_charge,
                    ),
                )
            else:
                action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = eval_env.step(int(action))
            done = terminated or truncated
    print(f"[{run_name}] evaluation done ({arguments.eval_episodes} episodes)", flush=True)


if __name__ == "__main__":
    main()
