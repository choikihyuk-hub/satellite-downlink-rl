# 위성 다운링크 스케줄링 강화학습

충남대학교 강화학습 텀프로젝트 (2026-2) 저장소입니다.

지구 관측 위성이 배터리·저장 공간·반작용휠·지상국 교신 시간의 제약 아래에서 1분마다 **Scan(관측) / Charge(충전) / Downlink(전송) / Desat(반작용휠 감속)** 중 무엇을 할지 강화학습으로 결정한다. 목표는 한 궤도(95분) 동안 지상국에 내려보내는 **육지 관측 데이터**를 최대로 하면서 위성이 고장 나지 않게 운용하는 것이다.

**사용설명서: [`docs/사용설명서.md`](docs/사용설명서.md)** · 결과 분석 보고서: [`보고서.md`](보고서.md) · 발표자료: [`발표자료/발표자료_위성다운링크_RL.pptx`](발표자료/발표자료_위성다운링크_RL.pptx)

## 프로젝트 내용

### 1. 문제 정의
저궤도 위성은 하루에 몇 번, 한 번에 몇 분씩만 지상국과 교신할 수 있다. 관측·충전·전송·휠 감속은 서로 자세가 달라 동시에 할 수 없고, 관측과 충전은 그 자체로는 보상이 없고 나중의 교신 시간에야 성과로 이어진다. 이 지연된 보상과 복합 제약 아래에서의 순차적 의사결정 문제를 강화학습으로 푼다.

### 2. 환경 구성
Basilisk 위성 시뮬레이터 기반의 [BSK-RL](https://avslab.github.io/bsk_rl)을 이용해 Gymnasium 환경을 직접 설계했다. 궤도·전력·자세·데이터 저장과 전송·지상국 가시성은 시뮬레이터가 물리적으로 계산하고, 보상 함수(내려보낸 육지 데이터), 육지/바다 관측, 행동 마스크, 안전 실드는 직접 작성했다.

### 3. 강화학습 알고리즘
수업에서 다룬 Q-learning(표 기반), DQN, A2C, PPO와 행동 마스킹을 쓰는 MaskablePPO를 같은 조건에서 비교했다. 실패 원인 분석을 바탕으로 위성 FDIR과 비슷한 안전 실드를 더하고, 알고리즘별 hyperparameter와 다운링크 대역폭을 바꿔 가며 실험했다 (총 114회 학습).

### 4. 결과
기본 설정에서 MaskablePPO만 사람이 만든 개선 규칙을 넘었고, 안전 실드를 더해 규칙과 같은 성공률(90%, 이론상 상한 95%)을 얻었다. 최종 모델은 규칙 대비 16% 더 많은 데이터를 내려보냈다.

| 정책 (4 Mbit/s, 같은 평가 조건 20개, seed 3개) | 평균 보상 | 성공률 |
| --- | --- | --- |
| **최종 모델**: MaskablePPO + 개선 실드 + 최적 hyperparameter (30만 step) | **94.4 ± 6.0** | 88% |
| MaskablePPO + 안전 실드 70% | 88.2 ± 2.8 | **90%** |
| MaskablePPO | 85.3 ± 3.0 | 77% |
| 개선 규칙 (비교 기준) | 81.4 | 90% |
| PPO | 41.3 ± 7.3 | 53% |
| Q-learning | 25.9 ± 1.9 | 80% |
| A2C | 25.8 ± 6.4 | 43% |
| DQN | 22.6 ± 5.5 | 47% |
| Random | 10.2 | 55% |

보상 1 = 지상국에 내려보낸 육지 데이터 10 Mbit. 성공 = 배터리 방전·반작용휠 포화 없이 1궤도 완료.

![학습 곡선](figures/01_learning_curves.png)

![한 궤도 애니메이션](figures/09_animation_condition2.gif)

같은 궤도·초기 상태(평가 조건 2번)에서 개선 규칙과 최종 모델을 1분씩 진행한 애니메이션. 지도 위 궤적 색은 최종 모델이 고른 행동이고, 아래는 두 정책의 배터리·저장 공간·휠 속도와 누적 보상이다.

![한 궤도 타임라인](figures/08_timeline_condition2.png)

## 저장소 구성

```
보고서.md          결과 분석 보고서
발표자료/          발표자료 (pptx)
src/               환경·학습·평가·그림 코드
results_v2/        모든 실험의 설정·학습 기록·평가 기록·최종 모델·체크포인트
results/           초기 환경(v1, 행동 3개) 실험 결과
figures/           보고서·발표용 그림
docs/              사용설명서, 과제 안내, 전체 실험 정리
dashboard.html     학습 진행 모니터
requirements.txt   필요한 패키지
```

### src

**환경**

| 파일 | 내용 |
| --- | --- |
| `sat_env.py` | 위성 환경 정의: 행동 4개, 관측 11개, 육지 데이터 보상, 행동 마스크, 안전 실드 |
| `policies.py` | 비교 기준 정책 (단순 규칙, 개선 규칙) |
| `episode_logger.py` | 에피소드마다 보상·길이·성공 여부·실패 원인·행동 횟수를 CSV로 기록 |
| `land_mask_0p1deg.npy` / `make_land_mask.py` | 0.1° 격자 육지 지도와 그 생성 스크립트 |
| `test_env.py` | 환경 동작 확인 (Random, 규칙 기반 실행) |

**학습과 평가**

| 파일 | 내용 |
| --- | --- |
| `train.py` | DQN / A2C / PPO / MaskablePPO 학습 → 체크포인트·최종 모델 저장 → 평가 |
| `q_learning.py` | 표 기반 Q-learning (관측을 864개 상태로 이산화) |
| `evaluate_baselines.py` | Random·규칙 기반 평가 |
| `evaluate_extended.py` | 저장된 모델을 더 많은 에피소드·더 긴 궤도로 다시 평가 |
| `run_model.py` | 저장된 모델(최종 또는 체크포인트)을 불러와 실행 |
| `show_report_results.py` | **보고서 결과 표(학습 seed 3개 × 평가 조건 20개)를 저장된 기록에서 다시 계산** → 표와 그래프 (몇 초). VS Code에서 열고 ▶ |
| `compare_all_policies.py` | **모든 정책(학습된 모델 7개 + 규칙 3개)을 같은 궤도에서 비교** → 표와 그래프. VS Code에서 열고 ▶ |
| `play_one_orbit.py` | 저장된 정책(학습된 모델·규칙)을 골라 한 궤도 실행 → 결과 표와 그래프 |

**그림과 정리**

| 파일 | 내용 |
| --- | --- |
| `make_figures.py` / `figure_style.py` | `figures/`의 결과 그림 생성 |
| `make_timeline.py` | 한 궤도 동안 규칙 기반과 RL의 행동·위성 상태 비교 그림 |
| `make_animation.py` | 같은 비교를 세계 지도 위 위성 궤적과 함께 애니메이션(GIF)으로 |
| `summarize_extended_eval.py` | 추가 평가 결과 표 |

**실험 대기열** (WSL에서 `bash <파일>`)

| 파일 | 실험 |
| --- | --- |
| `run_v2_queue.sh` | 알고리즘 5개 × seed 3 비교, 다운링크 대역폭 4·2·1 Mbit/s |
| `run_safety_queue.sh` / `run_shield70.sh` | 실패 벌점 강화, 안전 실드 80%·70% |
| `run_hyperparameter_queue.sh` | learning rate, 할인율 γ |
| `run_algorithm_hyperparameter_queue.sh` | 알고리즘별 핵심 hyperparameter |
| `run_improvement_queue.sh` | 개선 실드, 최적 hyperparameter 조합, 30만 step 학습 |
| `run_extended_eval.sh` | 100 에피소드 재평가, 3궤도 일반화 평가 |

`archive/`에는 초기 버전(v1 환경)의 스크립트가 있다.

### results_v2

실행 이름 규칙: `<알고리즘>_baud<전송 속도>_seed<N>[_<변형>]`

| 파일 | 내용 |
| --- | --- |
| `<실행 이름>/config.json` | 실행 설정 |
| `<실행 이름>/train_episodes.csv` | 학습 중 에피소드 기록 |
| `<실행 이름>/eval_episodes.csv` | 최종 모델 평가 기록 (같은 평가 조건 20개) |
| `<실행 이름>/model.zip` | 최종 모델 (Q-learning은 `q_table.npy`) |
| `<실행 이름>/checkpoints/` | 2만 step마다 저장한 중간 모델 |
| `extended_eval/` | 100 에피소드·3궤도 추가 평가 기록 |

최종 모델: `results_v2/maskable_ppo_baud4e6_seed1_lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k/model.zip`

## 사용 방법

아래는 요약이다. 설치부터 학습·평가·실험 재현, 결과 파일 읽는 법, 자주 생기는 문제까지 단계별 설명은 **[사용설명서](docs/사용설명서.md)** 를 참고한다.

### 1. 저장소 받기

```bash
git clone https://github.com/choikihyuk-hub/satellite-downlink-rl.git
cd satellite-downlink-rl
```

### 2. 설치

BSK-RL은 Linux / macOS를 권장한다 (Windows는 WSL2 사용).

```bash
python3 -m venv ~/venvs/bsk
source ~/venvs/bsk/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu   # GPU가 없을 때
pip install -r requirements.txt
```

Basilisk는 처음 실행할 때 궤도 계산용 데이터(`de430.bsp`, 약 114MB)를 내려받는다. 기본 서버가 느리면 아래 미러에서 받아 `~/.cache/bsk_support_data/supportData/EphemerisData/de430.bsp`에 두면 된다.
`https://hanspeterschaub.info/bskFiles/backup/supportData/EphemerisData/de430.bsp`

### 3. 실행

모든 명령은 `src/`에서 실행한다.

```bash
cd src

# 환경 확인
python test_env.py 2

# 학습 없이 저장된 정책 실행 → 표와 그래프 (figures/play/)
python show_report_results.py                  # 보고서 결과 표·그래프 (저장된 평가 기록, 몇 초)
python compare_all_policies.py                 # 모든 정책을 같은 궤도 하나에서 실제로 실행해 비교
python play_one_orbit.py --policy ppo --seed 10005

# 학습된 최종 모델 실행 (1분마다 고른 행동 출력)
python run_model.py ../results_v2/maskable_ppo_baud4e6_seed1_lr1e-03_gamma0.95_ent0.01_clip0.1_shield70dc_300k/model.zip --verbose

# 새로 학습 (결과: results_v2/<실행 이름>/)
python train.py --algo maskable_ppo --seed 0
python train.py --algo maskable_ppo --seed 0 --shield --shield-wheel-threshold 0.7
python train.py --algo ppo --seed 0 --ent-coef 0.01
python q_learning.py --seed 0

# 비교 기준 평가, 그림 그리기
python evaluate_baselines.py --baud-rate 4e6
python make_figures.py
python make_timeline.py --model <model.zip 경로> --condition 2
python make_animation.py --condition 2      # figures/09_animation_condition2.gif
```

`train.py`의 주요 옵션

| 옵션 | 내용 |
| --- | --- |
| `--algo` | `ppo`, `dqn`, `a2c`, `maskable_ppo` |
| `--timesteps` / `--seed` / `--baud-rate` | 학습 step 수 (기본 10만) / seed / 다운링크 전송 속도 (기본 4e6) |
| `--learning-rate` / `--gamma` | 학습률 / 할인율 |
| `--target-update-interval` / `--n-steps` / `--ent-coef` / `--clip-range` | 알고리즘별 hyperparameter |
| `--failure-penalty` | 학습 중 실패 벌점 (평가는 항상 −10) |
| `--shield` / `--shield-wheel-threshold` / `--shield-allow-charge` | 안전 실드 (MaskablePPO) |

학습 진행은 `dashboard.html`로 볼 수 있다 (저장소 폴더에서 `python3 -m http.server 8765` 실행 후 `http://localhost:8765/dashboard.html`).

## 실행 환경

```
Python 3.10 (WSL2 Ubuntu 22.04)
bsk 2.12.2 (Basilisk)
bsk-rl 1.3.11
gymnasium 1.4.0
stable-baselines3 2.9.2
sb3-contrib 2.9.2
torch 2.14.1 (CPU), numpy, scipy, pandas, matplotlib
```

## 참고문헌

- Richard S. Sutton and Andrew G. Barto, *Reinforcement Learning: An Introduction*, Second Edition
- M. Stephenson, H. Schaub, *BSK-RL: Modular, High-Fidelity Reinforcement Learning Environments for Spacecraft Tasking*, IAC 2024 — https://github.com/AVSLab/bsk_rl
- A. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning Implementations*, JMLR 2021
- V. Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv 2017
