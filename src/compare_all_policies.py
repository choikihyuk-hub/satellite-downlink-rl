"""모든 정책(학습된 모델 7개 + 규칙 기반 3개)을 같은 궤도에서 한 번씩 실행해 비교한다. (학습 없음, 1~2분)

VS Code: 이 파일을 열고 오른쪽 위 ▶ 버튼
터미널:  python compare_all_policies.py

결과
    아래 터미널: 정책별 보상·성공 여부·행동 횟수 표
    그래프: figures/play/all_seed<N>.png (VS Code에서 실행하면 편집기 탭에 자동으로 열림)

다른 궤도에서 비교하려면 아래 ENVIRONMENT_SEED 숫자만 바꿔서 다시 ▶
"""

from play_one_orbit import compare_all_policies

# 궤도·날짜·초기 상태를 정하는 seed
#   10000~10019 = 보고서의 평가 조건 0~19번 (10002 = 2번, 발표 애니메이션과 같은 궤도)
#   그 밖의 숫자 = 학습·평가 때 본 적 없는 새 궤도
ENVIRONMENT_SEED = 10_002

if __name__ == "__main__":
    compare_all_policies(ENVIRONMENT_SEED)
