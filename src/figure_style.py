"""보고서·발표 그림의 공통 스타일 (색, 글꼴, 저장)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FIGURE_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")

# 한글 글꼴: WSL에서는 Windows의 맑은 고딕을 쓴다
for font_path in ["/mnt/c/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgun.ttf"]:
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e3"

# 알고리즘 색은 대시보드와 같게 고정 (색 = 알고리즘, 순위와 무관)
ALGORITHM_STYLES = {
    "q_learning": {"label": "Q-learning", "color": "#ee7fac"},
    "dqn": {"label": "DQN", "color": "#f47230"},
    "a2c": {"label": "A2C", "color": "#00b894"},
    "ppo": {"label": "PPO", "color": "#257de0"},
    "maskable_ppo": {"label": "MaskablePPO", "color": "#d99500"},
}
BASELINE_STYLES = {
    "improved_rule": {"label": "개선 규칙", "color": "#191919"},
    "simple_rule": {"label": "단순 규칙", "color": "#8c8c8c"},
    "random": {"label": "Random", "color": "#bdbdbd"},
}

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT_PRIMARY,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 2.0,
})


def save_figure(figure, file_name: str) -> str:
    os.makedirs(FIGURE_DIRECTORY, exist_ok=True)
    output_path = os.path.abspath(os.path.join(FIGURE_DIRECTORY, file_name))
    figure.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("saved", output_path)
    return output_path
