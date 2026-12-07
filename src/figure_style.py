"""보고서·발표 그림의 공통 스타일 (색, 글꼴, 저장)."""

import os
import shutil
import subprocess
import unicodedata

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


def pad(text: str, width: int, align: str = "left") -> str:
    """한글은 터미널에서 2칸을 차지하므로 화면 폭 기준으로 공백을 채워 표 열을 맞춘다."""
    screen_width = sum(2 if unicodedata.east_asian_width(character) in "WF" else 1 for character in text)
    spaces = " " * max(width - screen_width, 0)
    return spaces + text if align == "right" else text + spaces


def show_figure(figure_path: str) -> None:
    """그래프 경로를 출력하고, VS Code 안에서 실행 중이면 그래프를 편집기 탭으로 바로 연다."""
    figure_path = os.path.abspath(figure_path)
    print(f"\n그래프: {figure_path}", flush=True)
    running_inside_vscode = os.environ.get("TERM_PROGRAM") == "vscode" and "VSCODE_IPC_HOOK_CLI" in os.environ
    vscode_command = shutil.which("code")
    if running_inside_vscode and vscode_command:
        subprocess.run([vscode_command, "--reuse-window", figure_path], check=False)
        print("(VS Code 편집기 탭에 그래프를 열었습니다)")
