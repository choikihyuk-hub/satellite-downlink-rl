"""제출용 zip을 만든다.

- light (이메일용): 코드, 보고서, 그림, 모든 실행의 설정·기록 CSV·최종 모델. 중간 체크포인트는 제외
- full: light + 모든 중간 체크포인트

수업 저장소(R_cnu_rl), 개인 파일(공부노트, 일정표), __pycache__는 넣지 않는다.

실행: python make_submission_zip.py [light|full]
"""

import os
import sys
import zipfile

PROJECT_DIRECTORY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
INCLUDED_TOP_LEVEL = ["README.md", "보고서.md", "requirements.txt", ".gitignore", "dashboard.html",
                      "src", "figures", "docs", "results", "results_v2"]
EXCLUDED_DIRECTORY_NAMES = {"__pycache__"}


def should_include(relative_path: str, include_checkpoints: bool) -> bool:
    parts = relative_path.replace("\\", "/").split("/")
    if any(part in EXCLUDED_DIRECTORY_NAMES for part in parts):
        return False
    if not include_checkpoints and "checkpoints" in parts:
        return False
    return True


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "light"
    include_checkpoints = mode == "full"
    zip_path = os.path.join(os.path.dirname(PROJECT_DIRECTORY), f"RL_TermProject_202650313_{mode}.zip")
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for top_level in INCLUDED_TOP_LEVEL:
            source_path = os.path.join(PROJECT_DIRECTORY, top_level)
            if os.path.isfile(source_path):
                archive.write(source_path, os.path.join("RL_TermProject", top_level))
                file_count += 1
                continue
            for directory, _, file_names in os.walk(source_path):
                for file_name in file_names:
                    file_path = os.path.join(directory, file_name)
                    relative_path = os.path.relpath(file_path, PROJECT_DIRECTORY)
                    if should_include(relative_path, include_checkpoints):
                        archive.write(file_path, os.path.join("RL_TermProject", relative_path))
                        file_count += 1
    print(f"{zip_path}: {file_count} files, {os.path.getsize(zip_path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
