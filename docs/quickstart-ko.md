# MaskMean 재현 안내

논문 수치를 확인하려면 1절, 이미지로부터 마스크와 점수 맵을 생성하려면 2절부터 시작하세요. 전체 실험은 3절에 정리했습니다. 빈 작업 폴더에서 저장소를 내려받은 뒤 모든 명령을 저장소 최상위 폴더에서 실행합니다. 비공개 상태에서는 저장소 접근 권한이 필요합니다.

```bash
git clone https://github.com/hon121215/MaskMean.git
cd MaskMean
```

## 1. CPU에서 논문 수치 확인

Windows PowerShell과 Python 3.11을 사용하는 예시입니다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m maskmean demo
.\.venv\Scripts\python.exe -m paper.reproduce --plots
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Linux에서는 `python3.11 -m venv .venv`로 가상환경을 만들고 `source .venv/bin/activate`로 활성화합니다. 나머지 네 명령의 실행 파일을 `python`으로 바꿔 실행하면 됩니다.

`runs/paper/`에서 표 1~7과 그림 4~6을 확인하세요. `cells.csv`에는 각 수치의 출처를 기록합니다. 표의 600개 값 중 544개는 실험 결과, 52개는 시간과 메모리 측정값, 나머지 4개는 표 4에 인용한 S2M 수치입니다. 이 단계에서는 저장소에 포함된 수치 자료만 읽습니다. 새 GPU 실행 결과는 별도 경로에 저장됩니다.

## 2. GPU로 AT 10장 실험

이하 명령은 Linux 또는 WSL2의 Bash 기준입니다. Docker에서 NVIDIA GPU를 사용할 수 있어야 합니다. WSL2에서는 심볼릭 링크를 만들 수 있는 Linux 파일 시스템을 권장합니다.

### 원본과 가중치 준비

```bash
mkdir -p data vendor/weights/rba runs
```

1. [Validation_Dataset.zip](https://drive.google.com/file/d/12YJq48XkCxQHjN3CmLc-zM5dThSak4Ta/view)을 `data/Validation_Dataset.zip`에 그대로 저장합니다.
2. [SAM-H](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)를 `vendor/weights/sam_vit_h_4b8939.pth`에 저장합니다.
3. [RbA Swin-L](https://github.com/NazirNayal8/RbA/releases/download/model-weights/swin_l_1dl_rba_ood_map_coco.zip) 압축을 `vendor/weights/rba/`에 풉니다. `swin_l_1dl_rba_ood_map_coco/` 바로 아래에 `model_final.pth`와 `config.yaml`이 나란히 있어야 합니다.

### 호스트에서 컨테이너 생성

```bash
docker run -d --name maskmean-lab --gpus all --shm-size=2g \
  --mount "type=bind,src=$PWD/data,dst=/study/data" \
  --mount "type=bind,src=$PWD/vendor/weights,dst=/study/vendor/weights" \
  --mount "type=bind,src=$PWD/runs,dst=/study/runs" \
  -w /study nvidia/cuda:12.1.1-devel-ubuntu22.04 sleep infinity
git archive HEAD | docker exec -i maskmean-lab tar -xf -
docker exec -it maskmean-lab bash
```

`git archive HEAD`는 현재 커밋의 코드를 컨테이너에 복사합니다. 세 폴더는 호스트와 연결되므로 결과가 호스트에도 남습니다. 설치 환경은 컨테이너에 남고 호스트에서 생성 파일의 소유자가 root로 표시될 수 있습니다. 다시 접속할 때는 `docker exec -it maskmean-lab bash`만 실행합니다. 중지된 컨테이너는 먼저 `docker start maskmean-lab`으로 시작하세요.

### 컨테이너 안에서 실행

```bash
nvidia-smi
bash scripts/bootstrap-linux.sh first
bash scripts/setup.sh first
vendor/env/sam/bin/python -m paper.prepare_primary data/Validation_Dataset.zip --scope first
bash scripts/run.sh first at01
```

`prepare_primary`는 `RoadAnomaly21`의 이미지와 라벨 10쌍만 추출해 검사합니다. 같은 버전의 데이터를 이미 풀어 두었다면 추출 명령은 생략해도 됩니다. 실행기가 입력을 검사한 뒤 SAM-H 마스크와 RbA 점수 맵을 생성하고, 원본과 MaskMean의 AP 및 FPR₉₅를 계산합니다.

| `runs/at01/metrics.csv` | 논문 AP / FPR₉₅ (%) | RTX 3060 재실행 AP / FPR₉₅ (%) |
|---|---:|---:|
| `base` | 81.39 / 31.70 | 81.39 / 31.67 |
| `mean` | 82.22 / 15.65 | 82.22 / 15.65 |

두 번의 독립 실행에 이어 공식 검증 ZIP과 SAM-H, RbA 가중치를 새로 받은 세 번째 실행에서도 지표와 마스크 통계가 같았습니다. Base FPR₉₅는 논문보다 0.03%p 낮았습니다. `masks.csv`에서 각 이미지의 마스크 개수와 덮인 면적 차이를 볼 수 있습니다. `at01`을 다시 쓰면 중단되므로 독립 실행에는 `at02`처럼 새 이름을 쓰세요.

## 3. 전체 실험

기존 컨테이너를 계속 사용해도 됩니다. 전체 실험부터 시작하려면 2절의 자료와 컨테이너까지 준비한 뒤 아래 순서로 진행하세요. 다섯 Python 환경은 검증 당시 약 23 GiB, 체크포인트 16개는 약 14.63 GB를 차지했습니다. 원본 데이터, CUDA, 설치 캐시, 중간 결과를 저장할 공간도 필요합니다.

- 주 데이터는 같은 검증 ZIP에서 AT 10장, OT 30장, FS Static 30장, RA 60장을 사용합니다. 압축 내부에 있는 다른 데이터셋은 추출 대상에서 제외합니다.
- [공식 SOS ZIP](https://doi.org/10.5281/zenodo.7144906)을 `data/sos.zip`에 저장하세요. 20개 시퀀스마다 주석이 있는 프레임 10장씩을 선택합니다. RGB, 정답, 인스턴스 및 깊이 파일 800개를 검사합니다.
- [가중치 다운로드 표](../README.md#complete-the-weights-directory)에 따라 나머지 파일을 `vendor/weights/`에 저장하세요. UEM의 `linear-segmentor`는 `uem/linear-segmentor.ckpt`로 바꿉니다. PanOoS의 `model_final.pth`는 `pos_public_panorama.pth`로 저장합니다. RbA 모델과 혼동하지 않도록 주의하세요.
- PanOoS의 초기화 파일은 `open_clip_model.safetensors`로 받은 뒤 아래 명령으로 변환합니다. `prepare_pos`가 텐서 543개를 저장한 뒤 원 실험과 SHA-256이 같은지 검사합니다. 이미 일치하는 `open_clip_init.pt`가 있으면 재사용합니다.

컨테이너 안에서 다음 명령을 실행합니다.

```bash
bash scripts/bootstrap-linux.sh full
bash scripts/setup.sh full
vendor/env/pos/bin/python -m paper.prepare_pos
vendor/env/sam/bin/python -m paper.prepare_primary data/Validation_Dataset.zip
vendor/env/sam/bin/python -m paper.prepare_sos data/sos.zip --root data
vendor/env/sam/bin/python -m paper.preflight full
bash scripts/run.sh full study01
```

두 데이터 추출 명령은 이미 해당 파일을 준비한 경우 생략할 수 있습니다. `preflight full`에서 가중치 16개와 설정 파일 1개, 데이터셋별 10·30·30·60·200쌍이 검증되어야 합니다.

단계별로 실행하려면 위의 마지막 `full study01` 명령을 아래 여섯 줄로 대체하세요. 각 단계가 완료된 후 다음 명령을 실행합니다.

```bash
bash scripts/run.sh generate study01
bash scripts/run.sh evaluate study01
bash scripts/run.sh controls study01
bash scripts/run.sh measure study01
bash scripts/run.sh tables study01
bash scripts/run.sh audit study01
```

`runs/study01/` 아래에 생성한 파일이 남습니다. `inputs/`에는 마스크와 점수, `primary/`에는 주 평가와 AP 분해, `sos/`와 `distance/`에는 SOS 결과, `examples/`에는 그림 2~3이 있습니다. `local_tables/`의 표 7개와 `comparison.csv`는 해당 실행의 결과를 사용합니다. `audit/`에는 그림 4~6과 수치 대조 결과가 저장됩니다.

## 4. 결과를 해석할 때

- `audit/summary.json`이 새로 생성됐는지 먼저 확인하세요. 최종 검증 단계의 종료 코드 0은 허용 오차 `1e-7` 이내 일치, 1은 비교를 완료했으나 수치 차이 발생, 2는 입력 누락 등으로 비교 미완료를 뜻합니다. 앞 단계에서 중단됐다면 먼저 해당 오류를 해결하세요.
- `audit/metric_differences.csv`는 AP, FPR₉₅, 도달 재현율과 점수 종류 수를 비교합니다. `audit/run_check.csv`는 곡선의 좌표 등 세부 차이를 기록합니다. 그림 6의 세로축은 정밀도이고 FPR₉₅는 지표 파일에서 확인합니다.
- 공식 배포처에서 받은 가중치 16개는 준비 과정을 거친 뒤 논문 실험에 사용한 파일과 해시가 일치했습니다. 기존 연구의 점수 맵과 마스크로 재평가한 실험 수치 544개도 모두 일치했습니다. 새 GPU에서 주 모델 4개로 AT 전체, 추가 모델 2개로 RA 전체를 추론한 결과는 [검증 기록](archive.md#validation-scope)과 [비교 CSV](validation/fresh_metrics.csv)를 참고하세요. 330장 전부에 대한 모든 모델의 새 추론까지 마친 것은 아닙니다.

설치 단계별 문제는 [모델 환경 안내](inputs.md#setup-and-environment-selection), 중단된 작업의 재개는 [실행 안내](repeat.md), 개별 표와 그림은 [실험별 명령](experiments.md)을 참고하세요.
