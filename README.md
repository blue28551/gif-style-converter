# Usagi GIF Style Converter

애니메이션 GIF 및 정적 캐릭터 이미지를 프레임 단위로 처리하여 **픽셀 아트 스타일(`convert.py`)** 또는 **무테 스타일(`convert_lineless.py`)**로 변환하는 Python 배치 변환기입니다.

GIF 특유의 디더링·테두리 노이즈와 프레임 뭉개짐을 억제하면서, 우사기 캐릭터 고유 연노랑색(`#FDEFCA`, `RGB(253, 239, 202)`)과 원본 애니메이션 타이밍·투명 배경을 일관되게 보존합니다.

---

## 변환 결과 미리보기

### 애니메이션 프레임 비교

![Animated Comparison](assets/demo_animated.gif)

### 스타일 비교 (원본 / 픽셀 아트 / 무테)

![Style Comparison Grid](assets/comparison_preview.png)

---

## 주요 기능

### 1. 픽셀 아트 변환 (`convert.py`)
- **에지 보존 스무딩 & 클린 추출**: 프레임별 바이래터럴(Bilateral) 필터와 트렌치 기반 외곽선 검출로 GIF 디더링 노이즈를 제거합니다.
- **선명한 도트 스타일 재구성**: 1px 단위의 또렷한 외곽선과 통합 팔레트 양자화를 적용한 뒤 최근접 이웃(Nearest-neighbor) 업스케일로 선명한 픽셀 아트를 출력합니다.

### 2. 무테 스타일 변환 (`convert_lineless.py`)
- **최외곽 외부선만 선택적 제거**: 캐릭터·소품과 외부 배경이 맞닿는 완전한 외부 윤곽선만 분리·제거하여 인접 표면색과 자연스러운 순수면으로 합칩니다.
- **내부 경계선 보존 및 경계색 참조 채색**:
  - **이목구비**(눈·눈썹·입·볼터치 빗금·안경 등)는 선명한 다크 톤(`#181412`)과 순백색 눈 하이라이트(`#FFFFFF`)로 유지합니다.
  - **신체·부위·소품 내부 경계선**(팔, 손, 귀 안쪽, 옷·소품 경계 등)은 인접한 경계면 색상을 참조한 톤(연노랑 피부 기준 따뜻한 시나몬 브라운)으로 채색합니다.

### 3. 공통 품질 보장
- **고유 색상 보존**: 기준 연노랑색(`#FDEFCA`)을 전 프레임 팔레트에 고정 반영합니다.
- **무디더링(Zero-Dither) GIF 저장**: 애니메이션 전체에서 통합 팔레트를 생성해 프레임 간 색상 깜빡임과 경계 도트 노이즈를 방지합니다.
- **멀티프로세싱 배치 처리**: `ProcessPoolExecutor`로 다수의 GIF·이미지를 병렬 변환합니다.

---

## 프로젝트 구조

```text
.
├── convert.py                  # 픽셀 아트 스타일 변환 스크립트
├── convert_lineless.py         # 무테(Lineless) 스타일 변환 스크립트
├── requirements.txt            # Python 의존성 목록
├── .gitignore                  # 원본/대용량 출력 폴더 및 캐시 제외 설정
├── README.md                   # 프로젝트 문서
└── assets/
    ├── demo_animated.gif       # README용 애니메이션 비교 샘플
    └── comparison_preview.png  # README용 4종 스타일 비교 그리드
```

> 원본 입력 폴더(`orig/`, `az/`)와 대량 변환 결과 폴더(`output_images/`, `output_lineless/`)는 저장소 용량 관리 및 저작권 보호를 위해 `.gitignore`에 포함되어 있습니다.

---

## 설치 방법

Python 3.10 이상 환경을 권장합니다.

```bash
pip install -r requirements.txt
```

---

## 사용 방법

변환할 이미지 또는 GIF 파일들을 `./orig` 폴더에 넣은 뒤 실행하거나, `-i`/`-o` 옵션으로 원하는 경로를 지정할 수 있습니다.

### 픽셀 아트 스타일 변환 (`convert.py`)

```bash
# 기본 경로 실행 (./orig -> ./output_images)
python convert.py

# 입력/출력 폴더 및 워커 수 지정
python convert.py --input ./orig --output ./output_images --workers 4

# 단일 파일 변환
python convert.py --input ./orig/smart.gif --output ./result_pixel.gif
```

### 무테 스타일 변환 (`convert_lineless.py`)

```bash
# 기본 경로 실행 (./orig -> ./output_lineless)
python convert_lineless.py

# 입력/출력 폴더 및 워커 수 지정
python convert_lineless.py --input ./orig --output ./output_lineless --workers 4

# 단일 파일 변환
python convert_lineless.py --input ./orig/smart.gif --output ./result_lineless.gif
```

### CLI 옵션

| 옵션 | 설명 | 기본값 |
| --- | --- | --- |
| `-i`, `--input` | 입력 폴더 또는 단일 이미지 파일 경로 | `./orig` |
| `-o`, `--output` | 출력 폴더 또는 단일 출력 파일 경로 | `./output_images` (`convert.py`)<br>`./output_lineless` (`convert_lineless.py`) |
| `-w`, `--workers` | 일괄 변환 시 사용할 워커 프로세스 수 | CPU 코어 수 |

지원 확장자: `.gif`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`

---

## 참고 사항

- 본 저장소는 변환 스크립트와 소량의 비교 미리보기 샘플만 포함합니다.
- 원본 캐릭터 이미지의 저작권은 원저작자에게 있으며, 변환에 사용할 이미지는 로컬 환경에 직접 준비해 사용해 주세요.
