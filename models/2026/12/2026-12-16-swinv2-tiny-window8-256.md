# SwinV2 Tiny: 창 안에서 비교하고 단계마다 해상도를 줄이는 이미지 인코더

조사일: 2026-12-16 (Asia/Seoul)

## 식별과 선정 근거

| 항목 | 확인 내용 | 출처 |
|---|---|---|
| 모델 ID / 조직 | `microsoft/swinv2-tiny-patch4-window8-256` / Microsoft | [카드](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/README.md) |
| 고정 revision | `40213dad8563a5a916d434a1291443c0fa6358f0` | [API](https://huggingface.co/api/models/microsoft/swinv2-tiny-patch4-window8-256) |
| 기반·용도 | ImageNet-1K, 256×256 학습 SwinV2 Tiny 이미지 분류; 별도 초기 체크포인트 이력 확인 불가 | [카드](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/README.md) |
| 발표일 | 구조 논문 최초 공개 2021-11-18; 해당 HF 가중치 최초 공개일 확인 불가 | [논문](https://arxiv.org/abs/2111.09883) |
| 라이선스 | Apache-2.0 (HF 카드) | [카드](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/README.md) |
| 공개 관심 지표 | 다운로드 6,881회(최근 한 달), 좋아요 12개(누적), 조사일 확인 | [API](https://huggingface.co/api/models/microsoft/swinv2-tiny-patch4-window8-256) |

현재 다운로드·좋아요로 공개 사용을 확인했다. trending 순위는 확인 불가이며 인기 수치는 성능 증거가 아니다. 기존 models·issues 75개 기록을 모두 읽었다. 동일 모델·revision과 실질적인 미러·양자화 분석은 없었다. [기존 Swin v1 Tiny 분석](../10/2026-10-30-swin-tiny-patch4-window7-224.md)과는 cosine attention·residual-post-norm·연속 위치 bias 등 실질적 구조 변경이 있어 비교 대상으로 명시한다. 최근 검색 모델 두 편에 이어 비전 분야로 전환했다.

## 단계별 구조

값의 직접 근거는 [고정 config](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/config.json)다. 전체는 4개 stage이며 stage 내부 블록의 합은 12개다.

| stage | 블록 | 채널 차원 | heads | 특징 맵 크기(계산) |
|---|---:|---:|---:|---|
| 1 | 2 | 96 | 3 | 64×64 |
| 2 | 2 | 192 | 6 | 32×32 |
| 3 | 6 | 384 | 12 | 16×16 |
| 4 | 2 | 768 | 24 | 8×8 |

계산은 입력 256×256을 패치 4×4로 나누고 stage 전환마다 가로·세로를 2로 나누며 채널을 2배로 늘리는 patch merging을 가정한다. head dimension은 각 stage에서 96÷3=192÷6=384÷12=768÷24=32다. `hidden_size=768`을 모든 stage의 폭으로 읽으면 안 된다. [config](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/config.json), [공식 구현](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/models/swin_transformer_v2.py)

| 항목 | 값·해석 |
|---|---|
| 모델 유형 | `Swinv2ForImageClassification`, 1,000클래스 이미지 분류 |
| 총·활성 파라미터 | 공식 모델 표 약 28M; 정확한 HF 텐서 총수 확인 불가. Dense 모델로 MoE 전문가 개념 없음 |
| window / attention | 8×8 패치 토큰 단위 국소 창, 이동 창과 결합한 scaled cosine attention |
| 위치 정보 | log-spaced continuous relative position bias; absolute embedding 비활성 |
| MLP / 활성화 | mlp_ratio 4, GELU |
| QKV / KV heads | QKV bias 사용, 별도 GQA·KV head 수 구성값 없음 |
| dropout | hidden·attention 0, HF drop_path_rate 0.1 |
| 입력 | RGB, 256×256, encoder stride 32 |
| precision 표기 | config float32; 실제 학습 precision의 증거가 아님 |

출처: [config](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/config.json), [공식 구현](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/models/swin_transformer_v2.py), [모델 표](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/MODELHUB.md).

처음에는 작은 패치끼리 비교하고, 깊어지면 이웃 패치를 합쳐 더 넓은 범위를 요약한다. 고정 창만 사용하면 창 경계 밖의 정보가 단절되므로 다음 블록에서 창을 이동해 이웃 영역이 연결되도록 한다. v2는 query·key의 방향 유사도를 사용하는 cosine attention과 학습 가능한 크기 조절로 어텐션 값을 다루고, 잔차 경로의 정규화 위치도 바꾼다. 연속 위치 bias는 좌표 차이를 함수로 표현해 window 크기 변화에 대응한다. [공식 구현](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/models/swin_transformer_v2.py), [논문](https://arxiv.org/abs/2111.09883)

이는 텍스트 context length나 토큰 생성 모델이 아니다. 8은 window 한 변의 패치 수이며 8개 이미지 또는 학습 epoch를 의미하지 않는다. 최종 stage가 8×8이라 모든 stage에서 이동 창이 동일하게 작동한다고 가정하지 않는다. [구현](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/models/swin_transformer_v2.py)

## 학습과 공개 설정의 범위

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 학습 데이터·목적 | ImageNet-1K 이미지 분류; 실제 소비 이미지·총 반복 수 확인 불가 | [카드](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/README.md) |
| 공개 기본 epoch·step | config.py 기본 300 epoch, warmup 20 epoch; 실제 HF 모델 실행 로그·총 optimizer step 확인 불가 | [기본 설정](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/config.py) |
| batch·누적 | 기본 batch 128, accumulation 1; 분산 GPU 수·명령 override 확인 불가 | [기본 설정](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/config.py) |
| LR·scheduler | 기본 base LR 0.0005, warmup LR 0.0000005, min LR 0.000005, cosine scheduler | [기본 설정](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/config.py) |
| optimizer | 기본 AdamW, betas (0.9,0.999), eps 1e-8, weight decay 0.05 | [기본 설정](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/config.py) |
| 모델별 override | Tiny YAML은 입력 256, stage depths [2,2,6,2], window 8, drop path 0.2 | [모델 YAML](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/configs/swinv2/swinv2_tiny_patch4_window8_256.yaml) |
| precision·하드웨어 | 해당 HF 실행 precision·GPU 기종·대수 확인 불가 | [카드](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/README.md) |
| 추가 학습 단계 | SFT·DPO·RL·LoRA 설명 미공개; 별도 task fine-tuning 실행 이력 확인 불가 | [카드](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/README.md) |

기본 config는 재현 코드의 출발점이며 원 가중치의 실제 설정을 증명하지 않는다. 학습 명령에 따라 batch·누적 등이 달라지고 LR도 조정될 수 있으므로 총 batch나 학습 token 수를 역산하지 않았다. 공식 YAML의 drop path 0.2와 HF config 0.1은 서로 다른 공개 값으로 기록했다. 논문 계열에서 소개한 SimMIM을 이 Tiny ImageNet-1K 체크포인트가 반드시 수행했다고 간주하지 않는다. [YAML](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/configs/swinv2/swinv2_tiny_patch4_window8_256.yaml), [HF config](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/config.json), [카드](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/README.md)

## 공개 평가와 활용

공식 모델 표는 ImageNet-1K, 256×256, window 8×8 조건의 SwinV2-T에 **top-1 81.8%, top-5 95.9%**를 보고한다. 약 28M 파라미터·5.9G FLOPs도 같은 행의 공식 표기다. FLOPs는 연산량이며 지연시간이 아니다. 이번 조사에서는 HF 변환 가중치의 평가를 재현하지 않았고 전체 seed·평가 전처리의 동일성도 확인하지 못했다. 논문의 대형 3B 모델 성과를 Tiny의 성능으로 옮기지 않는다. [공식 모델 표](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/MODELHUB.md)

입력 processor는 resize 256, mean [0.485,0.456,0.406], std [0.229,0.224,0.225]를 지정한다. ImageNet 범주 분류나 다른 비전 작업의 backbone 실험에 사용할 수 있지만, 이 배포 분류 헤드가 검출 상자나 segmentation mask를 출력하지는 않는다. 새 도메인과 해상도는 별도 검증이 필요하다. 속도·VRAM은 실측하지 않았다. [전처리](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/preprocessor_config.json), [카드](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256/blob/40213dad8563a5a916d434a1291443c0fa6358f0/README.md)

[기존 Swin Tiny](../10/2026-10-30-swin-tiny-patch4-window7-224.md)는 224 입력·window 7을 사용하는 v1이고, 이번 모델은 256·window 8 및 v2 어텐션·정규화·위치 bias를 적용한다. 입력 해상도와 학습 조건도 달라 정확도 차이를 한 변경의 효과로 분해할 수 없다. [DiT Base](2026-12-13-dit-base-rvlcdip.md)와는 계층적 국소 창 대 문서 비전 인코더라는 차이가 있으며 목적이 달라 직접 순위를 매기지 않는다. [v2 구현](https://github.com/microsoft/Swin-Transformer/blob/f82860bfb5225915aca09c3227159ee9e1df874d/models/swin_transformer_v2.py)
