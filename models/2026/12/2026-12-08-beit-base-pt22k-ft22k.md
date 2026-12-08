# BEiT Base pt22k-ft22k: 가린 이미지 토큰 학습과 21,841개 범주 분류

조사일: 2026-12-08 (한국 시간). 공개 자료 분석이며 가중치 다운로드·추론·학습은 수행하지 않았다.

## 선정·식별

Hub API에서 최근 한 달 다운로드 **12,727회**, 누적 좋아요 **83개**를 확인했다. 사용 실적이며 성능 증거는 아니다. Google 텍스트 판별에서 Microsoft 이미지 인식으로 분야·조직을 바꿨다. 기존 models·issues 67개 기록 전체를 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. [API](https://huggingface.co/api/models/microsoft/beit-base-patch16-224-pt22k-ft22k)

| 항목 | 내용 |
|---|---|
| ID | `microsoft/beit-base-patch16-224-pt22k-ft22k` |
| revision | `9da301148150e37e533abef672062fa49f6bda4f` |
| 개발·기반 | Microsoft BEiT 연구진, ImageNet-22k 사전학습·분류 미세조정 |
| 발표 / 조사 | 논문 v1 2021-06-15 / 조사 2026-12-08. 해당 HF 최초 공개일 확인 불가 |
| 라이선스 | Apache-2.0 |

[카드](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k-ft22k/blob/9da301148150e37e533abef672062fa49f6bda4f/README.md), [논문](https://arxiv.org/abs/2106.08254). 카드는 HF 팀 작성본이다.

## 구조

| 항목 | 확인값 |
|---|---|
| 유형·깊이 | Dense vision Transformer encoder, 12층 |
| hidden / FFN | 768 / 3,072, GELU |
| attention / KV head | 표준 MHA 12개, KV도 12개 |
| head dimension | `768÷12=64`: 계산값 |
| 입력·patch | RGB 224×224 / 16×16 |
| patch 수 | `(224÷16)²=196`, CLS 포함 197: 계산값 |
| 위치 | absolute embedding false, relative bias true, shared relative bias false |
| pooling | use_mean_pooling true, patch 특징 평균 기반 분류 |
| classifier | id2label 21,841개 |
| 시각 token vocabulary | 8,192. 분류 범주 수와 다름 |
| 정규화·규제 | epsilon 1e-12, LayerScale 초기값 0.1, drop path 0.1, hidden·attention dropout 0 |
| 총 파라미터 | 해당 revision 정확한 trainable 계수 확인 불가, 직접 집계 안 함 |
| MoE·생성 decoder | 없음 |

[config](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k-ft22k/blob/9da301148150e37e533abef672062fa49f6bda4f/config.json), [공식 라이브러리 코드](https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/models/beit/modeling_beit.py). use_mask_token false는 분류 배포 설정으로, masked image 사전학습을 하지 않았다는 뜻이 아니다.

이미지 patch를 encoder가 서로 참고하도록 처리하고 최종 patch 표현을 평균내 분류한다. 사전학습에서는 가려진 patch에 대응하는 이산 visual token을 예측한다. 이를 원본 RGB pixel 복원이나 텍스트 단어 생성과 혼용하지 않는다. visual vocabulary 8,192와 classifier 21,841개 범주도 별개다. [카드](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k-ft22k/blob/9da301148150e37e533abef672062fa49f6bda4f/README.md), [논문](https://arxiv.org/abs/2106.08254)

## 학습 공개 범위와 카드 불일치

| 항목 | 확인 범위 |
|---|---|
| 데이터 | 카드 제목·Training data: ImageNet-22k/21k, 약 1,400만 이미지·21,841개 범주 |
| 단계 | masked visual token 사전학습 → 지도 이미지 분류 |
| epoch / optimizer update | 해당 revision의 단계별 원 실행값 확인 불가 |
| batch / gradient accumulation | 원 실행값 확인 불가 |
| LR / scheduler / optimizer | 해당 22k→22k 실행 recipe 확인 불가 |
| precision·장비 | 배포 config float32. 원 학습 precision·장비 확인 불가 |
| 데이터·토큰 소비량 | 실제 반복·소비량 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 언어 모델 후속 학습 단계 미공개 |

[고정 카드](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k-ft22k/blob/9da301148150e37e533abef672062fa49f6bda4f/README.md), [config](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k-ft22k/blob/9da301148150e37e533abef672062fa49f6bda4f/config.json). 일반 BEiT 논문의 ImageNet-1k recipe를 이 변환본의 실제 실행값으로 옮기지 않았다.

카드 Model description 일부에는 1k 미세조정·1,000개 분류 문구가 있지만 제목·Training data·실제 config label 수는 **22k와 21,841개**를 가리킨다. 따라서 이 체크포인트를 ImageNet-1k 전용 head로 설명하지 않았다. 문서 불일치를 해소할 원 실행 로그는 확인 불가다. 12층·196 patch는 epoch가 아니다. [카드](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k-ft22k/blob/9da301148150e37e533abef672062fa49f6bda4f/README.md), [label mapping](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k-ft22k/blob/9da301148150e37e533abef672062fa49f6bda4f/config.json)

## 평가·비교·활용

논문 초록의 Base ImageNet-1k top-1 83.2%는 연구 평가값이다. 오늘 모델은 21,841-class head이므로 별도 후속 학습·평가 조건 없이 같은 점수를 붙이지 않았다. 카드도 특정 revision에 대응하는 split·정량 표를 직접 제공하지 않고 논문 표로 안내한다. 오늘 가중치로 재평가한 정확도·속도·VRAM은 확인 불가로 남긴다. [논문](https://arxiv.org/abs/2106.08254), [카드 평가 절](https://huggingface.co/microsoft/beit-base-patch16-224-pt22k-ft22k/blob/9da301148150e37e533abef672062fa49f6bda4f/README.md)

기존 [ViT Base](../10/2026-10-13-vit-base-patch16-224.md)와 [DeiT-small](../11/2026-11-20-deit-small-patch16-224.md)은 patch Transformer라는 공통점이 있지만 위치 처리·학습 목적·분류 head가 다르다. BEiT의 masked token 학습을 일반 지도 분류와 구분해야 한다.

분석상 시각 표현 전이 학습과 넓은 이미지 범주 분류의 기준점에 적합하다. 결과 index를 1k label 목록으로 해석하면 안 된다. 새로운 도메인·범주·입력 해상도는 별도 검증이 필요하며 segmentation이나 이미지 설명 기능이 자동으로 생기는 것도 아니다. 사용자 데이터 품질은 실측하지 않았다.
