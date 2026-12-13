# DiT Base RVL-CDIP: 문서의 시각적 구성을 배우는 Transformer

조사일: 2026-12-13 (Asia/Seoul)

## 모델 식별과 선정

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 모델 ID / 조직 | `microsoft/dit-base-finetuned-rvlcdip` / Microsoft | [카드](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md) |
| 고정 revision | `87fb1d94bf7aad1469a1aabe19a4666da28c4947` | [API](https://huggingface.co/api/models/microsoft/dit-base-finetuned-rvlcdip) |
| 기반·용도 | IIT-CDIP에서 사전학습한 DiT Base를 RVL-CDIP 16종 문서 분류에 fine-tuning | [카드](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md) |
| 발표일 | 논문 2022-03-04 최초 공개, 공식 코드·가중치 2022년 3월 공개; HF 저장소 생성 2022-03-07 UTC | [논문](https://arxiv.org/abs/2203.02378), [공식 기록](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/README.md), [API](https://huggingface.co/api/models/microsoft/dit-base-finetuned-rvlcdip) |
| 라이선스 | MIT (HF 카드 기준) | [카드](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md) |
| 공개 인기 지표 | 조사 시 다운로드 63,945회(최근 한 달), 좋아요 43개(누적) | [API](https://huggingface.co/api/models/microsoft/dit-base-finetuned-rvlcdip) |

다운로드·좋아요로 공개 관심을 확인했으며 trending 순위는 확인 불가다. 이 지표는 정확도 증거가 아니다. 기존 models·issues 전체 72개 기록을 읽어 동일 모델·revision 및 미러·양자화 변형의 분석이 없음을 확인했다. 기존 BEiT와 구조적 친연성은 있으나 문서 이미지 사전학습·문서 분류를 수행한 별도 모델이다. 전날 텍스트 인코더에 이어 문서 비전으로 분야를 바꿨다.

## 구성과 동작

구조의 직접 근거는 [config.json](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/config.json), 전처리는 [preprocessor_config.json](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/preprocessor_config.json)이다. HF 카드는 원 저자 대신 Hugging Face 팀이 작성했음을 명시한다.

| 항목 | 값·해석 |
|---|---|
| 유형 | `BeitForImageClassification`, dense 비전 인코더와 16클래스 분류 헤드 |
| 파라미터 | 공식 DiT Base 소개 약 86M; 이 HF 헤드 포함 정확한 총수 확인 불가. MoE 활성 전문가 개념 없음 |
| 블록 / hidden / FFN | 12 / 768 / 3,072 |
| attention heads / KV | 12 / 별도 KV head 수 구성값 없음 |
| head dimension | 계산값 768÷12=64; 균등 head 분할 가정 |
| 입력 / 패치 | 224×224 RGB / 16×16 |
| 패치 수 | 계산값 (224÷16)²=196개; 분류 토큰 제외 |
| 위치 정보 | 절대 위치 embedding 사용, 상대 위치 bias·공유 상대 위치 bias 사용 안 함 |
| 집계 | `use_mean_pooling=True` |
| 활성화·dropout | GELU, hidden·attention dropout 0, drop_path_rate 0.1 |
| 출력 | letter·form·email·invoice·memo 등을 포함한 16종 |
| 정밀도 표기 | `torch_dtype=float32`; 실제 학습 정밀도 증거가 아님 |

출처: [HF config](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/config.json), [공식 Base 크기 설명](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/README.md). config의 auxiliary head·pool_scales·out_indices 같은 공통 BEiT 설정을 보고 이 분류 모델이 실제 segmentation decoder를 실행한다고 추정하지 않았다.

페이지를 작은 이미지 조각으로 나누고 조각 사이 관계를 계산한다. 사전학습에서는 일부 패치를 가려 놓고 dVAE가 만든 시각 토큰을 맞히도록 배운다. 이 과정은 글자 문자열을 출력하는 OCR 학습과 다르다. 문서에 자주 나타나는 제목·표·여백·행 배치 등의 시각 패턴을 표현에 담고, fine-tuning 후에는 페이지 전체를 16개 범주 중 하나로 분류한다. dVAE는 사전학습 표적을 만드는 도구이지 이 배포 모델이 문서를 생성하는 VAE decoder라는 뜻은 아니다. [모델 설명](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md), [논문](https://arxiv.org/abs/2203.02378)

전처리 설정은 resize 224, center crop 비활성, 채널별 mean·std 모두 0.5다. 원본이 회색조 문서라도 입력 채널은 3이며 카드 예제는 RGB 변환을 한다. 224로 축소하면서 작은 글씨 정보가 사라질 수 있다는 점은 입력 해상도에서 도출한 실용적 한계다. [전처리](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/preprocessor_config.json), [사용 예제](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md)

## 학습 단계와 공개 범위

| 단계·항목 | 확인 내용 | 근거 |
|---|---|---|
| 사전학습 | IIT-CDIP 4,200만 문서 이미지에 대한 masked visual token 예측 | [카드](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md) |
| 사전학습 epoch·step | 공식 제공 파일명에 500k가 있지만 실행 로그를 확인하지 못해 확정 step으로 기록하지 않음; epoch 확인 불가 | [공식 가중치 목록](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/README.md) |
| 사전학습 나머지 조건 | 실제 batch·누적·LR·scheduler·optimizer·precision·하드웨어 확인 불가 | [공개 자료 범위](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/README.md) |
| 지도 fine-tuning 데이터 | RVL-CDIP 40만 회색조 문서 이미지, 16클래스, 클래스당 25,000개; 전체 규모이며 모두 학습 split이라는 뜻은 아님 | [카드](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md) |
| fine-tuning 공개 명령 | 180 epoch, warmup 20 epoch, batch 64, update_freq 2, 프로세스 8개 | [분류 학습 안내](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/classification/README.md) |
| LR·정규화 | LR 0.0005, layer decay 0.75, weight decay 0.05, clip grad 1.0 | [분류 학습 안내](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/classification/README.md) |
| optimizer·scheduler | 명령이 opt를 생략하며 해당 코드 기본은 AdamW; LR cosine scheduler 구현 | [실행 코드](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/classification/run_class_finetuning.py) |
| 실제 실행 확인 한계 | 위 명령은 공개 레시피. 이 HF revision의 실제 완료 epoch·optimizer step·누적·precision·GPU 기종 확인 불가 | [카드](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md), [레시피](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/classification/README.md) |
| SFT·DPO·RL·LoRA | 해당 후속 단계 설명 미공개 | [카드](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md) |

공개 명령의 batch를 각 프로세스의 batch, update_freq를 gradient accumulation으로 해석하고 8개 프로세스가 정상 동작한다고 가정하면 유효 batch 계산값은 64×2×8=1,024다. 실제 실행 로그의 값은 아니다. 명령의 layer scale 0.00001·drop path 0.2는 HF config의 0.1·0.1과 다르므로 레시피와 배포 구성을 동일시하지 않는다. epoch·블록 수·입력 패치 수를 서로 대신 사용하거나 구조 값으로 학습량을 추정하지 않았다. [학습 명령](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/classification/README.md), [config](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/config.json)

## 평가와 적용 범위

공식 저장소는 RVL-CDIP 분류의 validation 결과로 224×224 DiT Base **accuracy 92.11%**, Large **92.69%**를 제시한다. 논문 초록의 92.69를 Base 결과로 옮기면 안 된다. 이 수치는 공식 제공 가중치 평가이며, 이번 조사에서 HF 변환 revision을 재평가하거나 원 가중치와 수치적으로 대조하지 않았다. 모든 seed·분산 조건도 확인 불가이므로 작은 차이의 통계적 유의성을 주장하지 않는다. [공식 분류 평가표](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/README.md), [평가 실행 안내](https://github.com/microsoft/unilm/blob/31c5b904ca1bf2afb4c234a6675c683a4e5fc7cd/dit/classification/README.md)

스캔 페이지를 서신·양식·청구서 등의 유형으로 자동 분류하는 시작점으로 적합하다. 표 위치 검출, 문서의 글자 읽기, 한국어 문서 내용 질의응답은 이 분류 체크포인트의 출력이 아니다. 실제 한국어 양식·컬러 문서·저해상도 스캔의 품질은 별도 검증이 필요하다. 속도·VRAM은 실측하지 않았다. [16종 출력과 사용법](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md)

[기존 BEiT](2026-12-08-beit-base-pt22k-ft22k.md)와는 인코더 계열을 공유하지만 문서 도메인의 사전학습과 RVL-CDIP 목적이 다르다. [LayoutLMv3](../11/2026-11-25-layoutlmv3-base.md)와 비교할 때 이 체크포인트는 OCR 토큰·좌표를 별도로 입력받는 멀티모달 구성 대신 페이지 픽셀을 사용한다. 동일 조건 평가 없이 두 방식의 우열을 단정하지 않는다. [DiT 카드](https://huggingface.co/microsoft/dit-base-finetuned-rvlcdip/blob/87fb1d94bf7aad1469a1aabe19a4666da28c4947/README.md)
