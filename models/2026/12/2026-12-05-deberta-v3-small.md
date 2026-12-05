# DeBERTa-v3-small: 6층 encoder의 disentangled attention과 교체 토큰 탐지

조사일: 2026-12-05 (한국 시간). 공개 구성·학습 자료 분석이며 가중치 다운로드·추론·학습은 수행하지 않았다.

## 선정과 식별

Hub API의 최근 한 달 다운로드 **386,872회**, 누적 좋아요 **80개**를 확인했다. 관심 지표이며 성능·사용자 수의 증거는 아니다. Meta 이미지 분류에서 Microsoft 언어 이해로 분야·조직을 바꿨다. 기존 models·issues 64개 기록 전체를 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. [API](https://huggingface.co/api/models/microsoft/deberta-v3-small)

| 항목 | 내용 |
|---|---|
| ID / 개발 | `microsoft/deberta-v3-small` / Microsoft |
| revision | `a36c739020e01763fe789b4b85e2df55d6180012` |
| 기반·단계 | DeBERTa V3 영어 사전학습 encoder |
| 발표 / 조사 | 관련 논문 v1 2021-11-18 / 조사 2026-12-05. HF 최초 공개일 확인 불가 |
| 라이선스 | MIT |

[고정 카드](https://huggingface.co/microsoft/deberta-v3-small/blob/a36c739020e01763fe789b4b85e2df55d6180012/README.md), [논문](https://arxiv.org/abs/2111.09543). `model_type=deberta-v2`는 구현 계열 이름이며 V3 학습을 하지 않았다는 뜻이 아니다.

## 구조

| 항목 | 확인값 |
|---|---|
| 유형·깊이 | Dense 양방향 encoder, 6층 |
| hidden / FFN | 768 / 3,072, GELU |
| attention / KV heads | 표준 MHA 12개, KV도 12개 |
| head dimension | `768÷12=64`: 계산값 |
| vocab | 128,100 |
| 파라미터 | 카드 backbone 약 44M + embedding 약 98M. 전체가 44M이라는 뜻 아님 |
| embedding 계산 | `128100×768=98380800`개: 어휘 행렬만의 계산값 |
| 위치·attention | relative_attention true, p2c·c2p, buckets 256, share_att_key true |
| 입력 위치 | position_biased_input false, max_position_embeddings 512 |
| dropout / LayerNorm | hidden·attention 0.1 / epsilon 1e-7 |
| token types·MoE | type_vocab_size 0 / 전문가 없음 |

[config](https://huggingface.co/microsoft/deberta-v3-small/blob/a36c739020e01763fe789b4b85e2df55d6180012/config.json), [카드](https://huggingface.co/microsoft/deberta-v3-small/blob/a36c739020e01763fe789b4b85e2df55d6180012/README.md), [공식 라이브러리 구현](https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/models/deberta_v2/modeling_deberta_v2.py). 총·trainable 계수는 직접 로딩으로 집계하지 않았다. max_relative_positions -1은 구현에서 기본 한도를 선택하는 값이지 음수 길이 문맥이 아니다.

내용과 상대 위치의 상호작용을 분리해 attention에 반영한다. 입력에 absolute 위치 벡터를 더하지 않는 설정도 상대 위치 정보를 쓰지 않는다는 뜻이 아니다. p2c·c2p와 공유 attention key는 GQA의 KV head 공유와 다르다. [config](https://huggingface.co/microsoft/deberta-v3-small/blob/a36c739020e01763fe789b4b85e2df55d6180012/config.json), [라이브러리 코드](https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/models/deberta_v2/modeling_deberta_v2.py)

## 학습: 원 사전학습과 MNLI 예제 구분

| 항목 | 사전학습 / 후속 학습 공개 범위 |
|---|---|
| 데이터 | 카드: DeBERTa V2와 같은 160GB 데이터 |
| 목적 | ELECTRA 방식 replaced token detection, gradient-disentangled embedding sharing |
| 사전학습 epoch·step | 개별 small 원 실행값 확인 불가 |
| 사전학습 batch·누적·LR·optimizer | 개별 small 원 실행 상세 확인 불가 |
| 사전학습 precision·장비 | 확인 불가 |
| MNLI 공개 예제 epoch | 3 |
| 예제 batch | 장치별 8 × GPU 8 = 64: 누적이 없다는 가정의 계산값 |
| 예제 LR·warm-up·입력 | 4.5e-5 / 1,500 step / 256 tokens |
| 예제 optimizer·scheduler·precision | 고정 카드 명령에 구체값 미공개. 실행 라이브러리 버전 기본값을 원 기록으로 단정하지 않음 |
| DPO·RL·LoRA | 해당 단계 적용 미공개 |

[카드 학습·MNLI 명령](https://huggingface.co/microsoft/deberta-v3-small/blob/a36c739020e01763fe789b4b85e2df55d6180012/README.md), [방법론 논문](https://arxiv.org/abs/2111.09543). 3 epoch는 사용자가 실행할 수 있는 MNLI 미세조정 예제이며 배포 사전학습본의 epoch가 아니다.

generator가 일부 토큰을 교체하고 discriminator가 원래 토큰인지 탐지하는 목적을 사용한다. 논문은 두 모델의 embedding 학습 신호가 충돌하는 문제를 줄이는 공유 방법을 제안한다. 학습용 generator가 배포 encoder와 함께 항상 실행되는 생성 chatbot이라고 해석하지 않는다. 160GB에서 토큰 수나 epoch를 임의 환산하지 않았다. [논문](https://arxiv.org/abs/2111.09543)

## 평가·활용 한계

카드가 제시한 후속 학습 **dev** 결과는 SQuAD 2.0 F1/EM **82.8/80.4**, MNLI matched/mismatched accuracy **88.3/87.7**이다. test 점수나 기본 encoder의 무학습 성능이 아니다. F1·정확 일치·문장 관계 accuracy는 다른 지표라 직접 평균으로 서비스 품질을 단정하지 않는다. [카드 평가 표](https://huggingface.co/microsoft/deberta-v3-small/blob/a36c739020e01763fe789b4b85e2df55d6180012/README.md)

카드의 small+SiFT 행에는 backbone 22M 표기도 있어 일반 small의 44M 설명과 혼동할 여지가 있다. 해당 행의 모델 크기·실행 조건을 추가 확인하지 못했으므로 오늘 모델의 파라미터·성능으로 합치지 않았다. 원 표 보고값을 재현하지 않았으며 최신 benchmark 순위도 주장하지 않는다.

기존 [DistilRoBERTa](2026-12-03-distilroberta-base.md)도 6층·hidden 768이지만 교사 증류·어휘·attention·사전학습 목적이 다르다. 층수만 같다고 동급 속도·품질을 보장할 수 없다. 분석상 영어 분류·정보 추출·질의응답의 후속 학습 출발점에 적합하다. 문장 임베딩 검색이나 한국어·전문 도메인 품질은 별도 검증이 필요하다. 속도·VRAM·사용자 데이터 정확도는 실측하지 않았다.
