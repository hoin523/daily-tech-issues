# DPR Question Encoder Single NQ: 질문을 검색 벡터로 바꾸는 BERT

조사일: 2026-12-15 (Asia/Seoul)

## 모델 식별과 선정

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 모델 ID / 조직 | `facebook/dpr-question_encoder-single-nq-base` / Facebook Research | [카드](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/README.md) |
| revision | `d04a52f6d2f96c60117a925e8c24c4043a75f265` | [API](https://huggingface.co/api/models/facebook/dpr-question_encoder-single-nq-base) |
| 기반·용도 | BERT Base uncased 기반, Natural Questions로 학습한 질문 인코더 | [카드](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/README.md) |
| 발표일 | DPR 논문 최초 공개 2020-04-10; 해당 HF 가중치의 최초 배포일 확인 불가 | [논문](https://arxiv.org/abs/2004.04906) |
| 라이선스 / 언어 | CC-BY-NC-4.0 / 영어. 카드 본문의 두 필드가 뒤바뀌어 있어 YAML 메타데이터를 우선 | [카드](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/README.md) |
| 관심 지표 | 조사 시 다운로드 12,750회(최근 한 달), 좋아요 36개(누적) | [API](https://huggingface.co/api/models/facebook/dpr-question_encoder-single-nq-base) |

다운로드·좋아요는 공개 사용과 관심의 근거이며 성능 증거가 아니다. trending 순위는 확인 불가다. 기존 models·issues 74개 기록 전체에서 동일 모델·revision과 실질적인 미러·양자화 분석이 없음을 확인했다. 전날 BAAI cross-encoder와 달리 이번에는 다른 조직의 질문 전용 dual-encoder 구성 요소를 분석한다. 최근 문서 비전·음성·텍스트를 순환했으며 다음 선정에서는 검색 계열의 연속을 피할 필요가 있다.

## 구조와 작동 방식

| 항목 | 값·해석 |
|---|---|
| 유형 | `DPRQuestionEncoder`, 양방향 BERT 인코더 |
| 레이어 / hidden / FFN | 12 / 768 / 3,072 |
| attention heads / KV | 12 / 별도 KV heads 구성값 없음 |
| head dimension | 계산값 768÷12=64; 균등 head 분할 가정 |
| 위치·입력 길이 | BERT 학습형 절대 위치 표현, config 최대 위치 512 |
| vocabulary / type | 30,522 / 2 |
| projection | `projection_dim=0`: 추가 차원 축소 투영 없음, 출력 벡터 768차원 |
| 활성화·dropout | GELU, hidden·attention dropout 0.1 |
| 총·활성 파라미터 | 정확한 이 체크포인트 총수 확인 불가; dense이며 MoE 라우팅 없음 |

출처: [고정 config](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/config.json), [BERT encoder 구현](https://github.com/facebookresearch/DPR/blob/a31212dc0a54dfa85d8bfa01e1669f149ac832b7/dpr/models/hf_models.py). 공개 encoder 설정의 `sequence_length=256`은 레시피 입력 길이이고 config의 최대 512와 다른 개념이다. 블록 12개로 epoch를 추정하지 않는다. [encoder 설정](https://github.com/facebookresearch/DPR/blob/a31212dc0a54dfa85d8bfa01e1669f149ac832b7/conf/encoder/hf_bert.yaml)

질문을 768차원 벡터로 만들고, 별도의 context encoder로 미리 계산한 문서 벡터와 내적을 비교한다. 학습에서는 정답 문서의 점수가 음성 문서보다 높아지도록 두 인코더를 학습한다. 같은 배치의 다른 질문에 대응하는 문서도 음성 후보로 활용할 수 있어, 단순한 질문·정답 쌍 외의 구별 신호를 얻는다. [논문](https://arxiv.org/abs/2004.04906), [공식 코드](https://github.com/facebookresearch/DPR/blob/a31212dc0a54dfa85d8bfa01e1669f149ac832b7/dpr/models/hf_models.py)

쉽게 말해 질문과 문서를 각각 같은 지도의 좌표로 옮겨 가까운 문서를 찾는 것이다. 이 저장소는 질문을 옮기는 부분만 포함한다. 문서 인코더·벡터 인덱스·답변 reader는 별도로 필요하며, 질문 encoder만 로드했다고 답변 문자열이 생성되지는 않는다. 대응 context 모델과 맞는 공간을 사용해야 하므로 임의의 다른 임베딩 모델 벡터를 섞는 것은 적절하지 않다. [모델 관계·사용법](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/README.md)

## 학습 단계와 확인 범위

| 항목 | 확인 내용 |
|---|---|
| 기반 사전학습 | 독립된 BERT Base uncased 두 네트워크로 시작; 원 BERT의 실제 사전학습 로그는 이번 체크포인트와 연결해 확인하지 못함 |
| 검색 지도 학습 | Natural Questions 기반; single-nq는 multiset 변형과 구별 |
| 원 실행 데이터·토큰 규모 | 정확한 소비량 확인 불가 |
| 원 실행 epoch·step·batch·누적 | 해당 HF revision의 실제 실행 로그 확인 불가 |
| 공개 local 레시피 | 40 epoch, batch 1, gradient accumulation 1, LR 0.00002, warmup 1,237 step, weight decay 0, hard negative 1 |
| optimizer·scheduler | 코드가 AdamW를 사용하고 local YAML은 linear warmup을 명시; 실제 배포 실행의 전체 스케줄 확인 불가 |
| precision·하드웨어 | 카드가 논문 기반으로 32GB GPU 8개를 기재; GPU 기종·실행 시간·해당 HF 변환 revision과의 직접 연결·precision 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 후속 단계 설명 미공개 |

출처: [카드](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/README.md), [local 학습 YAML](https://github.com/facebookresearch/DPR/blob/a31212dc0a54dfa85d8bfa01e1669f149ac832b7/conf/train/biencoder_local.yaml), [optimizer 코드](https://github.com/facebookresearch/DPR/blob/a31212dc0a54dfa85d8bfa01e1669f149ac832b7/dpr/models/hf_models.py). **local YAML은 재현·개발용 공개 설정이며 원 single-nq 모델을 batch 1로 40 epoch 학습했다는 증거가 아니다.** 원 실행값의 빈칸을 이 값으로 채우지 않았다. 학습 epoch와 optimizer step, warmup step은 서로 다르다.

## 평가·용도·비교

카드가 논문에서 옮긴 표의 NQ 수치는 **top-20 78.4%, top-100 85.4%**다. 이는 상위 후보 안에 답변 근거가 포함되는 검색 평가이며 최종 답변 exact match나 문장 임베딩 유사도 평가가 아니다. 질문 encoder 하나만의 독립 성능이 아니라 대응 문서 encoder·문서 집합·검색 절차가 함께 필요한 결과다. 이 HF revision과 원 논문 실행을 수치적으로 대조하지 않았고 seed·분산은 확인 불가다. 다른 데이터셋 열은 각각의 학습 설정과 평가 조건을 확인하지 않은 채 이 NQ 체크포인트의 일반화 성능으로 해석하지 않았다. [평가표](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/README.md)

영어 개방형 QA의 근거 문서 검색 실험과 dual-encoder 구조 연구에 적합하다. 비상업 라이선스를 고려해야 하며 한국어·사내 전문 문서·최근 지식에서는 별도 검증이 필요하다. 검색 문서를 추가한다고 encoder의 가중치가 최신 사실로 재학습되는 것은 아니다. 가중치를 내려받거나 연산 실험을 하지 않았으며 속도·VRAM도 실측하지 않았다. [용도·라이선스](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/README.md)

[전날 BGE Reranker](2026-12-14-bge-reranker-base.md)는 질문과 문서를 함께 읽고 후보마다 점수를 낸다. DPR은 문서 벡터를 미리 만들 수 있어 후보 생성 역할을 맡는다는 차이가 있다. [E5 Small v2](2026-12-09-e5-small-v2.md)와도 학습 데이터·인코더 대응 방식이 다르므로 차원 수만으로 검색 품질을 순위 매길 수 없다. [DPR 설명](https://huggingface.co/facebook/dpr-question_encoder-single-nq-base/blob/d04a52f6d2f96c60117a925e8c24c4043a75f265/README.md)
