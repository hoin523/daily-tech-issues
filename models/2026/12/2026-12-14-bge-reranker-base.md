# BGE Reranker Base: 질문과 문서를 함께 읽는 재정렬 모델

조사일: 2026-12-14 (Asia/Seoul)

## 식별과 선정

| 항목 | 확인 내용 | 출처 |
|---|---|---|
| 모델 / 개발 조직 | `BAAI/bge-reranker-base` / BAAI | [카드](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/README.md) |
| revision | `2cfc18c9415c912f9d8155881c133215df768a70` | [API](https://huggingface.co/api/models/BAAI/bge-reranker-base) |
| 기반 / 용도 | config의 기반 이름 `xlm-roberta-base`; 질문·문서 쌍의 관련성 점수화 | [config](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/config.json), [카드](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/README.md) |
| 발표일 / 라이선스 | 카드 릴리스 기록 2023-09-12 / MIT | [카드](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/README.md) |
| 공개 관심 지표 | 다운로드 1,282,723회(최근 한 달), 좋아요 248개(누적), 조사일 확인 | [API](https://huggingface.co/api/models/BAAI/bge-reranker-base) |

trending 순위는 확인 불가이며 공개 다운로드·좋아요로 후보의 사용과 관심을 확인했다. 이를 성능 증거로 사용하지 않는다. 기존 models·issues 73개 기록 전체를 읽었고 동일 모델·revision 및 실질적으로 같은 미러·양자화의 구조 분석은 없었다. 기존 BGE 임베딩과 달리 이 모델은 cross-encoder 재정렬기다. 전날 문서 비전에 이어 검색 재정렬을 선정했다.

## 구조와 동작

아래 값은 [고정 config](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/config.json) 기준이다. 사용법은 [공식 재정렬 예제](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/research/old-examples/reranker/README.md)와 대조했다.

| 항목 | 값·해석 |
|---|---|
| 아키텍처 | `XLMRobertaForSequenceClassification`, dense 양방향 인코더 |
| 출력 | 라벨 1개, 질문·문서 쌍당 scalar logit |
| 블록 / hidden / FFN | 12 / 768 / 3,072 |
| heads / KV heads | 12 / 별도 KV head 수 구성값 없음 |
| head dimension | 계산값 768÷12=64, 균등 head 분할 가정 |
| vocabulary / type | 250,002 / 1 |
| 위치 정보 | absolute, 위치 테이블 514개 |
| 실용 입력 길이 | 공식 tokenizer 예제 `max_length=512`; 질문·문서·특수 토큰의 합산 길이 |
| 활성화 / dropout | GELU, hidden·attention dropout 0.1 |
| precision | config float32; 실제 학습 precision 증거는 아님 |
| 총·활성 파라미터 | 정확한 헤드 포함 총수 확인 불가; MoE 전문가 라우팅 없음 |

위치 테이블 514를 사용자 텍스트 514토큰 허용으로 해석하지 않는다. 해당 XLM-R 계열은 padding 등에 위치 인덱스를 사용하며 공식 실행 예제는 512로 잘라 넣는다. 또한 config의 `use_cache`가 true여도 이 모델을 자동 회귀 생성기로 해석하면 안 된다. [config](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/config.json), [입력 예제](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/research/old-examples/reranker/README.md)

임베딩 검색에서는 질문과 문서를 따로 벡터로 만들어 가까운 문서를 찾는다. 이 모델은 질문과 후보 문서를 하나의 입력으로 넣어 서로의 토큰을 직접 참조하게 한 뒤 점수 하나를 낸다. 예를 들어 “판다는 무엇인가?”와 각 후보 문서를 함께 읽고 적합한 문서를 위로 올리는 방식이다. 문서 벡터만 미리 저장해 모든 질문에 재사용하는 구조가 아니므로 대규모 전체 문서보다 1차 검색의 상위 후보를 재정렬하는 용도에 맞는다. [공식 설명](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/README.md)

출력 logit을 확률이나 cosine similarity로 동일시하지 않는다. 양수·음수의 절대 기준보다 같은 질문의 후보 간 순위가 우선이며, 특정 서비스의 통과 threshold는 그 서비스의 검증 자료로 정해야 한다. [공식 raw logits 예제](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/research/old-examples/reranker/README.md)

## 학습: 원 체크포인트와 추가 학습 예제

| 단계 | 확인 범위 |
|---|---|
| 기반 사전학습 | config가 XLM-R Base를 가리킴. 이 revision에 연결된 기반 가중치 SHA와 실제 실행 이력 확인 불가 |
| 원 reranker 학습 | epoch·총 step·데이터 및 토큰 규모·batch·누적·LR·scheduler·optimizer·precision·하드웨어 확인 불가 |
| 사용자 추가 fine-tuning 예제 | LR 0.00006, 5 epoch, gradient accumulation 4, train_group_size 16, max_len 512, weight decay 0.01, fp16 |
| 예제 batch·하드웨어 | per-device batch와 GPU 수는 placeholder; 실제 실행값 아님 |
| 예제 그룹 구성 | 안내상 질문당 양성 1개와 음성 15개; hard negative 사용 권고 |
| SFT·DPO·RL·LoRA | 원 모델의 해당 후속 단계 설명 미공개 |

출처: [HF config](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/config.json), [공식 추가 학습 안내](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/research/old-examples/reranker/README.md). 예제는 이미 배포된 `bge-reranker-base`에서 시작하는 사용자의 도메인 추가 학습이므로 원 모델의 학습 설정으로 옮기지 않았다. scheduler·optimizer를 현재 라이브러리 기본값에서 추정하지 않았고, 12개 블록이나 512 입력 길이로 epoch를 계산하지 않았다.

관련 [C-Pack 보고서](https://arxiv.org/abs/2309.07597)는 중국어 임베딩 자원과 평가 체계를 설명한다. 거기에 소개된 임베딩 학습 전체를 이 cross-encoder 체크포인트의 실행 로그로 간주하지 않는다. 원 모델 학습 수치의 빈칸은 보고서의 다른 모델 수치로 메우지 않았다.

## 평가와 한계

고정 카드의 model-index에 다음 점수가 기록돼 있다. 이번 조사에서 재평가한 결과가 아니다.

| 데이터셋 / split | MAP | MRR |
|---|---:|---:|
| CMedQAv1 / test | 81.27 | 84.14 |
| CMedQAv2 / test | 84.10 | 86.79 |
| MMarcoReranking / dev | 35.46 | 34.60 |
| T2Reranking / dev | 67.28 | 77.13 |

출처: [고정 카드 평가 메타데이터](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/README.md). 표시값은 카드 수치를 소수 둘째 자리로 반올림했다. 데이터셋 revision이 `None`이고 평가 코드 버전·후보 구성·seed·절단 조건 전체가 함께 고정되지 않아 타 모델과 엄밀한 동일 조건 비교는 확인 불가다. MAP는 관련 문서들의 순위 전반, MRR은 첫 관련 문서의 순위에 주목하는 서로 다른 지표다. 이 중국어 평가를 한국어 검색 성능으로 일반화하지 않는다.

RAG 검색 후보의 순서를 개선하는 부품으로 사용할 수 있다. 그러나 1차 검색에서 빠진 문서를 복원할 수 없고 긴 문서 절단으로 답변 근거가 누락될 수 있다. 카드의 명시 언어는 영어·중국어이며 한국어의 품질은 별도 검증 대상이다. 처리 속도와 VRAM은 실측하지 않았다. [언어·재정렬 용도](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/README.md)

[기존 BGE-M3](../10/2026-10-11-bge-m3.md)와 [E5 Small v2](2026-12-09-e5-small-v2.md)는 검색용 벡터 표현을 만드는 모델로, 후보 생성 단계에서 활용할 수 있다. 이 reranker는 질문·문서 쌍을 직접 점수화하므로 역할과 비용 구조가 다르다. 후보 수를 늘리면 비교해야 할 쌍도 늘어나는 것이 구조상 제약이며, 실제 정확도·지연시간의 균형은 자체 데이터로 측정해야 한다. [공식 설명](https://huggingface.co/BAAI/bge-reranker-base/blob/2cfc18c9415c912f9d8155881c133215df768a70/README.md), [공식 점수화 구현](https://github.com/FlagOpen/FlagEmbedding/blob/897baa67c0ffddbfccf4e6776ff55310d67809d4/FlagEmbedding/finetune/reranker/encoder_only/base/modeling.py)
