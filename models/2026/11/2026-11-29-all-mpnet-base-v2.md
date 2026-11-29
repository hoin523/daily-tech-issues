# all-mpnet-base-v2: 12층 MPNet과 평균 pooling으로 만드는 768차원 벡터

조사일: 2026-11-29 (한국 시간). 공개 자료 분석이며 가중치 다운로드·추론·학습은 수행하지 않았다.

## 선정과 식별

Hub API에서 최근 한 달 다운로드 **18,754,142회**, 누적 좋아요 **1,412개**를 확인했다. 사용 관심도이며 성능·사용자 수의 증거는 아니다. EleutherAI 텍스트 생성에서 Sentence Transformers 임베딩으로 분야·개발 주체를 바꿨다. 기존 models·issues 58개 기록을 모두 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. [API](https://huggingface.co/api/models/sentence-transformers/all-mpnet-base-v2)

| 항목 | 내용 |
|---|---|
| ID / 개발 | `sentence-transformers/all-mpnet-base-v2` / Sentence Transformers·HF Community Week 프로젝트 |
| revision | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |
| 기반 | `microsoft/mpnet-base`를 문장 쌍 contrastive 학습으로 미세조정 |
| 발표 / 조사 | 기반 MPNet 논문 v1 2020-04-20. 이 임베딩 변환본의 정확한 최초 공개일 확인 불가 / 조사 2026-11-29 |
| 용도·언어 | 영어 문장·짧은 문단 검색·군집화·유사도 |
| 라이선스 | Apache-2.0 |

[고정 카드](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/README.md), [기반 논문](https://arxiv.org/abs/2004.09297). 기반 논문 발표일을 all-mpnet-base-v2 출시일로 쓰지 않았다.

## 구조와 pooling

| 항목 | 확인값 |
|---|---|
| 저장 텐서 | F32 109,486,464개 + I64 514개. 정수 buffer를 trainable 계수로 합산하지 않음 |
| encoder | Dense 양방향 MPNet, 12층 |
| hidden / FFN | 768 / 3,072, GELU |
| attention / KV heads | 표준 MHA 12개, KV도 12개 |
| head dimension | `768÷12=64`: 계산값 |
| 어휘 | 30,527 |
| 위치 설정 | position table 514, relative attention buckets 32 |
| 실사용 기본 길이 | sentence-transformers max_seq_length 384 |
| pooling | attention mask를 반영한 token 평균. CLS·max pooling 아님 |
| 출력 | 768차원, 카드 Transformers 예제는 L2 정규화 |
| dropout / LayerNorm | hidden·attention 0.1 / epsilon 1e-5 |
| MoE·decoder | 없음 |

[config](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/config.json), [pooling](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/1_Pooling/config.json), [문장 설정](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/sentence_bert_config.json), [사용 예제](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/README.md), [API](https://huggingface.co/api/models/sentence-transformers/all-mpnet-base-v2). 정확한 trainable 계수는 로딩으로 재집계하지 않았다.

encoder가 문맥을 반영한 토큰 벡터를 만들면 padding을 제외해 평균을 낸다. 정규화한 문장 벡터끼리 내적하면 cosine similarity가 된다. 문서를 미리 벡터화할 수 있지만 서로 다른 임베딩 모델의 공간과 섞으면 안 된다. config의 architectures가 MPNetForMaskedLM이라고 되어 있어도 문장 임베딩 사용에서는 AutoModel 출력과 pooling이 핵심이다. [카드](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/README.md)

## 사전학습과 문장 쌍 미세조정

| 항목 | 확인값과 범위 |
|---|---|
| 기반 사전학습 | Microsoft MPNet의 masked·permuted prediction. 해당 초기 모델의 실행 로그는 이번 조사에서 확인 불가 |
| 문장 학습 데이터 | 카드: 10억 개 이상 pair의 혼합 pool, dataset별 가중 sampling |
| 미세조정 목적 | batch 내 문장 쌍 cosine 점수로 정답 pair를 구분하는 cross entropy |
| 미세조정 step | 100,000 |
| epoch | 명시값 미공개. sampling pool 크기를 소비 pair 수와 동일시하지 않음 |
| batch | 1,024, TPU core당 128 |
| gradient accumulation | 실제 실행 누적 횟수 확인 불가 |
| LR / warm-up | 2e-5 / 500 step |
| optimizer / scheduler | 카드 AdamW. 저장 train_script는 linear warm-up schedule 호출을 포함 |
| 학습 sequence | 128 tokens |
| 하드웨어 | 카드의 해당 학습: TPU v3-8. 프로젝트 전체의 7 TPU 설명과 구분 |
| precision | 배포 텐서 F32. 실제 학습 precision 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 대화 후속 학습 적용 미공개. contrastive 학습과 혼용하지 않음 |

[카드 Training procedure](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/README.md), [고정 학습 스크립트](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/train_script.py), [기반 연구](https://arxiv.org/abs/2004.09297). 카드의 TPU 학습 보고와 저장 스크립트가 동일한 최종 실행을 증명한다고 단정하지 않는다.

`100000×1024=102400000`은 batch를 pair 단위로 읽을 때의 nominal pair 노출 수 계산이다. 10억 pair를 모두 한 번 방문했다는 뜻이 아니며 unique pair 수나 epoch로 바꾸지 않는다. 학습 128, 기본 추론 384, position table 514는 서로 다른 설정이다. 12층도 epoch가 아니다. [카드](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/README.md), [config](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/config.json)

## 평가와 활용 한계

확인한 카드에는 이 revision과 일대일로 대응하는 고정 평가 데이터·split·metric의 결과표가 없다. 기반 MPNet 논문의 GLUE·SQuAD 결과는 문장 임베딩 미세조정본의 검색 점수가 아니다. 따라서 직접 확인하지 않은 최신 MTEB 순위나 평균 점수를 제시하지 않는다. 서비스에서는 검색 Recall@k·nDCG와 유사도 데이터의 상관계수 등 task에 맞는 지표를 구분해 평가해야 한다. [카드](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/e8c3b32edf5434bc2275fc9bab85f82640a19130/README.md), [기반 논문](https://arxiv.org/abs/2004.09297)

기존 [BGE-small-en-v1.5](2026-11-23-bge-small-en-v1-5.md)는 CLS 기반 384차원, 오늘 모델은 평균 기반 768차원이다. F32 벡터만 가정하면 오늘 저장량은 `768×4=3072 bytes`로 384차원의 두 배지만, 이것이 검색 품질 두 배를 뜻하지 않는다. 인덱스와 metadata 메모리는 별도다.

분석상 영어 의미 검색·중복 후보 탐색·군집화의 기준 모델에 적합하다. 384 word pieces보다 긴 입력은 기본적으로 잘리므로 문서 chunking을 검증해야 한다. cosine 점수는 사실성이나 정답 확률이 아니며 한국어·전문 도메인은 별도 평가가 필요하다. 속도·VRAM·사용자 데이터 품질은 실측하지 않았다.
