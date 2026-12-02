# DistilRoBERTa-base: RoBERTa 교사를 압축한 6층 영어 encoder

조사일: 2026-12-03 (한국 시간). 가중치 다운로드·추론·학습 없이 공개 자료를 분석했다.

## 선정과 식별

Hub API에서 최근 한 달 다운로드 **1,460,692회**, 누적 좋아요 **184개**를 확인했다. 사용 관심도이며 성능이나 사용자 수의 증거는 아니다. Salesforce 이미지 질의응답에서 Hugging Face 영어 encoder로 분야·조직을 바꿨다. 기존 models·issues 62개 기록 전체를 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. 기존 DistilBERT와는 교사·어휘·구조가 다른 RoBERTa 계열 원본이다. [API](https://huggingface.co/api/models/distilbert/distilroberta-base)

| 항목 | 내용 |
|---|---|
| ID / 개발 | `distilbert/distilroberta-base` / Hugging Face 연구진 |
| revision | `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b` |
| 교사·단계 | RoBERTa-base의 지식 증류·masked language modeling 사전학습 |
| 발표 / 조사 | 공식 distillation 기록 2019-10-23 / 조사 2026-12-03 |
| 용도·언어 | 영어 fill-mask·후속 분류·질의응답 학습, 대소문자 구분 |
| 라이선스 | Apache-2.0 |

[고정 카드](https://huggingface.co/distilbert/distilroberta-base/blob/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b/README.md), [공식 공개 이력](https://github.com/huggingface/transformers/blob/v4.12.5/examples/research_projects/distillation/README.md). 관련 DistilBERT 논문 날짜를 DistilRoBERTa 출시일로 쓰지 않았다.

## 구조

| 항목 | 확인값 |
|---|---|
| 저장 파라미터 | Hub F32 82,760,793개. 실제 trainable 계수는 로딩으로 재집계 안 함 |
| 유형·깊이 | Dense 양방향 RoBERTa encoder, 6층 |
| hidden / FFN | 768 / 3,072, GELU |
| attention / KV head | 표준 MHA 12개, KV도 12개 |
| head dimension | `768÷12=64`: 계산값 |
| 어휘·token type | 50,265 / 1 |
| 위치 테이블 | max_position_embeddings 514. 실제 유효 입력 토큰 한도와 동일시하지 않음 |
| dropout / LayerNorm | hidden·attention 0.1 / epsilon 1e-5 |
| head | masked token 예측용 MLM head |
| MoE·생성 decoder | 없음 |

[config](https://huggingface.co/distilbert/distilroberta-base/blob/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b/config.json), [카드](https://huggingface.co/distilbert/distilroberta-base/blob/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b/README.md), [메타데이터](https://huggingface.co/api/models/distilbert/distilroberta-base). 세부 position 구현은 이번 조사에서 확인 불가로 남긴다.

문장 앞뒤를 함께 읽어 가려진 단어 후보를 예측한다. 교사의 출력 분포와 표현을 배우는 증류는 단순히 교사 레이어 절반을 버리고 추론하는 것과 다르다. 학생도 별도 학습을 거친다. 카드상 6층·768차원·12 head이므로 압축은 모든 차원을 절반으로 만드는 방식이 아니다. [카드](https://huggingface.co/distilbert/distilroberta-base/blob/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b/README.md), [방법론 논문](https://arxiv.org/abs/1910.01108)

## 학습 공개 범위

| 항목 | 확인한 범위 |
|---|---|
| 데이터 | OpenWebText, 카드 설명상 교사보다 약 4배 적은 학습 데이터 |
| 단계 | RoBERTa-base 교사 증류, DistilBERT와 같은 방법론 사용 |
| epoch / optimizer step | 이 학생 모델의 실제 실행값 확인 불가 |
| 데이터·토큰 수 | 정확한 소비 토큰·반복 이력 확인 불가 |
| batch / gradient accumulation | 해당 실행값 확인 불가 |
| LR / scheduler / optimizer | 개별 DistilRoBERTa 원 실행 설정 확인 불가 |
| precision / 장비 | 배포 F32. 원 학습 precision·장비는 확인 불가 |
| SFT·DPO·RL·LoRA | 이 기본 모델의 해당 후속 단계 적용 미공개 |

[고정 카드 Training Details](https://huggingface.co/distilbert/distilroberta-base/blob/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b/README.md), [공식 코드·설명](https://github.com/huggingface/transformers/blob/v4.12.5/examples/research_projects/distillation/README.md). 일반 DistilBERT 예제나 교사 RoBERTa의 epoch를 오늘 모델의 실제 값으로 옮기지 않았다.

방법론 논문은 언어 모델링·증류·cosine 거리의 결합 loss를 설명한다. 그러나 논문 BERT 실험의 데이터·학습값·성능 보존율을 RoBERTa 학생에 그대로 적용할 수 없다. 6층은 구조 깊이이지 6 epoch 학습이라는 뜻이 아니다. [논문](https://arxiv.org/abs/1910.01108), [공식 DistilRoBERTa 공개 설명](https://github.com/huggingface/transformers/blob/v4.12.5/examples/research_projects/distillation/README.md)

## 평가와 활용 한계

카드의 GLUE **test** 후속 학습 결과는 MNLI 84.0, SST-2 92.5, CoLA 59.3, STS-B 88.3이다. 서로 다른 task·metric의 수치이므로 모두 동일한 정확도로 해석하거나 평균만으로 서비스를 평가하지 않는다. 오늘 기본 MLM 모델의 무학습 분류 성능도 아니다. [고정 평가 표](https://huggingface.co/distilbert/distilroberta-base/blob/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b/README.md)

공식 저장소는 2020년 평가 버그를 수정해 수치를 갱신했다고 설명한다. 역사적 비교에서는 보고 시점·평가 구현·후속 학습 조건을 확인해야 한다. 카드의 “평균 두 배 빠름”도 하드웨어·batch·길이를 고정한 이번 실측이 아니므로 사용자 장비 속도로 제시하지 않는다. [공식 수정 이력](https://github.com/huggingface/transformers/blob/v4.12.5/examples/research_projects/distillation/README.md), [카드](https://huggingface.co/distilbert/distilroberta-base/blob/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b/README.md)

기존 [DistilBERT base uncased](../10/2026-10-18-distilbert-base-uncased.md)는 BERT 교사·소문자화 계열이다. 오늘 모델은 RoBERTa 교사·대소문자 구분·다른 어휘를 사용하므로 tokenizer와 가중치를 섞으면 안 된다. 분석상 영어 분류·토큰 label 학습이나 fill-mask 연구의 출발점에 적합하다. 별도 contrastive 학습 없이 좋은 문장 검색 벡터라고 보장할 수 없으며 대화 생성 모델도 아니다. 속도·VRAM·한국어·사용자 도메인 정확도는 실측하지 않았다.
