# ELECTRA-small discriminator: 12층 소형 encoder로 교체 토큰 찾기

조사일: 2026-12-07 (한국 시간). 공개 자료 분석이며 가중치 다운로드·추론·학습은 수행하지 않았다.

## 선정·식별

Hub API에서 최근 한 달 다운로드 **136,121회**, 누적 좋아요 **42개**를 확인했다. 인기 지표이며 성능 증거는 아니다. Meta 음성 인식에서 Google 언어 encoder로 분야·조직을 바꿨다. 기존 models·issues 66개 기록 전체를 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. [API](https://huggingface.co/api/models/google/electra-small-discriminator)

| 항목 | 내용 |
|---|---|
| ID / 개발 | `google/electra-small-discriminator` / Google Research·공동 연구진 |
| revision | `fa8239aadc095e9164941d05878b98afe9b953c3` |
| 기반·단계 | ELECTRA-small 사전학습 discriminator |
| 발표 / 조사 | 논문 v1 2020-03-23 / 조사 2026-12-07. HF 최초 배포일 확인 불가 |
| 언어·라이선스 | 영어 / Apache-2.0 |

[고정 카드](https://huggingface.co/google/electra-small-discriminator/blob/fa8239aadc095e9164941d05878b98afe9b953c3/README.md), [논문](https://arxiv.org/abs/2003.10555).

## 구조

| 항목 | 확인값 |
|---|---|
| 유형 | Dense 양방향 encoder + token별 교체 판별 head |
| 깊이 | 12층 |
| embedding / hidden | 128 / 256. 서로 다른 차원 |
| FFN / activation | 1,024 / GELU |
| attention / KV heads | 표준 MHA 4개, KV도 4개 |
| head dimension | `256÷4=64`: 계산값 |
| position | absolute, max_position_embeddings 512 |
| vocab / token types | 30,522 / 2 |
| dropout / LayerNorm | hidden·attention 0.1 / epsilon 1e-12 |
| 총 파라미터 | 이 revision의 정확한 trainable 계수 확인 불가, 직접 집계 안 함 |
| MoE·생성 decoder | 없음 |

[config](https://huggingface.co/google/electra-small-discriminator/blob/fa8239aadc095e9164941d05878b98afe9b953c3/config.json). 어휘 embedding 행렬만 계산하면 `30522×128=3906816`개다. 전체 모델 파라미터 수와 다르다.

작은 generator가 일부 토큰을 그럴듯한 대안으로 바꾸고 discriminator는 각 위치가 교체됐는지 학습한다. 모든 위치에 학습 신호를 줄 수 있다는 것이 핵심이다. 판별 head는 원래 단어를 복원하는 vocabulary 확률이나 문장의 사실성을 평가하는 head가 아니다. 학습에 generator가 있었다고 배포 discriminator가 다음 단어 생성 모델이 되지는 않는다. [카드](https://huggingface.co/google/electra-small-discriminator/blob/fa8239aadc095e9164941d05878b98afe9b953c3/README.md), [논문](https://arxiv.org/abs/2003.10555)

## 학습 공개 범위

| 항목 | 공개 코드의 small 기본값과 한계 |
|---|---|
| 목적 | generator MLM + discriminator replaced token detection |
| loss 가중치 | generator 1.0, discriminator 50.0 |
| mask 확률 | 0.15 |
| optimizer step | 기본 num_train_steps 1,000,000 |
| epoch | 명시값 미공개 |
| batch / sequence | 기본 train_batch_size 128 / max_seq_length 128 |
| LR / warm-up | 5e-4 / 10,000 step |
| LR decay·규제 | lr_decay_power 1.0, weight_decay_rate 0.01 |
| optimizer·누적 | 개별 HF 실행의 상세 optimizer·gradient accumulation 확인 불가 |
| 데이터·토큰 규모 | 개별 HF revision의 실제 소비량 확인 불가 |
| precision·장비 | 개별 실행 precision·장비 확인 불가. 코드 use_tpu false는 배포 학습 장비 증거가 아님 |
| SFT·DPO·RL·LoRA | 이 기본 모델의 해당 후속 단계 미공개 |

[고정 공식 학습 구성 코드](https://raw.githubusercontent.com/google-research/electra/8a46635f32083ada044d7e9ad09604742600ee7b/configure_pretraining.py). 이 값들은 kwargs로 덮어쓸 수 있는 공개 기본값이며 최종 HF checkpoint 실행 로그가 아니다. 1,000,000 step을 확인된 실제 실행량으로 단정하지 않았다. config의 위치 한도 512와 recipe의 학습 길이 128도 구분한다.

학습 코드의 generator_hidden_size 0.25는 discriminator에 대한 generator 폭 비율이다. discriminator hidden 256을 다시 4분의 1로 줄인 배포 모델로 설명하지 않는다. 층수 12나 학습 길이로 epoch를 추정하지 않는다. [공식 코드](https://raw.githubusercontent.com/google-research/electra/8a46635f32083ada044d7e9ad09604742600ee7b/configure_pretraining.py)

## 평가·활용 한계

논문은 동일한 모델 규모·데이터·연산량 조건에서 MLM과 RTD를 비교한다. 논문 초록의 단일 GPU 4일 사례는 특정 연구 실행이며 이 HF revision의 확정 학습 시간이나 사용자 장비 성능이 아니다. 확인한 카드에는 해당 checkpoint에 대응하는 고정 downstream split·metric·점수표가 없어 정량 성능은 확인 불가로 남긴다. [논문](https://arxiv.org/abs/2003.10555), [카드](https://huggingface.co/google/electra-small-discriminator/blob/fa8239aadc095e9164941d05878b98afe9b953c3/README.md)

카드의 token별 판별 예제는 특정 문장 예시이지 분류·QA benchmark가 아니다. task별 head와 라벨로 미세조정한 평가와 기본 사전학습 head 평가를 구분해야 한다.

기존 [DeBERTa-v3-small](2026-12-05-deberta-v3-small.md)도 RTD 계열이지만 disentangled attention·embedding sharing 방식·차원이 다르다. 오늘 모델은 12층·hidden 256·embedding 128이며 DeBERTa의 6층·768과 다르다. 분석상 영어 분류·토큰 label·QA 연구의 가벼운 출발점으로 활용할 수 있으나 지시 대화·문장 검색 embedding 품질은 별도 검증이 필요하다. 속도·VRAM·한국어·사용자 데이터 정확도는 실측하지 않았다.
