# MPNet Base: 마스킹과 순열 예측을 결합하는 인코더

조사일: 2026-12-30 (Asia/Seoul)

| 항목 | 확인 내용 | 출처 |
|---|---|---|
| 모델·조직 | `microsoft/mpnet-base` / Microsoft | [공식 설명](https://github.com/microsoft/MPNet/blob/081523a788c1556f28dd90cbc629810f48b083fb/README.md) |
| revision | `6996ce1e91bd2a9c7d7f61daec37463394f73f09` | [API](https://huggingface.co/api/models/microsoft/mpnet-base) |
| 발표일 | 논문 2020-04-20; HF 최초 공개일 확인 불가 | [논문](https://arxiv.org/abs/2004.09297) |
| 목적·기반 | MPNet 사전학습 인코더, 별도 초기 checkpoint ID 확인 불가 | [공식 설명](https://github.com/microsoft/MPNet/blob/081523a788c1556f28dd90cbc629810f48b083fb/README.md) |
| 라이선스 | HF 모델 카드 파일 확인 불가(404); 코드와 가중치의 이용 조건은 별도 확인 필요 | [저장소](https://huggingface.co/microsoft/mpnet-base/tree/6996ce1e91bd2a9c7d7f61daec37463394f73f09) |
| 공개 관심 | 다운로드 15,943회(최근 한 달), 좋아요 51개(누적), 조사일 확인 | [API](https://huggingface.co/api/models/microsoft/mpnet-base) |

기존 models·issues 85개 기록을 읽었다. 기존 all-mpnet-base-v2 글에 기반 모델로 등장하지만 원 MPNet의 독립 구조 분석은 없었다. 같은 가중치의 미러·양자화 분석도 없음을 확인했다. 전날 CNN에서 언어 이해 인코더로 분야를 전환했다. trending 순위는 확인 불가이며 관심 지표는 성능 증거가 아니다.

## 구성과 동작

| 항목 | 고정 config 값 |
|---|---|
| 아키텍처 | MPNetForMaskedLM, dense 인코더 |
| 블록·hidden·FFN | 12 / 768 / 3,072 |
| attention heads | 12, 별도 KV head 수 설정 없음 |
| head dimension | 계산값 768÷12=64; 균등 분할 가정 |
| 위치 | relative_attention_num_buckets 32, max_position_embeddings 514 |
| vocabulary | 30,527 |
| 활성화·dropout | GELU / hidden·attention 0.1 |
| token | BOS 0, EOS 2, PAD 1 |
| 총·활성 파라미터 | 정확한 HF 텐서 총수 확인 불가; MoE 없음 |

출처: [config](https://huggingface.co/microsoft/mpnet-base/blob/6996ce1e91bd2a9c7d7f61daec37463394f73f09/config.json). 위치 테이블 값 514를 사용자 본문 514토큰 허용으로 단정하지 않는다. 공식 사전학습 예제는 길이 512를 사용한다. [예제](https://github.com/microsoft/MPNet/blob/081523a788c1556f28dd90cbc629810f48b083fb/README.md)

MLM은 가려진 토큰을 독립적으로 예측하기 쉬운 반면, MPNet은 예측 토큰 사이의 의존성을 순열 기반 예측으로 학습하고 전체 위치 정보를 보완한다. 쉽게 말해 빈칸들을 서로 무관한 문제로만 보지 않고, 앞서 복원한 정보와 원래 문장의 위치를 함께 활용하도록 훈련한다. 순열 학습이 추론 때 자연스러운 왼쪽부터의 대화 생성기라는 뜻은 아니다. [논문](https://arxiv.org/abs/2004.09297)

## 공개 학습 정보

| 항목 | 확인 범위 |
|---|---|
| 원 사전학습 데이터 | 논문은 160GB 초과 text corpus를 설명; 이 revision의 정확한 소비량 확인 불가 |
| 원 epoch·step·batch | 실제 완료 epoch·step·batch 확인 불가 |
| 공개 demo | WikiText-103 예제, 125,000 updates, warmup 10,000, LR 0.0005 |
| demo optimizer | Adam, betas (0.9,0.98), eps 1e-6, weight decay 0.01 |
| demo schedule·batch | polynomial_decay, max_sentences 16, update_freq 16, 길이 512 |
| precision·hardware | demo --fp16; 실제 배포 가중치 precision·GPU 기종·대수 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 후속 단계 이력 미공개 |

출처: [공식 README](https://github.com/microsoft/MPNet/blob/081523a788c1556f28dd90cbc629810f48b083fb/README.md), [논문](https://arxiv.org/abs/2004.09297). demo 설정을 원 가중치 실행 로그로 사용하지 않았다. demo의 update_freq 16은 누적 인자이지 encoder 12층과 같은 개념이 아니다. 원 학습 epoch를 config로 추정하지 않는다.

공식 README는 relative-position 변형과 whole-word mask를 별도 옵션으로 안내한다. 따라서 기본 demo 명령과 HF config의 상대 위치 구성까지 완전히 같다고 판단하지 않았다. 원 실행 설정과 연결되지 않은 수치는 확인 불가로 남겼다. [공식 옵션 설명](https://github.com/microsoft/MPNet/blob/081523a788c1556f28dd90cbc629810f48b083fb/README.md)

## 평가와 활용 한계

논문은 GLUE·SQuAD 등 downstream fine-tuning 평가를 제시하지만 이 HF revision과 task별 실행 조건을 직접 대조하지 못해 수치를 확정하지 않았다. 원 사전학습 모델과 별도 task head·fine-tuning 결과는 구분해야 한다. [논문](https://arxiv.org/abs/2004.09297)

문장 분류·질의응답 추가 학습과 사전학습 목표 연구에 활용할 수 있다. 이 원 모델을 문장 검색용 cosine embedding으로 바로 검증됐다고 가정해서는 안 된다. 한국어·긴 문서 품질은 별도 확인 대상이다. 가중치를 내려받거나 추론하지 않았고 속도·VRAM을 실측하지 않았다.

[기존 all-mpnet-base-v2](../11/2026-11-29-all-mpnet-base-v2.md)는 문장 임베딩 목적의 후속 학습 모델이다. [FNet](2026-12-28-fnet-base.md)은 attention 대신 Fourier mixer를 사용한다. 이번 MPNet은 attention 인코더의 학습 목표 결합에 초점을 둔다는 차이가 있으며 동일 조건 없이 품질 순위를 정하지 않는다. [공식 설명](https://github.com/microsoft/MPNet/blob/081523a788c1556f28dd90cbc629810f48b083fb/README.md)
