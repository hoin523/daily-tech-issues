# ALBERT Base v2: 12번 계산해도 가중치는 공유하는 언어 인코더

조사일: 2026-12-12 (Asia/Seoul)

## 선정과 식별

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 모델 ID | `albert/albert-base-v2` | [모델 카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |
| 개발·배포 | 원 연구 Google Research의 ALBERT; HF 카드는 Hugging Face 팀 작성 | [공식 저장소](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/README.md), [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |
| revision | `8e2f239c5f8a2c0f253781ca60135db913e5c80c` | [HF API](https://huggingface.co/api/models/albert/albert-base-v2) |
| 발표일 | 논문 최초 공개 2019-09-26; 공식 최초 릴리스 2019-10-09는 v1 계열. v2 정확한 최초 배포일은 확인 불가 | [논문](https://arxiv.org/abs/1909.11942), [릴리스 기록](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/README.md) |
| 목적·기반 | 영어 uncased MLM 사전학습 인코더, 별도 기반 모델 ID는 확인 불가 | [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |
| 라이선스 | Apache-2.0 | [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |
| 인기 지표 | 조사 시 다운로드 506,422회(최근 한 달), 좋아요 151개(누적) | [HF API](https://huggingface.co/api/models/albert/albert-base-v2) |

공개 다운로드·좋아요로 사용과 관심을 확인했다. trending 순위를 확보한 것은 아니며 인기 지표를 성능 근거로 쓰지 않는다. 기존 models·issues 71개 기록 전체를 읽어 동일 모델 및 실질적으로 같은 미러·양자화 분석이 없음을 확인했다. 최근 영상 인식·화자 임베딩에 이어 텍스트 인코더를 골랐다. v1은 기존 분석 대상이 아니므로 재분석에 해당하지 않는다.

## 구성과 가중치 공유

아래 구조 값은 [고정 config.json](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/config.json)에 근거한다. 11M은 카드의 반올림 표기이며 체크포인트 텐서를 세어 실측한 값이 아니다.

| 항목 | 값·해석 |
|---|---|
| 유형 | `AlbertForMaskedLM`, 양방향 Transformer 인코더 |
| 총·활성 파라미터 | 카드 약 11M; 정확한 헤드 포함 총수 확인 불가. Dense 모델로 MoE 활성 전문가 개념 없음 |
| 반복 깊이 | `num_hidden_layers=12` |
| 공유 그룹 | `num_hidden_groups=1`, `inner_group_num=1`: 하나의 Transformer 그룹을 반복 사용 |
| embedding / hidden | 128 / 768 |
| FFN dimension | 3,072 |
| attention heads / KV | 12 / 별도 KV head 수 설정 없음; 일반 multi-head attention |
| head dimension | 계산값 768÷12=64, 균등 head 분할 가정 |
| 입력 길이 | `max_position_embeddings=512`; 특수 토큰도 길이에 포함 |
| 위치 정보 | 학습 가능한 절대 위치 embedding; RoPE 구성 아님 |
| vocabulary / type | 30,000 / segment type 2개 |
| 활성화 / dropout | `gelu_new`; hidden·attention dropout 0, classifier dropout 설정 0.1 |

공간을 절약하는 첫 장치는 **임베딩 분해**다. 단어마다 처음부터 768개 숫자를 저장하지 않고 128차원 표현을 만든 뒤 hidden 공간으로 투영한다. 단어 행렬만 비교하면 계산값은 30,000×768=23,040,000개 대 30,000×128=3,840,000개로 6분의 1이다. 이는 위치·segment embedding, 투영 행렬, bias와 출력 헤드를 제외한 부분 비교이며 총 파라미터 감소율이 아니다. [config](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/config.json), [공식 구현](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/modeling.py)

두 번째는 **층 사이 가중치 공유**다. 같은 계산 규칙을 열두 번 적용하되 각 회차의 hidden state는 달라진다. 책 한 권의 같은 교정 규칙으로 문장을 여러 번 다듬는 것과 비슷하다. 가중치가 적어도 순차적인 열두 번 계산은 남으므로, 12개의 독립 블록을 1회 계산으로 줄였다고 해석하면 안 된다. 12는 epoch도 아니다. [구조 설명](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md), [구현](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/modeling.py)

MLM은 가린 토큰을 앞뒤 문맥으로 복원하고 SOP는 연속된 두 구간의 순서가 올바른지 학습한다. SOP는 무관한 두 문장인지 판별하는 BERT의 NSP와 구별된다. 다만 HF config의 배포 아키텍처는 MLM 헤드를 지정하므로 SOP 학습 목표가 있었다는 사실과 현재 로드되는 헤드 구성을 구분해야 한다. [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md), [사전학습 코드](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/run_pretraining.py)

## 학습 정보: v2 실행과 예제의 분리

| 단계·항목 | 확인 범위 | 근거 |
|---|---|---|
| 사전학습 목표 | MLM + SOP | [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |
| v2 학습량 | Base는 10M step이라고 공식 명시; epoch는 미공개 | [v2 설명](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/README.md) |
| 데이터 | HF 카드는 BookCorpus·영어 Wikipedia를 설명. 공식 v2 설명은 추가 데이터 사용을 명시하므로 두 자료만이 v2 전체라고 단정하지 않음; 정확한 v2 혼합·토큰 소비량 확인 불가 | [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md), [공식 설명](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/README.md) |
| tokenizer | lowercase, SentencePiece, 30,000개 vocabulary | [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |
| 실제 batch / accumulation | Base v2 실행값 확인 불가 | [공식 실행 예제와 구분](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/README.md) |
| 실제 optimizer·LR·scheduler | 정확한 Base v2 실행 설정 확인 불가; 공개 코드는 optimizer 선택과 warmup·감쇠 구현을 제공 | [optimizer 코드](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/optimization.py) |
| precision / hardware | 해당 HF revision에 대응하는 실제 학습 정밀도·기종·대수 확인 불가 | [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |
| 후속 task fine-tuning | 아래 평가는 작업별 fine-tuning 이후 결과; 이 배포 모델 자체가 작업별 분류기로 학습됐다는 의미는 아님 | [평가 설명](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |
| SFT·DPO·RL·LoRA | 해당 단계 설명 미공개 | [카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md) |

공식 README의 **일반 사전학습 명령 예제**는 batch 4,096, 길이 512, LAMB, LR 0.00176, 125,000 step, warmup 3,125 step을 제시한다. 이것은 Base v2의 10M step 실행 로그가 아니며 그 값을 대신하지 않는다. 마찬가지로 코드 기본값을 실제 학습 설정이라고 옮기지 않았다. dropout 0도 config에서 확인한 값과 v2 전략 설명에 해당하며 학습 정밀도를 알려주지는 않는다. [실행 예제·v2 설명](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/README.md)

## 공개 평가와 적용

공식 v2 비교표에서 Base의 **SST-2는 92.9**, **RACE는 66.8**이며, v1 Base는 각각 90.3과 64.0이다. 모두 task fine-tuning 결과로 소개된 수치다. 추가 데이터·학습량·dropout 전략이 함께 바뀌어 가중치 공유 하나만의 효과로 볼 수 없다. 이 표 자체에서 모든 작업의 split·seed·분산과 실행 조건이 완전하게 연결되는 것은 아니므로, HF revision을 직접 재평가한 결과나 통계적 유의성의 근거로 쓰지 않는다. [공식 비교표와 fine-tuning 주의사항](https://github.com/google-research/albert/blob/b772393d3dae115b493258ce8e37c17b2cc62100/README.md)

분류·토큰 라벨링·추출형 질의응답을 위한 작은 영어 인코더 기반으로 활용할 수 있다. 대화형 자동 회귀 생성기나 검증된 문장 검색 임베딩으로 바로 간주해서는 안 된다. 한국어·긴 문서·편향 관련 품질은 별도 평가가 필요하다. 이번 조사에서는 가중치를 내려받지 않았으며 속도·VRAM을 측정하지 않았다. [용도·편향 설명](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md)

[기존 DistilRoBERTa](2026-12-03-distilroberta-base.md)와 비교할 때 ALBERT는 반복 계산의 파라미터를 공유하는 방식에 주목해야 한다. 파라미터 수가 작다는 사실만으로 추론도 같은 비율로 빨라진다고 볼 수 없다. [ELECTRA](2026-12-07-electra-small-discriminator.md)의 대체 토큰 판별 목표와 달리 여기서는 MLM·SOP가 핵심이다. 이 비교는 구조와 학습 목표 비교이며 동일 조건 성능 순위가 아니다. [ALBERT 카드](https://huggingface.co/albert/albert-base-v2/blob/8e2f239c5f8a2c0f253781ca60135db913e5c80c/README.md), [논문](https://arxiv.org/abs/1909.11942)
