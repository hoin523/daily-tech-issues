# CodeGen Mono 350M: Python으로 이어서 사전학습한 코드 생성기

조사일: 2026-12-18 (Asia/Seoul)

## 식별과 선정

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 모델 / 조직 | `Salesforce/codegen-350M-mono` / Salesforce | [카드](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/README.md) |
| revision | `d9107f71cca463240db1143f4a75a927a27fcb27` | [API](https://huggingface.co/api/models/Salesforce/codegen-350M-mono) |
| 기반 / 목적 | CodeGen-Multi 350M에서 Python 추가 사전학습, 코드 완성·프로그램 합성 | [카드](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/README.md) |
| 발표일 / 라이선스 | 논문 최초 공개 2022-03-25 / BSD-3-Clause | [논문](https://arxiv.org/abs/2203.13474), [카드](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/README.md) |
| 공개 지표 | 조사 시 다운로드 21,011회(최근 한 달), 좋아요 101개(누적) | [API](https://huggingface.co/api/models/Salesforce/codegen-350M-mono) |

trending 순위와 해당 HF 체크포인트 최초 배포일은 확인 불가다. 다운로드·좋아요는 관심 지표이며 성능 증거가 아니다. 기존 models·issues 77개 기록을 모두 읽고 동일 모델·revision 및 실질적인 미러·양자화 분석이 없음을 확인했다. 전날 한국어 TTS에 이어 다른 조직의 코드 생성 모델을 선정했다.

## 구조와 핵심 동작

| 항목 | 값·해석 |
|---|---|
| 아키텍처 | `CodeGenForCausalLM`, dense 자동 회귀 decoder |
| 총·활성 파라미터 | 카드 명목 350M; 정확한 체크포인트 텐서 총수 확인 불가. MoE 라우팅 없음 |
| 블록 / hidden | 20 / 1,024 |
| heads / KV heads | 16 / 별도 GQA·KV head 수 설정 없음 |
| head dimension | 계산값 1,024÷16=64, 균등 분할 가정 |
| FFN | config n_inner=null; 공식 코드 기본 4×1,024=4,096 |
| context | n_ctx·n_positions 2,048; 입력과 생성의 전체 길이를 함께 고려 |
| 위치 정보 | rotary_dim 32; 각 head 64차원 중 일부에 rotary 적용 |
| 활성화 / dropout | gelu_new / attention·embedding·residual dropout 0 |
| vocabulary | 51,200; GPT2Tokenizer 지정 |
| embedding 공유 | tie_word_embeddings=false |
| precision | config float16; 실제 학습 정밀도의 직접 증거는 아님 |

출처: [고정 config](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/config.json), [공식 modeling 코드](https://github.com/salesforce/CodeGen/blob/ec21c93bda19c087f419f552c196afa9a36ee890/codegen1/jaxformer/hf/codegen/modeling_codegen.py).

주석이나 함수 앞부분이 주어지면 앞선 토큰만 보고 다음 토큰을 예측한다. 미래 토큰을 가리는 causal attention을 사용하므로, 양방향 인코더처럼 뒤 문장을 미리 참조하지 않는다. 공식 블록 구현에서는 같은 정규화 입력으로 attention과 FFN을 계산하고 두 결과를 잔차에 더한다. FFN이 attention 결과를 기다리는 순차 경로와 구별되는 지점이다. [공식 코드](https://github.com/salesforce/CodeGen/blob/ec21c93bda19c087f419f552c196afa9a36ee890/codegen1/jaxformer/hf/codegen/modeling_codegen.py)

rotary_dim 32는 레이어 수나 최대 길이가 아니다. 공식 코드는 query·key를 rotary 구간과 나머지 구간으로 나눠 처리한다. 또한 config의 생성 기본 max_length 50은 작업 예시 설정이며 구조적 최대 context 2,048과 별개다. [코드](https://github.com/salesforce/CodeGen/blob/ec21c93bda19c087f419f552c196afa9a36ee890/codegen1/jaxformer/hf/codegen/modeling_codegen.py), [config](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/config.json)

## 단계별 학습

카드는 Mono가 Multi에서 이어 학습됐으며 BigPython이 71.7B token 규모라고 명시한다. 이는 데이터셋 규모와 실제 소비 token 수를 구분해야 하는 이유다. 학습 목적은 다음 토큰의 cross entropy다. [카드](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/README.md)

| 단계 | 데이터 | 논문 350M LR / warmup / total step |
|---|---|---|
| NL | ThePile | 0.0003 / 3,000 / 350,000 |
| Multi | BigQuery | 0.00018 / 3,000 / 150,000 |
| Mono | BigPython | 0.00018 / 3,000 / 150,000 |

논문 Appendix A 표 6의 단계별 설정이다. [원문](https://arxiv.org/html/2203.13474v5#A1)

| 공통 항목 | 공개 범위 |
|---|---|
| batch | 논문 350M 표기 500k; sample 수로 해석하지 않고 원문 단위를 확인해야 함 |
| optimizer·scheduler | Adam, betas (0.9,0.999), eps 1e-8, gradient clipping 1.0, warmup 후 cosine annealing |
| weight decay | 0.1 |
| hardware | 카드 기준 모델 계열에 TPU-v4-512 사용; 이 revision 실행의 정확한 배치·시간 확인 불가 |
| epoch·누적·precision | 해당 체크포인트 실행의 epoch·gradient accumulation·학습 precision 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 후속 단계 설명 미공개 |

출처: [논문 Appendix A](https://arxiv.org/html/2203.13474v5#A1), [카드](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/README.md). 공개 논문의 설정과 HF 변환 가중치 실행 로그를 직접 대조하지 않았다. 20개 블록으로 epoch를 추정하거나 corpus 크기를 총 소비량으로 옮기지 않았다.

## 평가와 사용 범위

논문 HumanEval 표에서 Mono 350M의 pass@1/10/100은 **12.76/23.11/35.19%**다. 온도 0.2·0.6·0.8 중 각 k의 최고 결과이며, 문제당 200개 샘플로 추정했다. 단일 고정 온도의 첫 생성 성공률로 모두 해석하면 안 된다. [논문 표 1·Appendix B](https://arxiv.org/html/2203.13474v5)

이 값은 테스트를 통과하는 코드 생성 평가이며 실서비스 정답 보장이나 보안 검증 결과가 아니다. 이번 조사에서 HF revision을 재실행하지 않았고, 모델 크기·데이터가 다른 최신 모델과 동일 조건 비교도 수행하지 않았다. [평가 목적](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/README.md)

영어 주석을 바탕으로 Python 함수의 초안을 만들거나 일부 코드를 이어 쓰는 실험에 적합하다. 대화 지시 학습을 거친 assistant라고 가정할 수 없으며, 한국어 설명·최신 라이브러리 API의 품질은 별도 확인이 필요하다. 생성 코드는 실제 입력과 테스트로 검증해야 한다. 가중치를 내려받거나 코드를 생성하지 않았고 속도·VRAM을 실측하지 않았다. [의도된 용도·한계](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/README.md)

[기존 GPT-J](../11/2026-11-28-gpt-j-6b.md)와는 rotary·병렬 블록 아이디어가 연결되지만 크기와 학습 계보가 다르다. [TinyLlama Chat](../11/2026-11-15-tinyllama-1-1b-chat-v1-0.md)과는 Python 추가 사전학습 대 대화 fine-tuning이라는 목적 차이가 있다. 파라미터 수만으로 코드 품질을 순위 매기지 않는다. [공식 구조 코드](https://github.com/salesforce/CodeGen/blob/ec21c93bda19c087f419f552c196afa9a36ee890/codegen1/jaxformer/hf/codegen/modeling_codegen.py), [모델 카드](https://huggingface.co/Salesforce/codegen-350M-mono/blob/d9107f71cca463240db1143f4a75a927a27fcb27/README.md)
