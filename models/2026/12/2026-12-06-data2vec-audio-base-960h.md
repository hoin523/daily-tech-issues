# data2vec Audio Base-960h: 문맥 표현 자기증류와 12층 CTC 음성 인식

조사일: 2026-12-06 (한국 시간). 가중치 다운로드·추론·학습 없이 공개 자료를 분석했다.

## 선정과 식별

Hub API에서 최근 한 달 다운로드 **4,779회**, 누적 좋아요 **12개**를 확인했다. 사용 실적이며 성능 증거는 아니다. Microsoft 언어 이해에서 Meta 음성 인식으로 분야·조직을 바꿨다. 기존 models·issues 65개 기록 전체를 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. [API](https://huggingface.co/api/models/facebook/data2vec-audio-base-960h)

| 항목 | 값 |
|---|---|
| ID / 조직 | `facebook/data2vec-audio-base-960h` / Meta AI |
| revision | `32331f3123e703528918aa688a9a38232d58c872` |
| 기반·단계 | data2vec Audio Base 사전학습 후 960시간 LibriSpeech CTC 미세조정 |
| 발표 / 조사 | 관련 논문 v1 2022-02-07 / 조사 2026-12-06. HF 최초 공개일 확인 불가 |
| 용도·라이선스 | 영어 16kHz 음성 인식 / Apache-2.0 |

[카드](https://huggingface.co/facebook/data2vec-audio-base-960h/blob/32331f3123e703528918aa688a9a38232d58c872/README.md), [논문](https://arxiv.org/abs/2202.03555).

## 구조

| 항목 | 확인값 |
|---|---|
| 음성 특징 추출기 | 7개 합성곱, 각 512채널, bias 없음 |
| kernel / stride | [10,3,3,3,3,2,2] / [5,2,2,2,2,2,2] |
| encoder | 양방향 Dense Transformer 12층 |
| hidden / FFN | 768 / 3,072, GELU |
| attention / KV heads | 표준 MHA 12개, KV도 12개 |
| head dimension | `768÷12=64`: 계산값 |
| 위치 관련 config | conv_pos_kernel_size 19, num_conv_pos_embeddings 5, groups 16 |
| 출력 | CTC vocab 32, pad 0 |
| dropout | hidden·attention·activation·final 0.1, LayerDrop 0.1 |
| adapter | add_adapter false. num_adapter_layers 3만 보고 활성으로 읽지 않음 |
| 총 파라미터 | 해당 revision 정확한 총·trainable 계수 확인 불가 |
| context·MoE | 고정 텍스트 context 한도로 환산 불가 / 전문가 없음 |

[config](https://huggingface.co/facebook/data2vec-audio-base-960h/blob/32331f3123e703528918aa688a9a38232d58c872/config.json). TDNN·xvector 필드가 있어도 architecture는 Data2VecAudioForCTC로, 화자 임베딩 모델로 취급하지 않는다.

전체 stride는 `5×2⁶=320`이다. 16kHz에서는 프레임 간격 `320÷16000=20ms`로 대략 초당 50프레임이 된다. 경계·kernel 때문에 정확한 출력 길이는 단순 나눗셈과 다르다. CTC는 프레임별 token 예측을 반복·blank 처리로 문자 전사로 바꾸며 autoregressive 텍스트 decoder와 다르다. [config](https://huggingface.co/facebook/data2vec-audio-base-960h/blob/32331f3123e703528918aa688a9a38232d58c872/config.json), [카드 decode 예제](https://huggingface.co/facebook/data2vec-audio-base-960h/blob/32331f3123e703528918aa688a9a38232d58c872/README.md)

## 단계별 학습 공개 범위

| 항목 | 공식 Base 사전학습 recipe / 후속 학습 |
|---|---|
| 데이터 | 카드: LibriSpeech 960시간 사전학습·미세조정 |
| 목적 | 가린 입력에서 전체 입력의 문맥 latent 표현 예측, 이후 CTC |
| 사전학습 update | 공개 YAML max_update 400,000 |
| epoch | 명시값 미공개 |
| batch budget | YAML max_tokens 3,800,000, world size 16 |
| crop | max_sample_size 320,000, min_sample_size 32,000 |
| optimizer | Adam, β=(0.9,0.98), eps 1e-6, weight decay 0.01 |
| LR·scheduler | 5e-4, tri_stage ratio [0.03,0.9,0.07] |
| teacher | EMA decay 0.999→0.9999, anneal_end_step 30,000, top 8층 평균 target |
| precision·장비 | YAML FP16, GPU 종류 확인 불가 |
| gradient accumulation | 실제 적용값 확인 불가 |
| CTC epoch·step·batch·LR·장비 | 해당 원 실행 상세 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 대화 후속 학습 적용 미공개 |

[고정 원본 YAML](https://raw.githubusercontent.com/facebookresearch/fairseq/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/examples/data2vec/config/audio/pretraining/base_librispeech.yaml), [카드](https://huggingface.co/facebook/data2vec-audio-base-960h/blob/32331f3123e703528918aa688a9a38232d58c872/README.md), [논문](https://arxiv.org/abs/2202.03555). YAML은 공개 재현 설정이며 HF revision의 전체 실행 로그가 아니다. max_tokens는 파형 sample 예산이고 문자 token 수가 아니다. 단계 비율에서 epoch를 추정하지 않았다.

teacher는 전체 입력의 문맥 표현을 만들고 student는 가린 입력으로 이를 맞힌다. 공식 recipe의 LayerDrop 0.05·mask_prob 0.65와 HF config 0.1·mask_time_prob 0.05는 단계·구현이 다른 설정이므로 같은 값으로 합치지 않았다. 배포 config float32를 원 학습 precision으로도 읽지 않는다. [원 YAML](https://raw.githubusercontent.com/facebookresearch/fairseq/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/examples/data2vec/config/audio/pretraining/base_librispeech.yaml), [HF config](https://huggingface.co/facebook/data2vec-audio-base-960h/blob/32331f3123e703528918aa688a9a38232d58c872/config.json)

## 평가와 활용

카드의 LibriSpeech **test clean WER 2.77%, other 7.08%**는 greedy argmax·CTC decode 예제의 개발 측 보고값이다. 언어 모델을 추가한 beam decoding과 구분해야 하며 실측하지 않았다. WER는 낮을수록 좋고 소음·발화 조건이 다른 두 split을 단순 성능 향상폭으로 비교하지 않는다. 카드 평가 예제에는 오타·device 처리 문제도 있어 그대로 실행 성공을 확인한 코드라고 주장하지 않는다. [카드 평가](https://huggingface.co/facebook/data2vec-audio-base-960h/blob/32331f3123e703528918aa688a9a38232d58c872/README.md)

기존 [HuBERT-base](../11/2026-11-21-hubert-base-ls960.md)는 군집 label 예측의 사전학습본이고 오늘은 문맥 latent 자기증류 후 CTC까지 학습한 전사 모델이다. encoder 층수가 같아도 목적·head가 다르다. 분석상 영어 낭독 음성 인식의 기준점에 적합하나 한국어·잡음·방언·전문어는 별도 평가해야 한다. 속도·VRAM·사용자 음성 정확도는 실측하지 않았다.
