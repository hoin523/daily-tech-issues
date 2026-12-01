# OPUS-MT en-de: 6층 encoder·6층 decoder로 영어를 독일어로 번역하기

조사일: 2026-12-01 (한국 시간). 가중치 다운로드·추론·학습 없이 공개 자료를 분석했다.

## 선정과 식별

Hub API에서 최근 한 달 다운로드 **299,924회**, 누적 좋아요 **49개**를 확인했다. 사용 관심도이며 성능이나 실제 사용자 수의 증거는 아니다. NVIDIA 이미지 분할에서 Helsinki 대학 번역 모델로 조직·분야를 바꿨다. 기존 models·issues 60개 기록 전체를 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. [API](https://huggingface.co/api/models/Helsinki-NLP/opus-mt-en-de)

| 항목 | 내용 |
|---|---|
| ID / 개발 | `Helsinki-NLP/opus-mt-en-de` / University of Helsinki Language Technology Research Group |
| revision | `6183067f769a302e3861815543b9f312c71b0ca4` |
| 기반·용도 | Marian Transformer, OPUS 영어→독일어 지도 번역 |
| 날짜 | 카드 원본 archive 표기 2020-02-26. 정확한 HF 최초 공개일 확인 불가 / 조사 2026-12-01 |
| 라이선스 | CC BY 4.0 |

[고정 카드](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/6183067f769a302e3861815543b9f312c71b0ca4/README.md), [관련 OPUS-MT 논문](https://aclanthology.org/2020.eamt-1.61/). 프로젝트 논문은 2020년 11월 발표로 모델 archive 날짜와 다르다.

## 구조

| 항목 | 확인값 |
|---|---|
| 유형 | Dense encoder-decoder, MarianMTModel |
| encoder / decoder | 각각 6층, 합계 12개 Transformer layer |
| hidden / FFN | 512 / 양쪽 2,048, Swish |
| attention / KV heads | 양쪽 표준 MHA 8개, KV도 8개 |
| head dimension | `512÷8=64`: 계산값 |
| 위치 | static sinusoidal embedding, 최대 position 512 |
| 어휘 | 58,101 |
| dropout | hidden 0.1, attention·activation 0.0, LayerDrop 0.0 |
| 생성 기본값 | beam 4, max_length 512 |
| 특수 토큰 | eos 0, pad·decoder_start 58,100 |
| 총·활성 파라미터 | 해당 revision의 정확한 trainable 계수 확인 불가. MoE 전문가 해당 없음 |

[config](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/6183067f769a302e3861815543b9f312c71b0ca4/config.json), [공식 Marian 라이브러리 구현](https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/models/marian/modeling_marian.py). config의 num_hidden_layers 6만 보고 전체를 6층이라고 읽지 않는다. `_num_labels=3`도 번역이 세 범주 분류라는 뜻이 아니다.

encoder는 영어 원문 전체를 읽고 decoder는 이전 독일어 출력과 encoder 표현에 attention을 적용한다. 언어 순서를 바꾸면 반대 방향 번역 모델이 되는 것이 아니다. static 위치 임베딩은 학습 가능한 위치 테이블이나 RoPE와 구분한다. [카드](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/6183067f769a302e3861815543b9f312c71b0ca4/README.md), [Marian 구현](https://github.com/huggingface/transformers/blob/v4.45.2/src/transformers/models/marian/modeling_marian.py)

## 학습 공개 범위

| 항목 | 확인 범위 |
|---|---|
| 데이터·전처리 | OPUS, normalization + SentencePiece |
| 학습 목적 | 영어·독일어 번역 쌍에 대한 지도 seq2seq 학습 |
| 독립적인 대규모 LM 사전학습 기반 | 이 체크포인트에 해당하는 정보 확인 불가 |
| epoch / optimizer step | 정확한 원 실행값 확인 불가 |
| 데이터·토큰 수 | 원 archive와 대응하는 정확한 소비량 확인 불가 |
| batch / gradient accumulation | 원 실행값 확인 불가 |
| LR·scheduler·optimizer | 원 실행 설정 확인 불가 |
| precision·하드웨어 | 실제 학습 precision·장비 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 후속 단계 적용 미공개. 번역 지도 학습을 대화 SFT와 혼용하지 않음 |

[고정 카드](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/6183067f769a302e3861815543b9f312c71b0ca4/README.md), [공식 모델 기록](https://github.com/Helsinki-NLP/OPUS-MT-train/blob/master/models/en-de/README.md). 공식 기록에는 여러 날짜의 모델이 함께 있으므로 다른 archive의 학습·평가값을 혼합하지 않는다. 여기서는 접근한 자료만으로 완전한 학습 재현 recipe를 확인하지 못했다.

beam 4는 탐색 후보 수이고 max_length 512는 생성 길이 한도다. 둘 다 epoch나 optimizer update가 아니며 6층 구조에서도 epoch를 추정할 수 없다. [config](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/6183067f769a302e3861815543b9f312c71b0ca4/config.json)

## 평가와 사용 한계

고정 카드의 2020-02-26 archive 연결 평가에서 newstest2019-ende.en.de는 BLEU **40.9**, chr-F **0.654**다. Tatoeba.en.de는 BLEU **47.3**, chr-F **0.664**다. 서로 다른 testset의 수치이므로 성능 향상폭으로 빼서 비교하지 않는다. BLEU와 chr-F는 단위·정의도 다르며 확률이나 사람 평가 정확도가 아니다. [고정 평가 표](https://huggingface.co/Helsinki-NLP/opus-mt-en-de/blob/6183067f769a302e3861815543b9f312c71b0ca4/README.md)

원 공식 기록에 다른 날짜 모델도 있으므로 HF 카드에 대응하는 날짜를 확인해야 한다. tokenizer·평가 도구 버전·정규화·beam 등 조건이 고정되지 않은 최신 모델과의 직접 우열은 주장하지 않는다. 이번에 해당 revision의 번역을 재평가하지 않았다.

기존 [BART-large-CNN](../11/2026-11-19-bart-large-cnn.md)은 영어 요약용 12+12층이고 오늘은 영어→독일어 번역용 6+6층이다. encoder-decoder라는 공통점만으로 학습 목표나 입출력을 동일시하지 않는다. 분석상 영어·독일어 문장 번역의 기준 모델에 적합하나 장문·전문용어·숫자·고유명사는 별도 검증해야 한다. 한국어 번역이나 대화 지시 준수 기능은 이 모델의 용도가 아니다. 속도·VRAM·사용자 문서 품질은 실측하지 않았다.
