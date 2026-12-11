# SpeechBrain ECAPA-TDNN: 말의 내용 대신 화자를 나타내는 192차원 벡터

조사일: 2026-12-11 (Asia/Seoul)

## 선정과 모델 식별

| 항목 | 확인 내용 | 출처 |
|---|---|---|
| 모델 ID / 조직 | `speechbrain/spkrec-ecapa-voxceleb` / SpeechBrain | [카드](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md) |
| 고정 revision | `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` | [API](https://huggingface.co/api/models/speechbrain/spkrec-ecapa-voxceleb) |
| 용도 / 기반 | ECAPA-TDNN 화자 임베딩 추출·화자 검증; 별도 기반 체크포인트 ID는 확인 불가 | [카드](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md) |
| 발표일 | 원 구조 논문 2020-05-14; HF 저장소 생성 2022-03-02 UTC. 카드의 release 문자열 `05-03-21`은 날짜 해석을 확정하지 않음 | [논문](https://arxiv.org/abs/2005.07143), [API](https://huggingface.co/api/models/speechbrain/spkrec-ecapa-voxceleb) |
| 라이선스 | Apache-2.0 (모델 카드 기준) | [카드](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md) |
| 인기 지표 | 조사 시 다운로드 2,999,768회(최근 한 달), 좋아요 366개(누적) | [API](https://huggingface.co/api/models/speechbrain/spkrec-ecapa-voxceleb) |

현재 공개 다운로드·좋아요를 선정 근거로 사용했으며 trending 순위를 확인했다고 주장하지 않는다. 이 수치는 정확도 증거가 아니다. 기존 models와 issues 전체 70개 기록을 읽고 동일 모델·revision 및 실질적으로 같은 미러·양자화 분석이 없음을 확인했다. 전날 영상 인식에 이어 음성 화자 표현으로 분야와 개발 조직을 바꿨다.

## 실제 구성

이 저장소의 [config.json](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/config.json)은 `SpeakerRecognition` 인터페이스만 지정한다. 구조의 직접 근거는 [hyperparams.yaml](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/hyperparams.yaml)이며, 코드 기본값은 카드가 지정한 SpeechBrain `aa018540`의 [공식 구현](https://github.com/speechbrain/speechbrain/blob/aa0185408025e80f6c748d2c7af7fa96958c2231/speechbrain/lobes/models/ECAPA_TDNN.py)에서 구분해 확인했다.

| 항목 | 값·의미 |
|---|---|
| 입력 | 카드 기준 16 kHz 단일 채널 녹음; 80차원 Fbank |
| 정규화 | 발화별 평균 정규화, `std_norm=False`; 임베딩용 global 평균 정규화 모듈도 제공 |
| 주요 경로 | 초기 TDNN → SE-Res2Net 블록 3개 → 다층 특징 집계 → attentive statistics pooling → 선형 투영 |
| 채널 설정 | [1024, 1024, 1024, 1024, 3072] |
| 커널 / dilation | [5,3,3,3,1] / [1,2,3,4,1]; 중첩 모듈 전체를 단순히 5개 레이어로 세면 안 됨 |
| Res2Net / SE | 해당 코드 기본 scale 8, SE bottleneck 128; HF YAML은 이 인자를 생략 |
| pooling attention | attention_channels 128; 코드 기본 global_context=True |
| 임베딩 / 학습 분류 헤드 | 192차원 / 7,205개 화자 클래스 |
| 총·활성 파라미터 | 정확한 체크포인트별 수는 확인 불가; MoE 라우팅 없음 |
| LLM 구조 항목 | Transformer attention heads·KV heads·head dimension·RoPE는 해당 없음; 최대 입력 길이는 확인 불가 |

출처: [HF 구성](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/hyperparams.yaml), [코드](https://github.com/speechbrain/speechbrain/blob/aa0185408025e80f6c748d2c7af7fa96958c2231/speechbrain/lobes/models/ECAPA_TDNN.py), [입력 형식 설명](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md). 코드 기본값이 모든 후대 라이브러리 버전에서 같다고 가정하지 않는다.

작동 원리는 “시간마다 나타나는 목소리 특징을 모아 한 사람의 요약 벡터를 만든다”는 것이다. 서로 다른 dilation의 합성곱은 여러 시간 범위의 패턴을 본다. Res2Net은 채널을 나눠 단계적으로 결합하고, SE는 녹음 전체에서 얻은 정보로 채널의 중요도를 조절한다. 여러 블록의 특징을 모은 뒤 pooling이 채널별로 중요한 프레임에 가중치를 주어 평균과 표준편차를 구하고 192차원으로 투영한다. 이 attention은 Transformer의 다중 head self-attention과 다른 통계 집계 장치다. [공식 구현](https://github.com/speechbrain/speechbrain/blob/aa0185408025e80f6c748d2c7af7fa96958c2231/speechbrain/lobes/models/ECAPA_TDNN.py), [구조 논문](https://arxiv.org/abs/2005.07143)

두 녹음의 벡터가 비슷한 방향을 가리키는지 cosine 점수로 비교해 동일 화자 여부를 판단한다. 학습의 7,205개 클래스와 추론의 두 녹음 비교는 다른 절차이므로, 반드시 등록된 7,205명만 검증할 수 있다는 의미는 아니다. [카드](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md), [분류기 코드](https://github.com/speechbrain/speechbrain/blob/aa0185408025e80f6c748d2c7af7fa96958c2231/speechbrain/lobes/models/ECAPA_TDNN.py)

## 학습 단계와 공개 범위

카드는 VoxCeleb1+VoxCeleb2 학습 자료와 SpeechBrain 코드 `aa018540`을 명시한다. 카드의 현재 안내 경로는 그 revision에서 존재하지 않아, 같은 revision 트리의 `SpeakerRec/train/hparams/train_ecapa_tdnn.yaml`을 찾아 확인했다. 아래는 그 공개 레시피 값이며 HF 체크포인트의 실제 실행 로그를 검증한 값은 아니다. [카드](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md), [고정 학습 YAML](https://github.com/speechbrain/speechbrain/blob/aa0185408025e80f6c748d2c7af7fa96958c2231/recipes/VoxCeleb/SpeakerRec/train/hparams/train_ecapa_tdnn.yaml)

| 항목 | 공개 설정·확인 한계 |
|---|---|
| 학습 단계 | 화자 라벨 지도 학습; 별도 사전학습 체크포인트 이력 확인 불가 |
| 데이터 규모 | VoxCeleb1+2, 분류 출력 7,205명; 실제 소비 발화 수·총 시간 확인 불가 |
| epoch / optimizer step | `number_of_epochs=10`; 실제 완료 epoch·총 optimizer step 확인 불가 |
| batch / gradient accumulation | dataloader batch 32; 누적 횟수 확인 불가. `concat_augment=True`이므로 이것을 유효 최종 batch와 동일시하지 않음 |
| 입력 crop | 16 kHz, random chunk 3초 |
| loss | 레시피는 AdditiveAngularMargin, margin 0.2, scale 30; 카드는 넓게 Additive Margin Softmax라고 설명 |
| optimizer | Adam, lr 0.001, weight decay 0.000002 |
| scheduler | CyclicLRScheduler, base_lr 0.00000001, max_lr 0.001, step_size 65,000 |
| 증강 | waveform drop, 속도 [95,100,105], 잔향·잡음 및 결합; OpenRIR 관련 설정 |
| precision / 하드웨어 | 실제 학습 precision·GPU 기종·대수 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 후속 단계 설명 미공개; 수행했다고 추정하지 않음 |

출처: [학습 레시피](https://github.com/speechbrain/speechbrain/blob/aa0185408025e80f6c748d2c7af7fa96958c2231/recipes/VoxCeleb/SpeakerRec/train/hparams/train_ecapa_tdnn.yaml). `step_size=65000`은 scheduler 인자이지 총 학습 step이나 epoch가 아니다. 3초 crop도 추론 최대 길이라는 뜻이 아니다. 증강된 신호를 결합하므로 데이터셋 크기와 batch만으로 실제 optimizer step을 역산하지 않았다.

## 평가·비교·실용적 제약

카드 보고치는 **VoxCeleb1-test (Cleaned) EER 0.80%**다. EER은 false acceptance와 false rejection 비율이 같아지는 지점의 오류율이며 일반적인 화자 분류 accuracy와 다르다. 이번 조사에서 재측정하지 않았다. 카드가 이 표에 점수 정규화·threshold·crop 조건을 모두 붙여 놓지는 않아 다른 모델과 엄밀한 동일 조건 비교는 확인 불가다. 원 ECAPA 논문의 수치를 이 SpeechBrain 가중치의 실측으로 대체하지 않았다. [평가표](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md), [논문](https://arxiv.org/abs/2005.07143)

[공식 verification 설정](https://github.com/speechbrain/speechbrain/blob/aa0185408025e80f6c748d2c7af7fa96958c2231/recipes/VoxCeleb/SpeakerRec/train/hparams/verification_ecapa.yaml)에는 s-norm과 cohort 설정이 있지만, 이것이 카드의 0.80%를 낸 정확한 실행 설정이라고 확정할 수 없다. 이 파일은 VoxCeleb1-E/H 목록이 VoxCeleb1 학습 영역에서 만들어지므로 해당 평가에서는 VoxCeleb1 자료를 학습에 쓰면 안 된다는 점도 명시한다. cleaned 기본 test 결과를 E/H 성능으로 일반화하지 않는다.

화자 등록 음성과 새 음성의 유사도 검색, 화자별 묶기 시스템의 임베딩 부품에 활용할 수 있다. 화자 분할·구간 검출·클러스터링 전체 파이프라인이 이 체크포인트에 들어 있는 것은 아니다. 다른 언어·채널·잡음에서의 성능은 따로 검증해야 하며, 카드도 타 데이터셋의 성능을 보증하지 않는다. `encode_batch`에는 올바른 샘플레이트와 채널의 입력을 직접 준비해야 한다. 속도와 VRAM은 실측하지 않았다. [사용법·한계](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md)

[기존 data2vec 음성 인식 모델](2026-12-06-data2vec-audio-base-960h.md)은 음성을 문자로 바꾸는 목적이고, 이 모델은 화자의 특성을 벡터로 표현한다. [E5 텍스트 임베딩](2026-12-09-e5-small-v2.md)과도 입력과 학습 목표가 달라 차원 수나 cosine 점수만으로 품질을 비교할 수 없다. ECAPA의 구조적 특징은 합성곱 기반 시간 처리와 채널별 통계 pooling의 결합이다. [모델 카드](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/blob/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286/README.md), [구현](https://github.com/speechbrain/speechbrain/blob/aa0185408025e80f6c748d2c7af7fa96958c2231/speechbrain/lobes/models/ECAPA_TDNN.py)
