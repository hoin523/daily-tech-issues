# MMS-TTS Korean: 한국어를 파형으로 합성하는 VITS

조사일: 2026-12-17 (Asia/Seoul)

## 모델과 선정

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 모델 / 개발 조직 | `facebook/mms-tts-kor` / Meta AI | [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md) |
| revision | `1b6491366d2ed6ea8e4e735607155d9f0110df29` | [API](https://huggingface.co/api/models/facebook/mms-tts-kor) |
| 기반·용도 | MMS의 언어별 VITS 한국어 음성 합성; 별도 기반 가중치 ID 확인 불가 | [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md) |
| 발표일 | MMS 논문 최초 공개 2023-05-22; HF 한국어 체크포인트 최초 배포일 확인 불가 | [논문](https://arxiv.org/abs/2305.13516) |
| 라이선스 | CC-BY-NC-4.0 | [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md) |
| 공개 인기 지표 | 다운로드 7,042회(최근 한 달), 좋아요 16개(누적), 조사일 확인 | [API](https://huggingface.co/api/models/facebook/mms-tts-kor) |

다운로드·좋아요는 공개 관심의 근거이며 성능 증거가 아니다. trending 순위는 확인 불가다. 기존 models·issues 76개 기록을 모두 읽고 동일 모델·revision 및 실질적으로 같은 미러·양자화 분석이 없음을 확인했다. 전날 이미지 분류에 이어 한국어 음성 합성을 선정했다.

## 실제 구성

구조 값은 [고정 config.json](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/config.json)에 근거한다. 모델 전체를 Transformer 6층만으로 설명할 수 없으며 duration·flow·파형 decoder가 함께 작동한다.

| 구성 요소 | 공개 값 |
|---|---|
| 아키텍처 | `VitsModel`, 조건부 VAE 기반 end-to-end TTS |
| text encoder | hidden 192, FFN 768, Transformer 6층, attention heads 2 |
| head dimension | 계산값 192÷2=96; 균등 head 분할 가정 |
| 위치·attention | text encoder의 window_size 4 설정; LLM context length와 동일한 값이 아님 |
| prior flow | 4 flows, flow_size 192, flow 내부 WaveNet layers 4 |
| posterior encoder | WaveNet layers 16, spectrogram bins 513 |
| duration predictor | stochastic 사용, filter channels 256, flows 4, flow bins 10 |
| waveform decoder | initial channels 512, upsample rates [8,8,2,2], kernels [16,16,4,4] |
| residual decoder | kernels [3,7,11], 각 dilation [1,3,5] |
| 출력·화자 | sampling rate 16,000 Hz, num_speakers 1, speaker embedding size 0 |
| 입력 vocabulary | 25; 한글 전체 문자 수를 의미하지 않음 |
| 총·활성 파라미터 | 정확한 체크포인트 총수 확인 불가; MoE 라우팅 없음 |
| precision·길이 | config float32; 실제 학습 precision·검증된 최대 입력 길이 확인 불가 |

출처: [config](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/config.json), [구성 설명](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md). head 수와 flow 수, duration predictor의 flow 수는 서로 다른 모듈의 값이다.

텍스트 encoder가 문자 표현을 만들면 duration predictor가 각 부분을 얼마나 길게 발음할지 정한다. 길이에 맞춰 늘린 표현과 latent 표현을 flow로 연결하고, HiFi-GAN 계열의 전치 합성곱 decoder가 파형을 만든다. 학습 시 posterior encoder는 실제 음성에서 latent를 얻어 텍스트 조건과 맞추는 역할을 한다. 추론에서는 텍스트와 확률적 샘플링으로 음성을 생성한다. [카드의 학습·추론 설명](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md)

upsample 배율의 곱은 계산값 8×8×2×2=256이다. 이는 decoder의 시간 축 확대 비율이지 출력 주파수 256Hz나 학습 step 수가 아니다. 출력 주파수는 별도 sampling_rate 16kHz다. config의 noise_scale 0.667, noise_scale_duration 0.8, speaking_rate 1.0은 합성 제어값이며 optimizer 설정이 아니다. [config](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/config.json)

한국어 입력은 카드가 지정한 **uroman 로마자 변환**을 먼저 적용해야 한다. 따라서 vocabulary 25는 이 전처리 이후의 입력 기호 체계와 함께 읽어야 한다. 공식 추론 코드에도 uroman 호출·문자 매핑·OOV 필터링이 있어, 전처리가 맞지 않으면 입력 문자가 누락될 수 있음을 확인할 수 있다. [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md), [공식 추론 코드](https://github.com/facebookresearch/fairseq/blob/3d262bb25690e4eb2e7d3c1309b1e9c406ca4b99/examples/mms/tts/infer.py)

## 학습 단계와 공개 범위

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 학습 방식 | 언어마다 별도 VITS, 변분 목적과 adversarial 학습의 결합 | [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md) |
| 데이터 | 논문 TTS는 MMS-lab의 음성·텍스트 쌍, 단일 녹음 선택 전략; 한국어의 최종 선택 녹음·총 시간·소비 token 수 확인 불가 | [논문 §7](https://arxiv.org/html/2305.13516v1#S7) |
| 학습 step·epoch | 논문 공통 TTS 설정 100K step; epoch와 해당 HF revision의 완료 로그 확인 불가 | [논문 §7.1](https://arxiv.org/html/2305.13516v1#S7) |
| batch·하드웨어 | 논문 설정 V100 GPU 8개, GPU당 batch 64; 한국어 체크포인트 개별 실행 로그 확인 불가 | [논문 §7.1](https://arxiv.org/html/2305.13516v1#S7) |
| gradient accumulation | 확인 불가 | [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md) |
| LR·scheduler·optimizer | 논문은 원 VITS LR schedule 채택을 설명; 한국어의 수치·optimizer 실행 설정 확인 불가 | [논문 §7.1](https://arxiv.org/html/2305.13516v1#S7) |
| precision | 실제 학습 precision 확인 불가 | [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md) |
| 후속 SFT·DPO·RL·LoRA | 해당 단계 설명 미공개; 별도 수행 여부를 추정하지 않음 | [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md) |

누적 없이 8개 GPU가 동시에 batch 64를 처리한다고 가정하면 global batch 계산값은 8×64=512다. 이 가정이 한국어 실제 실행에서 성립하는지 확인하지 못했다. MMS의 wav2vec 2.0 사전학습이나 ASR adapter 학습 설정을 이 VITS 합성 모델의 학습 단계로 옮기지 않았다. [논문의 작업별 구분](https://arxiv.org/html/2305.13516v1#S7)

## 평가·활용·제약

논문은 TTS에서 MCD, 합성 음성을 ASR로 읽은 오류율, 사람의 MOS 평가를 구분한다. MMS-lab 안과 FLEURS 등 다른 도메인의 조건도 다르다. 이 카드에는 한국어 revision에 고정된 MOS·MCD 정량표가 없어서 한국어 수치는 확인 불가다. 논문의 다국어 평균이나 MMS ASR의 한국어 CER를 이 합성 모델의 단독 품질로 제시하지 않았다. [논문 §7.3–7.6](https://arxiv.org/html/2305.13516v1#S7), [카드](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md)

한국어 텍스트 낭독 실험에 사용할 수 있지만 단일 화자 설정이며 임의의 화자 복제·대화 감정 제어가 검증된 모델은 아니다. 고유명사·숫자·혼합 언어는 입력 정규화와 발음 검증이 필요하다. 확률적 duration 등으로 출력이 달라질 수 있어 재현 실험에는 seed와 라이브러리·전처리 버전을 기록해야 한다. 비상업 라이선스를 고려해야 하며, 이번 조사에서는 음성을 생성하거나 속도·VRAM을 실측하지 않았다. [사용법·한계](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md)

[기존 SpeechT5 TTS](../10/2026-10-19-speecht5-tts.md)와 달리 이 배포 모델은 한국어별 VITS 구성이다. [SpeechT5 HiFi-GAN](../11/2026-11-14-speecht5-hifigan.md)이 vocoder 부품인 반면 여기에는 텍스트 encoder·duration·flow·decoder가 함께 있다. 구조와 역할의 비교이며 동일 문장·청취 평가 없이 자연스러움 순위를 매기지 않는다. [MMS 모델 설명](https://huggingface.co/facebook/mms-tts-kor/blob/1b6491366d2ed6ea8e4e735607155d9f0110df29/README.md)
