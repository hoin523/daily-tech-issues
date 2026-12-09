# TimeSformer Base K400: 영상의 공간과 시간을 나누어 보는 Transformer

조사일: 2026-12-10 (Asia/Seoul)

## 모델과 선정 근거

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 모델 ID / 개발 조직 | `facebook/timesformer-base-finetuned-k400` / Meta 연구진 | [모델 카드](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0/README.md) |
| 조사 revision | `8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0` | [HF API](https://huggingface.co/api/models/facebook/timesformer-base-finetuned-k400) |
| 용도 / 기반 | Kinetics-400의 400개 행동 분류, ViT 기반 TimeSformer | [카드](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0/README.md) |
| 발표일 | 논문 최초 공개 2021-02-09; 이 HF 체크포인트의 최초 배포일은 확인 불가 | [논문 이력](https://arxiv.org/abs/2102.05095) |
| 라이선스 | HF 카드 기준 CC-BY-NC-4.0 | [카드 메타데이터](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0/README.md) |
| 공개 관심 지표 | 조사 시 다운로드 10,016회(최근 한 달), 좋아요 44개(누적) | [HF API](https://huggingface.co/api/models/facebook/timesformer-base-finetuned-k400) |

다운로드·좋아요는 사용과 관심의 지표이며 정확도의 근거가 아니다. 기존 `models`와 `issues` 전체 69개 기록을 확인했고, 동일 모델·revision 및 실질적인 미러·양자화 변형의 구조 분석은 없었다. 최근 텍스트 임베딩 분석에 이어 영상 인식 분야를 선정했다.

## 구조와 실제 동작

아래 값은 [고정 revision config.json](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0/config.json)을 기준으로 한다. 위치 임베딩과 블록 동작은 [공식 구현](https://github.com/facebookresearch/TimeSformer/blob/a5ef29a7b7264baff199a30b3306ac27de901133/timesformer/models/vit.py)에서 교차 확인했다.

| 항목 | 값과 해석 |
|---|---|
| 유형 | `TimesformerForVideoClassification`, dense 영상 분류 모델 |
| 총·활성 파라미터 | 정확한 체크포인트 총수 확인 불가; MoE 라우팅은 적용되지 않음 |
| 입력 | RGB, 8프레임, 프레임당 224×224, 패치 16×16 |
| Transformer 블록 | 12개; 각 블록 안에서 시간 어텐션과 공간 어텐션을 분리 |
| hidden / FFN dimension | 768 / 3,072 |
| attention heads | 12; 별도 KV heads 구성값 없음 |
| head dimension | 계산값 768÷12=64; 균등한 head 분할 가정은 공식 구현과 일치 |
| 패치 수 | 계산값 (224÷16)²=196개/프레임, 196×8=1,568개/클립; 분류 토큰 제외 |
| 위치 정보 | 학습 가능한 공간 위치 임베딩과 시간 임베딩 |
| attention | `divided_space_time`, QKV bias 사용; causal 언어 생성 어텐션이 아님 |
| 활성화 / 정밀도 표기 | GELU, config의 `torch_dtype`는 float32; 실제 학습 정밀도 증거는 아님 |

쉽게 말하면, 먼저 같은 화면 위치가 여덟 프레임 동안 어떻게 바뀌었는지를 보고, 이어 각 프레임 안에서 서로 다른 위치의 관계를 본다. 예를 들어 손 주변 패치의 움직임과 사람·물체의 공간 관계를 함께 활용해 행동을 분류한다. 공식 코드에서는 시간 어텐션 결과를 잔차로 더한 뒤 프레임별 공간 어텐션과 FFN을 처리하며, 분류 토큰도 별도로 다룬다. 따라서 위의 1,568개 패치가 모든 단계에서 하나의 전역 어텐션 행렬을 구성한다고 해석하면 안 된다. [블록 구현](https://github.com/facebookresearch/TimeSformer/blob/a5ef29a7b7264baff199a30b3306ac27de901133/timesformer/models/vit.py)

8프레임은 입력 구성값이고 12는 블록 수다. 텍스트 context length나 학습 epoch에 해당하지 않는다. VAE·음성 인코더·언어 디코더는 이 체크포인트의 구성 요소가 아니다. [config](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0/config.json)

## 학습: 공개 레시피와 체크포인트 이력의 구분

공식 저장소의 [TimeSformer_divST_8x32_224.yaml](https://github.com/facebookresearch/TimeSformer/blob/a5ef29a7b7264baff199a30b3306ac27de901133/configs/Kinetics/TimeSformer_divST_8x32_224.yaml)은 구조가 대응하는 Kinetics 학습 레시피다. HF 체크포인트의 실제 실행 로그와 동일함을 확인한 것은 아니다.

| 단계·항목 | 공개 근거와 확인 범위 |
|---|---|
| 초기 이미지 사전학습 | ViT 기반이지만 이 HF 가중치에 사용한 초기 이미지 체크포인트·데이터와 학습 epoch/step은 확인 불가 |
| 영상 지도 학습 | 공식 레시피는 Kinetics, 400클래스, cross entropy; 카드도 Kinetics-400을 명시 |
| epoch / step / 데이터 규모 | 레시피 `MAX_EPOCH=15`; 실제 HF 실행 epoch·optimizer step·소비한 클립 수는 확인 불가 |
| batch / 누적 | 설정 `TRAIN.BATCH_SIZE=8`, `NUM_GPUS=8`, `NUM_SHARDS=1`; gradient accumulation과 실제 유효 batch는 확인 불가 |
| learning rate / scheduler | 기본 0.005, `steps_with_relative_lrs`; 경계 [0,11,14], 상대 배율 [1,0.1,0.01] |
| optimizer | SGD, momentum 0.9, weight decay 0.0001 |
| precision / 하드웨어 | 실제 학습 precision·GPU 기종 확인 불가; 레시피 GPU 수는 8 |
| 입력·증강 | 8프레임, 샘플링 간격 32, 학습 resize 범위 [256,320], crop 224 |
| 후속 SFT·DPO·RL·LoRA | 카드에 해당 단계의 공개 설명 없음(미공개); 수행 여부를 추정하지 않음 |

학습률의 단계별 계산값은 `0.005×[1,0.1,0.01]=[0.005,0.0005,0.00005]`다. 이는 공개 레시피를 해석한 값이며 실제 실행 로그가 아니다. 샘플링 간격 32는 원본 프레임을 고르는 간격이지 32fps나 32epoch가 아니다. 클립의 초 단위 길이는 원본 fps와 샘플링 처리에 의존한다. 레시피의 `MODEL.DROPOUT_RATE=0.5`와 HF config의 dropout 0도 각각의 설정으로 구분해야 한다. [학습 설정](https://github.com/facebookresearch/TimeSformer/blob/a5ef29a7b7264baff199a30b3306ac27de901133/configs/Kinetics/TimeSformer_divST_8x32_224.yaml), [HF config](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0/config.json)

## 평가와 활용 한계

논문은 공간·시간 어텐션 설계를 비교하고 Kinetics 등에서 영상 인식 결과를 보고한다. 그러나 모델 크기·프레임 수가 다른 논문 변형의 정확도를 이 HF revision의 검증 결과로 옮기지 않았다. 카드에는 이 revision에 연결된 정량 평가표가 없어 정확도는 확인 불가다. 공식 대응 레시피의 테스트 조건은 temporal view 1개와 spatial crop 3개이며, 이는 전체 논문의 모든 평가 조건과 같다는 뜻이 아니다. 카드의 무작위 입력 예제도 입출력 형식 설명에 해당한다. [논문](https://arxiv.org/abs/2102.05095), [테스트 설정](https://github.com/facebookresearch/TimeSformer/blob/a5ef29a7b7264baff199a30b3306ac27de901133/configs/Kinetics/TimeSformer_divST_8x32_224.yaml), [카드](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0/README.md)

짧은 영상 클립을 정해진 행동 범주로 분류하는 연구·비상업적 실험에 적합하다. 자유로운 영상 설명 생성, 객체 추적, 행동의 시작·종료 시각 검출은 별도 모델이나 학습이 필요하다. 비상업 라이선스와 Kinetics 범주에 맞춘 분류 헤드를 고려해야 하며, 한국어 사용자 영상이나 긴 영상에서의 품질은 별도 검증해야 한다. 속도·VRAM은 이번 조사에서 실측하지 않았다. [모델 카드](https://huggingface.co/facebook/timesformer-base-finetuned-k400/blob/8aaf40ea7d3d282dcb0a5dea01a198320d15d6c0/README.md)

[기존 ViT 분석](../10/2026-10-13-vit-base-patch16-224.md)이 단일 이미지 패치 관계를 다뤘다면 TimeSformer는 시간 축 관계를 추가한다. [CogVideoX 분석](../10/2026-10-22-cogvideox-2b.md)은 영상을 생성하는 모델이므로 행동 분류 정확도나 생성 품질을 한 지표로 직접 비교할 수 없다. TimeSformer의 실용적 차별점은 영상 생성 능력이 아니라 공간·시간 관계를 분리하는 인식 구조다. [공식 논문](https://arxiv.org/abs/2102.05095)

출처 검토 시 카드 서두의 저자 표기와 논문 저자 목록이 다름을 확인했다. 논문 저자는 Gedas Bertasius, Heng Wang, Lorenzo Torresani이며 저자 정보는 원문을 우선했다. [논문 원문 정보](https://arxiv.org/abs/2102.05095)
