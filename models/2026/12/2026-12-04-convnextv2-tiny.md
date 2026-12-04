# ConvNeXt V2 Tiny: 18개 잔차 블록·GRN과 masked autoencoder 학습

조사일: 2026-12-04 (한국 시간). 공개 자료 분석이며 가중치 다운로드·추론·학습은 수행하지 않았다.

## 선정·식별

Hub API에서 최근 한 달 다운로드 **28,231회**, 누적 좋아요 **6개**를 확인했다. 사용 관심도이며 성능 증거는 아니다. 영어 encoder에서 이미지 분류로 전환했다. 기존 models·issues 63개 기록 전체를 읽고 동일 모델·revision·미러·양자화 분석이 없음을 확인했다. 기존 ConvNeXt v1과 비교할 실질적인 구조·학습 변경이 있다. [API](https://huggingface.co/api/models/facebook/convnextv2-tiny-1k-224)

| 항목 | 값 |
|---|---|
| ID / 개발 | `facebook/convnextv2-tiny-1k-224` / Meta·공동 연구진 |
| revision | `f4db009e63145e02b3c075aa64d90ce41bcca4b1` |
| 기반·용도 | FCMAE 사전학습 ConvNeXt V2 Tiny, ImageNet-1k 분류 미세조정 |
| 발표 / 조사 | 논문 2023-01-02 / 조사 2026-12-04. HF 최초 배포일 확인 불가 |
| 라이선스 | HF 카드 Apache-2.0 |

[카드](https://huggingface.co/facebook/convnextv2-tiny-1k-224/blob/f4db009e63145e02b3c075aa64d90ce41bcca4b1/README.md), [논문](https://arxiv.org/abs/2301.00808). 카드는 HF 팀 작성본이다.

## 구조

| 항목 | 확인값 |
|---|---|
| 유형 | Dense CNN, 4개 stage |
| block 수 | [3,3,9,3], 합계 18개 잔차 block |
| 채널 | [96,192,384,768] |
| 입력·stem | RGB 224×224, kernel·stride 4 |
| block | 7×7 depthwise conv → LayerNorm → 채널 4배 확장 → GELU → GRN → 채널 축소 → 잔차 연결 |
| 중간 채널 | [384,768,1536,3072]: 각 stage 채널×4 계산값 |
| 다운샘플 | stage 사이 kernel·stride 2 |
| 출력 | global average pooling·1,000-class head |
| HF LayerNorm epsilon / drop path | 1e-12 / 0.0 |
| 총·trainable 파라미터 | 해당 revision 정확한 수 확인 불가, 직접 집계 안 함 |
| head·KV·RoPE·MoE | 해당 없음 |

[고정 config](https://huggingface.co/facebook/convnextv2-tiny-1k-224/blob/f4db009e63145e02b3c075aa64d90ce41bcca4b1/config.json), [공식 모델 코드](https://raw.githubusercontent.com/facebookresearch/ConvNeXt-V2/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2.py). 입력 224와 stride를 가정하면 특징 지도는 56²→28²→14²→7²이다. 이는 계산값이며 실행 측정이 아니다.

GRN은 공간 전체에서 채널별 반응 크기를 계산하고 채널 간 상대 크기로 정규화한다. attention head로 토큰 관계를 계산하는 방식과 다르다. FCMAE는 가린 이미지 정보를 복원하는 사전학습 방식이며 배포 분류기에 이미지 생성 decoder가 필요하다는 뜻은 아니다. [논문](https://arxiv.org/abs/2301.00808), [구조 코드](https://raw.githubusercontent.com/facebookresearch/ConvNeXt-V2/2553895753323c6fe0b2bf390683f5ea358a42b9/models/convnextv2.py)

## 학습 공개 범위

| 항목 | 확인 내용 |
|---|---|
| 사전학습 | FCMAE. 공식 문서의 Base 예제는 1,600 epoch이나 Tiny 실제 이력으로 옮기지 않음 |
| Tiny 후속 학습 | ImageNet-1k, 공개 multi-node recipe 300 epoch |
| batch | 장치별 32, 4 node×8 GPU. 누적이 없다는 가정이면 전역 1,024장: recipe 계산 |
| accumulation·step | 해당 Tiny 최종 실행의 누적·총 update 수 확인 불가 |
| LR·warm-up | recipe blr 8e-4, warm-up 40 epoch. blr을 scaling 후 실제 LR와 동일시하지 않음 |
| 규제 | weight decay 0.05, drop_path 0.2, mixup 0.8, cutmix 1.0, smoothing 0.1 |
| optimizer·scheduler | 실제 Tiny 원 실행의 상세 알고리즘·곡선 확인 불가 |
| precision·장비 | recipe use_amp true, GPU 종류 확인 불가. HF 배포 config float32 |
| 데이터·토큰 소비량 | 정확한 원 실행 소비량 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 언어 모델 후속 단계 미공개 |

[고정 공식 학습 안내](https://raw.githubusercontent.com/facebookresearch/ConvNeXt-V2/2553895753323c6fe0b2bf390683f5ea358a42b9/TRAINING.md), [HF config](https://huggingface.co/facebook/convnextv2-tiny-1k-224/blob/f4db009e63145e02b3c075aa64d90ce41bcca4b1/config.json). recipe와 실제 HF revision의 실행 로그는 구분했다. 원 코드 LayerNorm epsilon 1e-6과 HF config 1e-12, 학습 recipe drop_path 0.2와 HF 0.0도 같다고 합치지 않았다. 18 block은 18 epoch가 아니다.

## 평가·비교·활용

확인한 카드에는 이 HF revision의 고정 평가 split·metric·결과표가 없다. 논문 다른 크기의 정확도를 Tiny 점수로 옮기지 않았다. ImageNet 분류 정확도, COCO detection, ADE20K segmentation은 task·head·후속 학습이 다른 평가다. 오늘 revision의 재현 점수·속도·VRAM은 확인 불가로 남긴다. [카드](https://huggingface.co/facebook/convnextv2-tiny-1k-224/blob/f4db009e63145e02b3c075aa64d90ce41bcca4b1/README.md), [논문](https://arxiv.org/abs/2301.00808)

기존 [ConvNeXt-Tiny v1](../11/2026-11-13-convnext-tiny-224.md)과 stage 깊이·채널은 같아도 오늘 V2는 GRN과 FCMAE 조합이 핵심 변경이다. 같은 모델을 이름만 바꿔 재기록한 것이 아니다. 분석상 이미지 분류·전이 학습의 기준 encoder로 활용할 수 있으나 새 범주·도메인은 별도 학습·평가가 필요하다. 사용자 이미지 정확도와 실행 성능은 실측하지 않았다.
