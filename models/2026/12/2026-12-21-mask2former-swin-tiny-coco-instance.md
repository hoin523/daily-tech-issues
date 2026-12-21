# Mask2Former Swin Tiny COCO: 예측 마스크 안으로 주의를 제한하는 분할 모델

조사일: 2026-12-21 (Asia/Seoul)

## 식별과 선정

| 항목 | 확인 내용 | 근거 |
|---|---|---|
| 모델·조직 | `facebook/mask2former-swin-tiny-coco-instance` / Meta Research | [카드](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md) |
| revision | `22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6` | [API](https://huggingface.co/api/models/facebook/mask2former-swin-tiny-coco-instance) |
| 기반·용도 | Swin Tiny backbone, COCO instance segmentation | [카드](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md) |
| 발표일 | 논문 최초 공개 2021-12-02; 이 HF 모델의 최초 배포일 확인 불가 | [논문](https://arxiv.org/abs/2112.01527) |
| 라이선스 | HF 메타데이터 `other`; 체크포인트의 구체적 이용 조건 대응 확인 불가 | [카드](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md) |
| 관심 지표 | 다운로드 142,656회(최근 한 달), 좋아요 19개(누적), 조사일 확인 | [API](https://huggingface.co/api/models/facebook/mask2former-swin-tiny-coco-instance) |

trending 순위는 확인 불가다. 인기 수치를 성능 증거로 쓰지 않는다. 기존 models·issues 80개 기록을 읽어 동일 모델·revision과 실질적인 미러·양자화 분석이 없음을 확인했다. 기존 Swin 이미지 분류와 달리 pixel decoder와 mask decoder가 추가된 별도 분할 모델이다. 전날 text-to-text 모델에 이어 instance segmentation을 골랐다.

## 구성과 동작

| 요소 | 확인 값 |
|---|---|
| 전체 아키텍처 | `Mask2FormerForUniversalSegmentation`; 이 가중치는 COCO instance용 |
| Swin backbone | depths [2,2,6,2], 초기 채널 96, heads [3,6,12,24], window 7 |
| backbone 파생 폭 | 96·192·384·768; 단계별 채널 2배 가정, head dimension 계산값 모두 32 |
| pixel decoder | feature·mask 차원 256, deformable encoder 6층, FFN 1,024 |
| mask Transformer | hidden 256, heads 8, FFN 2,048; head dimension 계산값 256÷8=32 |
| query 수 | 100; 물체 수를 항상 100개로 고정한다는 의미는 아님 |
| decoder 깊이 | HF decoder_layers=10; 공식 설정 주석은 실제 decoder 9층과 초기 query loss를 합친 계수라고 명시 |
| 공간 stride | feature [4,8,16,32], common stride 4 |
| loss 관련 | class 2, mask 5, dice 5, no-object 0.1, auxiliary loss 사용 |
| 총·활성 파라미터 | 정확한 HF 텐서 총수 확인 불가; MoE 없음 |
| precision | config float32; 학습 AMP 여부와 별개 |

출처: [고정 config](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/config.json), [공식 구조 YAML](https://github.com/facebookresearch/Mask2Former/blob/9b0651c6c1d5b3af2e6da0589b719c514ec0d69a/configs/coco/instance-segmentation/maskformer2_R50_bs16_50ep.yaml), [Swin override](https://github.com/facebookresearch/Mask2Former/blob/9b0651c6c1d5b3af2e6da0589b719c514ec0d69a/configs/coco/instance-segmentation/swin/maskformer2_swin_tiny_bs16_50ep.yaml). backbone 하위 설정의 ImageNet 라벨은 상속된 metadata이며 최종 COCO 출력 라벨과 혼동하면 안 된다.

backbone이 여러 해상도의 특징을 만들고 pixel decoder가 이를 결합한다. 학습 가능한 query는 각자 물체 후보의 범주와 마스크를 예측한다. 다음 cross-attention에서는 이전에 예측한 마스크 영역 안의 특징에 집중하도록 범위를 제한한다. 이 masked attention은 언어 모델의 미래 토큰 causal mask와 목적이 다르다. [카드](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md), [논문](https://arxiv.org/abs/2112.01527)

같은 종류의 고양이가 두 마리면 서로 다른 instance 마스크로 구분하는 것이 목표다. “universal”은 구조가 여러 segmentation 작업에 적용될 수 있다는 뜻이며, 이 COCO instance 가중치 하나가 모든 semantic·panoptic 데이터셋에서 같은 품질을 제공한다는 뜻은 아니다. [의도된 용도](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md)

## 공개 학습 레시피

공식 Tiny YAML은 R50 이름의 공통 mask 설정과 Base-COCO 설정을 상속하고 backbone을 Swin으로 교체한다. 아래는 그 상속을 따라 읽은 공개 레시피이며 HF 변환 가중치의 실제 실행 로그가 아니다.

| 항목 | 확인 내용 |
|---|---|
| 초기 가중치 | `swin_tiny_patch4_window7_224.pkl`; 초기 이미지 학습의 실제 epoch·token 소비량 확인 불가 |
| 지도 데이터 | coco_2017_train, 평가 coco_2017_val; 실행에서 소비한 이미지 수 확인 불가 |
| epoch·step | 파일명 50ep, MAX_ITER 368,750; 완료 epoch·step 로그 확인 불가 |
| batch·누적 | IMS_PER_BATCH 16; gradient accumulation 확인 불가 |
| optimizer·LR | AdamW, LR 0.0001, backbone multiplier 0.1, weight decay 0.05 |
| schedule | STEPS [327778,355092], warmup iters 10·factor 1.0; 정확한 실행 scheduler 선택은 확인 불가 |
| precision·hardware | AMP enabled=True; 실제 precision 형식·GPU 기종·대수 확인 불가 |
| 입력 증강 | image size 1024, scale 0.1–2.0, RGB, coco_instance_lsj |
| loss sampling | 12,544 points, oversample ratio 3, importance sample ratio 0.75 |
| SFT·DPO·RL·LoRA | 해당 후속 단계 설명 미공개 |

출처: [Tiny YAML](https://github.com/facebookresearch/Mask2Former/blob/9b0651c6c1d5b3af2e6da0589b719c514ec0d69a/configs/coco/instance-segmentation/swin/maskformer2_swin_tiny_bs16_50ep.yaml), [공통 mask 설정](https://github.com/facebookresearch/Mask2Former/blob/9b0651c6c1d5b3af2e6da0589b719c514ec0d69a/configs/coco/instance-segmentation/maskformer2_R50_bs16_50ep.yaml), [Base 설정](https://github.com/facebookresearch/Mask2Former/blob/9b0651c6c1d5b3af2e6da0589b719c514ec0d69a/configs/coco/instance-segmentation/Base-COCO-InstanceSegmentation.yaml). 10이라는 decoder 설정, 12,544 loss point 수, 368,750 optimizer iteration을 서로 대신 해석하지 않는다. 입력 해상도와 query 수로 epoch를 추정하지 않는다.

## 평가·활용·한계

카드에는 이 Tiny COCO instance revision에 연결된 정량 평가표가 없다. 논문 초록의 COCO instance AP 50.1을 이 작은 체크포인트의 점수로 옮기지 않았으며 정확한 AP는 확인 불가다. 또한 mask AP·box AP·semantic mIoU·panoptic PQ는 다른 평가 지표이므로 직접 비교하지 않는다. 이번 조사에서 가중치 평가를 재현하지 않았다. [카드](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md), [논문](https://arxiv.org/abs/2112.01527)

COCO 범주의 물체를 픽셀 단위로 나누는 실험에 활용할 수 있다. 원 logits에 post_process_instance_segmentation을 적용하고 원 이미지 크기를 전달해야 해석 가능한 결과를 얻는다. 카드는 class logits 예제 주석에서 클래스 축을 생략했으므로 실제 출력 tensor shape를 확인해야 한다. query 수만 보고 범주 차원이 없다고 해석하지 않는다. [공식 사용 예제](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md)

작은 물체·가림·새 도메인에 대한 품질은 별도 검증이 필요하다. 이 모델이 텍스트 지시로 임의의 범주를 찾아주는 open-vocabulary 모델이라고 가정하지 않는다. 가중치를 내려받거나 추론하지 않았으며 속도·VRAM은 실측하지 않았다. [체크포인트 목적](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md)

[기존 SegFormer](../11/2026-11-30-segformer-b0-ade.md)는 ADE semantic segmentation, [SAM](../11/2026-11-11-sam-vit-base.md)은 prompt 기반 마스크 생성으로 목적이 다르다. 이 모델은 학습된 물체 query와 COCO 범주를 사용하므로 동일 지표·데이터 없이 우열을 단정하지 않는다. [Mask2Former 설명](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance/blob/22c4a2f15dc88149b8b8d9f4d42c54431fbd66f6/README.md)
