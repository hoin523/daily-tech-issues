# SegFormer-B0 ADE20K: 4단계 Transformer와 가벼운 MLP로 만드는 분할 지도

조사일: 2026-11-30 (한국 시간). 가중치 다운로드·추론·학습 없이 공개 구성과 학습 recipe를 분석했다.

## 선정과 식별

Hub API에서 최근 한 달 다운로드 **267,788회**, 누적 좋아요 **213개**를 확인했다. 인기 지표이며 성능·사용자 수의 증거는 아니다. Sentence Transformers 임베딩에서 NVIDIA 계열 이미지 분할로 분야·개발 조직을 바꿨다. 기존 models·issues 59개 기록 전체를 읽고 동일 모델·revision·미러·양자화의 분석이 없음을 확인했다. [API](https://huggingface.co/api/models/nvidia/segformer-b0-finetuned-ade-512-512)

| 항목 | 내용 |
|---|---|
| ID / 개발 | `nvidia/segformer-b0-finetuned-ade-512-512` / NVIDIA·공동 연구진 |
| revision | `489d5cd81a0b59fab9b7ea758d3548ebe99677da` |
| 기반 | ImageNet-1k 사전학습 MiT-B0 encoder + ADE20K semantic segmentation 미세조정 |
| 발표 / 조사 | 논문 v1 2021-05-31 / 조사 2026-11-30. HF 변환본 최초 공개일 확인 불가 |
| 라이선스 | 카드 other, 연결된 NVIDIA SegFormer 라이선스는 연구·평가 목적의 비상업 사용으로 제한 |

[고정 카드](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/489d5cd81a0b59fab9b7ea758d3548ebe99677da/README.md), [논문](https://arxiv.org/abs/2105.15203), [고정 라이선스](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/LICENSE). 카드는 원 연구팀 대신 HF 팀이 작성했다.

## 구조

| 항목 | 확인값 |
|---|---|
| 유형 | 계층형 Mix Transformer encoder + MLP decode head |
| stage / depth | 4단계, [2,2,2,2], 합계 8개 Transformer block |
| hidden channels | [32,64,160,256] |
| attention / KV heads | [1,2,5,8], 각 stage 표준 head 수. GQA가 아닌 공간 축소 attention |
| head dimension | 각 stage hidden÷heads = 32: 계산값 |
| spatial reduction ratio | [8,4,2,1] |
| patch kernel / stride | [7,3,3,3] / [4,2,2,2], 겹치는 patch embedding |
| FFN ratio / activation | 모두 4 / GELU |
| decoder hidden | 256 |
| 출력 범주 | ADE20K 150개 |
| dropout | hidden·attention 0.0, classifier 0.1, drop path 0.1 |
| 위치 인코딩 | 별도 positional encoding을 요구하지 않는 구조 |
| 총·활성 파라미터 | 이 HF revision의 정확한 수는 확인 불가. MoE 전문가 수 해당 없음 |

[고정 config](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/489d5cd81a0b59fab9b7ea758d3548ebe99677da/config.json), [공식 B0 설정](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/segformer/B0/segformer.b0.512x512.ade.160k.py), [논문](https://arxiv.org/abs/2105.15203). config의 image_size 224는 오늘 미세조정 crop 512를 부정하는 근거가 아니다.

앞 단계는 큰 특징 지도에서 세부 위치를 읽고, 뒤 단계는 작은 지도에서 넓은 문맥을 읽는다. spatial reduction은 K·V의 공간 token 수를 줄이는 방식이지 KV head를 공유하는 GQA가 아니다. 네 단계 특징을 같은 decoder 채널로 바꾸고 해상도를 맞춰 결합한다. [논문](https://arxiv.org/abs/2105.15203), [공식 feature strides·head 설정](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/segformer/B0/segformer.b0.512x512.ade.160k.py)

512×512 입력과 stride 누적을 가정하면 stage별 공간 크기는 128², 64², 32², 16²다. 이는 설정에서 유도한 값이며 최종 원본 해상도 mask는 logits 보간 후 얻는다. HF 예제의 logits는 입력 높이·너비의 1/4이다. [config](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/489d5cd81a0b59fab9b7ea758d3548ebe99677da/config.json), [카드 사용 코드](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/489d5cd81a0b59fab9b7ea758d3548ebe99677da/README.md)

카드의 사용법 문장에 “1,000개 ImageNet 범주 분류”라는 설명이 있지만 실제 예제와 모델은 semantic segmentation이다. 이미지 전체의 하나의 분류 label이나 instance별 ID를 출력한다고 해석하지 않았다. [고정 카드](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/blob/489d5cd81a0b59fab9b7ea758d3548ebe99677da/README.md)

## 학습: 상속 설정을 합쳐 읽기

| 항목 | 사전학습 / ADE20K 후속 학습 |
|---|---|
| 초기 모델 | 공식 recipe: pretrained/mit_b0.pth, 카드: ImageNet-1k 사전학습 |
| 사전학습 epoch·step·장비 | 해당 원 실행값 확인 불가 |
| 미세조정 데이터 | ADE20K, 150개 범주, crop 512×512 |
| update 수 | 상속 runner max_iters 160,000 |
| epoch | 명시값 미공개. RepeatDataset times 50을 50 epoch로 바꾸지 않음 |
| batch | B0 override samples_per_gpu 2. GPU 수·실제 전역 batch 확인 불가 |
| gradient accumulation | 실제 적용값 확인 불가 |
| optimizer | B0 override AdamW, LR 6e-5, β=(0.9,0.999), weight decay 0.01 |
| head LR | lr_mult 10, 기준 LR 대비 10배: 설정값 |
| scheduler | poly power 1.0, min LR 0, linear warm-up 1,500 iter, warmup_ratio 1e-6 |
| precision·장비 | 배포 config float32. 원 학습 정밀도·GPU 종류·수 확인 불가 |
| SFT·DPO·RL·LoRA | 해당 언어 모델 후속 단계 미공개. 분할 지도 학습과 혼용하지 않음 |

[개별 B0 recipe](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/segformer/B0/segformer.b0.512x512.ade.160k.py), [상속 schedule](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/_base_/schedules/schedule_160k_adamw.py), [dataset pipeline](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/_base_/datasets/ade20k_repeat.py). 이는 공개 재현 설정이며 개별 HF revision의 원 실행 로그는 아니다.

상위 schedule의 LR 0.0002·weight decay 0.0001·poly power 0.9를 최종 B0 값으로 쓰면 override를 놓친다. dataset 기본 samples_per_gpu 4도 B0에서는 2로 덮어쓴다. 데이터 증강은 resize 비율 변화·random crop·flip·색상 변환을 포함한다. [B0 override](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/segformer/B0/segformer.b0.512x512.ade.160k.py), [상속 기본값](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/_base_/schedules/schedule_160k_adamw.py), [데이터](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/_base_/datasets/ade20k_repeat.py)

## 평가·비교·활용

공식 recipe의 평가 지표는 **mIoU**, 간격은 B0 override 16,000 iter다. mIoU는 클래스별 intersection-over-union 평균이며 pixel accuracy와 다르다. 공식 저장소는 단일 scale 평가와 `--aug-test` 다중 scale 평가를 구분한다. 오늘 HF 변환본을 동일 환경에서 재평가하지 않았으므로 정량 정확도·FPS·VRAM은 제시하지 않는다. [평가 설정](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/segformer/B0/segformer.b0.512x512.ade.160k.py), [평가 명령](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/README.md)

ADE20K pipeline은 reduce_zero_label을 사용하므로 원 annotation의 배경·무시 label과 모델의 150-class index를 정렬해야 한다. 정답 mask를 일반 사진처럼 보간하거나 label 번호를 그대로 가정하면 평가가 틀어질 수 있다. [공식 dataset pipeline](https://raw.githubusercontent.com/NVlabs/SegFormer/65fa8cfa9b52b6ee7e8897a98705abf8570f9e32/local_configs/_base_/datasets/ade20k_repeat.py)

기존 [SAM ViT-B](2026-11-11-sam-vit-base.md)는 prompt 기반 mask 생성, 오늘 모델은 ADE20K 범주별 semantic 분할이다. 각각의 mask를 같은 기능으로 취급하지 않는다. 분석상 실내·일반 장면 분할 연구의 가벼운 기준점에 적합하지만 새 도메인·새 범주는 별도 데이터와 검증이 필요하다. 실제 실행 성능과 사용자 이미지 품질은 실측하지 않았다.
